"""OpenMotionLab MotionGPT3 job adapter: a text prompt to a 22-joint motion zip (BVH and NPZ).

The job reads one ``prompt`` text file and runs MotionGPT3 text-to-motion generation
(``worker.py``) on the pinned HumanML3D-263 checkpoint with the creator's default guidance
scale of 7.5 (``lm_ablation.model_guidance_scale`` in ``configs/test.yaml``) and 100
diffusion sampling steps at 20 fps. It publishes one deterministic ``motion.zip`` holding
``motion.bvh`` (22-joint HumanML3D skeleton in centimetres, written by ``export_bvh.py``)
and ``motion.npz`` (recovered joint positions ``(T, 22, 3)`` and raw HumanML3D-263
features ``(T, 263)``).
"""

from __future__ import annotations

import argparse
import os
import signal
import subprocess
import sys
import tempfile
import time
import zipfile
from argparse import Namespace
from pathlib import Path

import numpy as np
from export_bvh import FPS, JOINTS, bvh_text
from vonk_agent_protocol.job_inputs import RecipeJobInputManifest

ENTRYPOINT = "/opt/vonk/source/run.py"
SOURCE_ROOT = Path("/opt/vonk/motiongpt3")
WORKER = Path("/opt/vonk/source/worker.py")
INPUT_ROOT = Path("/inputs")
MODEL_ROOT = Path("/models/motiongpt3")
MODEL_FILES = {
    MODEL_ROOT: (
        "motiongpt3.ckpt",
        "assets/meta/mean.npy",
        "assets/meta/std.npy",
        "deps/mot-gpt2/config.json",
        "deps/mot-gpt2/generation_config.json",
        "deps/mot-gpt2/model_state_dict.pth",
        "deps/mot-gpt2/tokenizer.json",
        "deps/mot-gpt2/tokenizer_config.json",
        "deps/mot-gpt2/vocab.json",
    ),
}
MAX_PROMPT_BYTES = 4096
MAX_MANIFEST_BYTES = 262144
# Upstream HumanML3D bounds (configs/default.yaml): 20..200 frames at 20 fps, unit length 4.
MIN_FRAMES = 20
MAX_FRAMES = 200
UNIT_LENGTH = 4
MIN_DURATION_SECONDS = 1.0
MAX_DURATION_SECONDS = 10.0
MAX_SEED = 2**31 - 1
# Upstream configs/test.yaml lm_ablation.model_guidance_scale.
GUIDANCE_SCALE = 7.5
OUTPUT_NAME = "motion.zip"
MEMBERS = ("motion.bvh", "motion.npz")
GENERATED_NPZ = "motion.npz"
PUBLISH_RESERVE_SECONDS = 20
KILL_GRACE_SECONDS = 10
ZIP_TIMESTAMP = (1980, 1, 1, 0, 0, 0)


def _arguments(argv: list[str] | None = None) -> Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--entrypoint", required=True)
    parser.add_argument("--output-mime", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--duration-seconds", type=float, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.entrypoint != ENTRYPOINT:
        raise SystemExit("unexpected signed-bundle entrypoint")
    if args.output_mime != "application/zip":
        raise SystemExit("MotionGPT3 emits application/zip only")
    if not 0 <= args.seed <= MAX_SEED:
        raise SystemExit(f"seed must be 0..{MAX_SEED}")
    if not MIN_DURATION_SECONDS <= args.duration_seconds <= MAX_DURATION_SECONDS:
        raise SystemExit(
            f"duration must be {MIN_DURATION_SECONDS:g}..{MAX_DURATION_SECONDS:g} seconds"
        )
    return args


def _load_prompt(input_root: Path) -> str:
    """The one declared ``prompt`` text file, verified against the job manifest."""

    if not input_root.is_dir() or input_root.is_symlink():
        raise SystemExit("/inputs must be a directory containing the declared inputs")
    manifest_path = input_root / "manifest.json"
    if (
        manifest_path.is_symlink()
        or not manifest_path.is_file()
        or manifest_path.stat().st_size > MAX_MANIFEST_BYTES
    ):
        raise SystemExit("a regular, bounded Vonk job input manifest is required")
    try:
        manifest = RecipeJobInputManifest.model_validate_json(
            manifest_path.read_bytes()
        )
    except (OSError, ValueError) as error:
        raise SystemExit(f"invalid Vonk job input manifest: {error}") from error
    declared = [item for item in manifest.files if item.slot == "prompt"]
    if len(manifest.files) != 1 or len(declared) != 1:
        raise SystemExit("exactly one declared prompt file is required")
    item = declared[0]
    if item.media_type != "text/plain" or Path(item.name).suffix != ".txt":
        raise SystemExit("the prompt must be a .txt file of media type text/plain")
    if {entry.name for entry in input_root.iterdir()} != {item.name, "manifest.json"}:
        raise SystemExit("job input files do not match the manifest")
    path = input_root / item.name
    if path.is_symlink() or not path.is_file():
        raise SystemExit("the declared prompt must be a regular file")
    if not 1 <= item.size_bytes <= MAX_PROMPT_BYTES:
        raise SystemExit(f"prompt.txt must hold 1..{MAX_PROMPT_BYTES} bytes")
    payload = path.read_bytes()
    if len(payload) != item.size_bytes:
        raise SystemExit("prompt size does not match the job manifest")
    try:
        prompt = payload.decode("utf-8").strip()
    except UnicodeDecodeError as error:
        raise SystemExit("the prompt must be UTF-8 text") from error
    if not prompt or "\x00" in prompt:
        raise SystemExit("the prompt must be non-empty text")
    return prompt


def _job_deadline() -> float:
    try:
        seconds = int(os.environ["VONK_JOB_TIMEOUT_SECONDS"])
    except (KeyError, ValueError) as error:
        raise SystemExit("job must declare VONK_JOB_TIMEOUT_SECONDS") from error
    if not 1 <= seconds <= 3600:
        raise SystemExit("job timeout must be between 1 and 3600 seconds")
    return time.monotonic() + seconds


def check_model_files(files: dict[Path, tuple[str, ...]] = MODEL_FILES) -> None:
    for directory, names in files.items():
        for name in names:
            if not (directory / name).is_file():
                raise SystemExit(f"model file is not mounted: {directory / name}")


def expected_frames(duration_seconds: float) -> int:
    """Round ``duration * 20 fps`` to HumanML3D's multiple of 4 within 20..200 frames."""

    raw = int(round(duration_seconds * FPS))
    aligned = int(round(raw / UNIT_LENGTH)) * UNIT_LENGTH
    return max(MIN_FRAMES, min(MAX_FRAMES, aligned))


def generation_command(
    prompt_file: Path, *, frames: int, seed: int, output_npz: Path
) -> list[str]:
    return [
        sys.executable,
        str(WORKER),
        "--checkpoint",
        str(MODEL_ROOT / "motiongpt3.ckpt"),
        "--mot-gpt2-dir",
        str(MODEL_ROOT / "deps/mot-gpt2"),
        "--mean",
        str(MODEL_ROOT / "assets/meta/mean.npy"),
        "--std",
        str(MODEL_ROOT / "assets/meta/std.npy"),
        "--prompt-file",
        str(prompt_file),
        "--seed",
        str(seed),
        "--frames",
        str(frames),
        "--guidance-scale",
        str(GUIDANCE_SCALE),
        "--output-npz",
        str(output_npz),
    ]


def generation_environment(base: dict[str, str] | None = None) -> dict[str, str]:
    environment = dict(os.environ if base is None else base)
    # PYTHONPATH is platform-owned for the image, so only this child gets the source tree.
    environment.update(
        PYTHONPATH=str(SOURCE_ROOT),
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
    )
    return environment


def _kill_group(process: subprocess.Popen[bytes]) -> None:
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    process.wait(timeout=KILL_GRACE_SECONDS)


def run_generation(
    command: list[str], environment: dict[str, str], cwd: Path, deadline: float
) -> None:
    budget = deadline - time.monotonic() - PUBLISH_RESERVE_SECONDS
    if budget <= 0:
        raise SystemExit("MotionGPT3 job budget exhausted before generation")
    process = subprocess.Popen(
        command, env=environment, cwd=cwd, start_new_session=True
    )
    try:
        code = process.wait(timeout=budget)
    except subprocess.TimeoutExpired:
        _kill_group(process)
        raise SystemExit("MotionGPT3 generation exceeded the job budget") from None
    except BaseException:
        _kill_group(process)
        raise
    if code != 0:
        raise SystemExit(f"MotionGPT3 generation failed with exit status {code}")


def write_bvh(npz: Path, bvh: Path, *, frames: int) -> None:
    with np.load(npz, allow_pickle=False) as arrays:
        joints = arrays["joints"]
    if joints.shape != (frames, JOINTS, 3):
        raise SystemExit(
            f"MotionGPT3 wrote {joints.shape}, expected ({frames}, {JOINTS}, 3)"
        )
    bvh.write_text(bvh_text(joints, fps=FPS), encoding="utf-8")


def publish(members: dict[str, Path], scratch: Path, output_dir: Path) -> Path:
    staged = scratch / OUTPUT_NAME
    with zipfile.ZipFile(staged, "w") as archive:
        for name in MEMBERS:
            info = zipfile.ZipInfo(name, ZIP_TIMESTAMP)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.create_system = 3
            info.external_attr = 0o644 << 16
            archive.writestr(info, members[name].read_bytes())
    final = output_dir / OUTPUT_NAME
    os.replace(staged, final)
    return final


def main(argv: list[str] | None = None) -> None:
    args = _arguments(argv)
    deadline = _job_deadline()
    prompt = _load_prompt(INPUT_ROOT)
    check_model_files()
    frames = expected_frames(args.duration_seconds)
    scratch_root = args.output_dir / "tmp"
    scratch_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix="vonk-motiongpt3-", dir=scratch_root
    ) as name:
        scratch = Path(name)
        prompt_file = scratch / "prompt.txt"
        prompt_file.write_text(prompt, encoding="utf-8")
        generated = scratch / "generated"
        generated.mkdir()
        npz = generated / GENERATED_NPZ
        run_generation(
            generation_command(
                prompt_file,
                frames=frames,
                seed=args.seed,
                output_npz=npz,
            ),
            generation_environment(),
            scratch,
            deadline,
        )
        if not npz.is_file():
            raise SystemExit(f"MotionGPT3 did not write {GENERATED_NPZ}")
        bvh = scratch / "motion.bvh"
        write_bvh(npz, bvh, frames=frames)
        publish({"motion.bvh": bvh, "motion.npz": npz}, scratch, args.output_dir)


if __name__ == "__main__":
    main()

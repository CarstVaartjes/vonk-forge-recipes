"""Hunyuan3D-Part job adapter: one 3D mesh to part-segmented or part-generated GLB + metadata.

Reads the single ``mesh`` input file verified against ``/inputs/manifest.json``, runs ``worker.py``
on the mounted ``tencent/Hunyuan3D-Part`` safetensors weights under ``/models/target`` in either
``generate`` mode (P3-SAM bbox prediction + X-Part diffusion part generation) or ``segment`` mode
(P3-SAM part segmentation), normalizes and validates ``parts.glb`` with ``validate_mesh_glb``, and
atomically publishes ``parts.glb`` and ``parts.json``.
"""

from __future__ import annotations

import argparse
import math
import os
import signal
import subprocess
import sys
import tempfile
import time
from argparse import Namespace
from pathlib import Path

import trimesh
from glb_validation import normalize_glb_json_padding, validate_mesh_glb
from vonk_agent_protocol.job_inputs import RecipeJobInputManifest

ENTRYPOINT = "/opt/vonk/source/run.py"
SOURCE_ROOT = Path("/opt/hunyuan3d-part")
MODEL_DIR = Path("/models/target")
WORKER = Path("/opt/vonk/source/worker.py")
INPUT_ROOT = Path("/inputs")
OUTPUT_GLB_NAME = "parts.glb"
OUTPUT_META_NAME = "parts.json"
MAX_MANIFEST_BYTES = 262144
MAX_MESH_BYTES = 256 * 1024 * 1024
MESH_TYPES = {
    ".glb": "model/gltf-binary",
    ".obj": "model/obj",
    ".ply": "model/ply",
}
REQUIRED_MODEL_FILES = (
    "p3sam/config.json",
    "p3sam/p3sam.safetensors",
    "conditioner/config.json",
    "conditioner/conditioner.safetensors",
    "model/config.json",
    "model/model.safetensors",
    "shapevae/config.json",
    "shapevae/shapevae.safetensors",
    "scheduler/config.json",
)
MODES = ("generate", "segment")
MIN_STEPS = 10
MAX_STEPS = 100
MIN_GUIDANCE = -1.0
MAX_GUIDANCE = 15.0
MIN_OCTREE = 256
MAX_OCTREE = 512
MIN_PROMPTS = 50
MAX_PROMPTS = 800
MIN_THRESHOLD = 0.1
MAX_THRESHOLD = 1.0
MAX_SEED = 2**31 - 1
MAX_TIMEOUT_SECONDS = 3600.0
PUBLISH_RESERVE_SECONDS = 30
KILL_GRACE_SECONDS = 10


def _arguments(argv: list[str] | None = None) -> Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--entrypoint", required=True)
    parser.add_argument("--mode", choices=MODES, required=True)
    parser.add_argument("--num-inference-steps", type=int, required=True)
    parser.add_argument("--guidance-scale", type=float, required=True)
    parser.add_argument("--octree-resolution", type=int, required=True)
    parser.add_argument("--prompt-num", type=int, required=True)
    parser.add_argument("--threshold", type=float, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.entrypoint != ENTRYPOINT:
        raise SystemExit("unexpected signed-bundle entrypoint")
    if not MIN_STEPS <= args.num_inference_steps <= MAX_STEPS:
        raise SystemExit(f"num-inference-steps must be {MIN_STEPS}..{MAX_STEPS}")
    if not MIN_GUIDANCE <= args.guidance_scale <= MAX_GUIDANCE:
        raise SystemExit(f"guidance-scale must be {MIN_GUIDANCE}..{MAX_GUIDANCE}")
    if not MIN_OCTREE <= args.octree_resolution <= MAX_OCTREE:
        raise SystemExit(f"octree-resolution must be {MIN_OCTREE}..{MAX_OCTREE}")
    if not MIN_PROMPTS <= args.prompt_num <= MAX_PROMPTS:
        raise SystemExit(f"prompt-num must be {MIN_PROMPTS}..{MAX_PROMPTS}")
    if not MIN_THRESHOLD <= args.threshold <= MAX_THRESHOLD:
        raise SystemExit(f"threshold must be {MIN_THRESHOLD}..{MAX_THRESHOLD}")
    if not 0 <= args.seed <= MAX_SEED:
        raise SystemExit(f"seed must be 0..{MAX_SEED}")
    return args


def load_mesh(input_root: Path) -> Path:
    """Validate and return the single declared ``mesh`` file path."""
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
        manifest = RecipeJobInputManifest.model_validate_json(manifest_path.read_bytes())
    except (OSError, ValueError) as error:
        raise SystemExit(f"invalid Vonk job input manifest: {error}") from error
    names = [item.name for item in manifest.files]
    if {entry.name for entry in input_root.iterdir()} != {*names, "manifest.json"}:
        raise SystemExit("job input files do not match the manifest")
    if len(manifest.files) != 1 or manifest.files[0].slot != "mesh":
        raise SystemExit("Hunyuan3D-Part takes exactly one file in the mesh slot")
    item = manifest.files[0]
    path = input_root / item.name
    if path.is_symlink() or not path.is_file():
        raise SystemExit(f"{item.name} must be a regular file")
    if not 1 <= item.size_bytes <= MAX_MESH_BYTES or path.stat().st_size != item.size_bytes:
        raise SystemExit(
            f"{item.name} must match the manifest and hold 1..{MAX_MESH_BYTES} bytes"
        )
    if MESH_TYPES.get(path.suffix.lower()) != item.media_type:
        raise SystemExit(f"{item.name} media type does not match its extension")
    try:
        loaded = trimesh.load(str(path), force="mesh", process=False)
    except Exception as error:
        raise SystemExit(f"{item.name} is not a readable triangle mesh: {error}") from error
    if not isinstance(loaded, trimesh.Trimesh) or len(loaded.faces) == 0:
        raise SystemExit(f"{item.name} contains no triangle faces")
    return path


def _check_model_files(model_dir: Path) -> None:
    missing = [rel for rel in REQUIRED_MODEL_FILES if not (model_dir / rel).is_file()]
    if missing:
        raise SystemExit(f"missing mounted model file(s): {', '.join(missing)}")


def _deadline_seconds() -> float:
    raw = os.environ.get("VONK_JOB_TIMEOUT_SECONDS")
    if not raw:
        raise SystemExit("job must declare VONK_JOB_TIMEOUT_SECONDS")
    try:
        value = float(raw)
    except ValueError as error:
        raise SystemExit(
            "VONK_JOB_TIMEOUT_SECONDS must be a finite positive number"
        ) from error
    if not math.isfinite(value) or not 1.0 <= value <= MAX_TIMEOUT_SECONDS:
        raise SystemExit(
            f"VONK_JOB_TIMEOUT_SECONDS must be finite and between 1 and {int(MAX_TIMEOUT_SECONDS)}"
        )
    return max(value - PUBLISH_RESERVE_SECONDS, 1.0)


def _run_worker(command: list[str], timeout_seconds: float) -> None:
    env = os.environ.copy()
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"
    proc = subprocess.Popen(command, env=env, start_new_session=True)
    deadline = time.monotonic() + timeout_seconds
    try:
        while proc.poll() is None:
            if time.monotonic() >= deadline:
                raise subprocess.TimeoutExpired(command, timeout_seconds)
            time.sleep(0.25)
    except BaseException:
        if proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                proc.wait(timeout=KILL_GRACE_SECONDS)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                proc.wait(timeout=KILL_GRACE_SECONDS)
        raise
    if proc.returncode != 0:
        raise SystemExit(f"Hunyuan3D-Part worker exited with status {proc.returncode}")


def _publish(src: Path, dst: Path) -> None:
    fd, tmp_name = tempfile.mkstemp(dir=dst.parent, prefix=f".{dst.name}.")
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        tmp_path.write_bytes(src.read_bytes())
        os.chmod(tmp_path, 0o644)
        os.replace(tmp_path, dst)
    finally:
        tmp_path.unlink(missing_ok=True)


def main(argv: list[str] | None = None) -> None:
    args = _arguments(argv)
    _check_model_files(MODEL_DIR)
    mesh_path = load_mesh(INPUT_ROOT)
    output_dir: Path = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="hunyuan3d-part-") as tmp_dir:
        stage = Path(tmp_dir)
        staged_glb = stage / OUTPUT_GLB_NAME
        staged_meta = stage / OUTPUT_META_NAME
        command = [
            sys.executable,
            str(WORKER),
            "--mesh",
            str(mesh_path),
            "--model-dir",
            str(MODEL_DIR),
            "--mode",
            args.mode,
            "--num-inference-steps",
            str(args.num_inference_steps),
            "--guidance-scale",
            str(args.guidance_scale),
            "--octree-resolution",
            str(args.octree_resolution),
            "--prompt-num",
            str(args.prompt_num),
            "--threshold",
            str(args.threshold),
            "--seed",
            str(args.seed),
            "--output-glb",
            str(staged_glb),
            "--output-meta",
            str(staged_meta),
        ]
        _run_worker(command, _deadline_seconds())
        if not staged_glb.is_file() or not staged_meta.is_file():
            raise SystemExit("Hunyuan3D-Part worker did not produce expected outputs")
        normalize_glb_json_padding(staged_glb)
        validate_mesh_glb(staged_glb)
        _publish(staged_glb, output_dir / OUTPUT_GLB_NAME)
        _publish(staged_meta, output_dir / OUTPUT_META_NAME)


if __name__ == "__main__":
    main()

"""Material Anything job adapter: a 3D mesh (and optional prompt) to one PBR-textured GLB.

Reads the required ``mesh`` slot (.glb or .obj) and optional ``prompt`` slot (.txt), verifies them
against ``/inputs/manifest.json``, runs ``worker.py`` in its own process group under the platform's
job timeout, validates the exported GLB under ``profile="textured-pbr"``, and atomically publishes
``mesh.glb``.
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from argparse import Namespace
from dataclasses import dataclass
from pathlib import Path

import numpy
import trimesh
from glb_validation import normalize_glb_json_padding, validate_mesh_glb
from vonk_agent_protocol.job_inputs import RecipeJobInputManifest

ENTRYPOINT = "/opt/vonk/source/run.py"
WORKER = Path("/opt/vonk/source/worker.py")
SOURCE_ROOT = Path("/opt/material-anything")
INPUT_ROOT = Path("/inputs")
ESTIMATOR_ROOT = Path("/models/material-estimator")
REFINER_ROOT = Path("/models/material-refiner")
CONTROLNET_ROOT = Path("/models/controlnet-depth")
SD15_ROOT = Path("/models/sd-v1-5")

DIFFUSERS_PIPELINE_FILES = (
    "model_index.json",
    "feature_extractor/preprocessor_config.json",
    "scheduler/scheduler_config.json",
    "text_encoder/config.json",
    "tokenizer/merges.txt",
    "tokenizer/special_tokens_map.json",
    "tokenizer/tokenizer_config.json",
    "tokenizer/vocab.json",
    "unet/config.json",
    "vae/config.json",
)
MODEL_FILES = {
    ESTIMATOR_ROOT: (
        *DIFFUSERS_PIPELINE_FILES,
        "text_encoder/model.safetensors",
        "unet/diffusion_pytorch_model.safetensors",
        "vae/diffusion_pytorch_model.safetensors",
    ),
    REFINER_ROOT: (
        *DIFFUSERS_PIPELINE_FILES,
        "text_encoder/model.safetensors",
        "unet/diffusion_pytorch_model.safetensors",
        "vae/diffusion_pytorch_model.safetensors",
    ),
    CONTROLNET_ROOT: (
        "config.json",
        "diffusion_pytorch_model.safetensors",
    ),
    SD15_ROOT: (
        *DIFFUSERS_PIPELINE_FILES,
        "text_encoder/model.fp16.safetensors",
        "unet/diffusion_pytorch_model.fp16.safetensors",
        "vae/diffusion_pytorch_model.fp16.safetensors",
    ),
}

OUTPUT_MIME = "model/gltf-binary"
OUTPUT_NAME = "mesh.glb"
MAX_MANIFEST_BYTES = 262144
MAX_MESH_BYTES = 240 * 1024 * 1024
MAX_PROMPT_BYTES = 16 * 1024
MAX_SEED = 2**31 - 1
MIN_STEPS = 1
MAX_STEPS = 100
UV_REFINE_CHOICES = ("on", "off")
MESH_TYPES = {".glb": "model/gltf-binary", ".obj": "model/obj"}
PROMPT_TYPES = {".txt": "text/plain"}
INPUT_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._ -]{0,119}")
PUBLISH_RESERVE_SECONDS = 30
KILL_GRACE_SECONDS = 10


def _arguments(argv: list[str] | None = None) -> Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--entrypoint", required=True)
    parser.add_argument("--output-mime", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--num-steps", type=int, required=True)
    parser.add_argument("--uv-refine", choices=UV_REFINE_CHOICES, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.entrypoint != ENTRYPOINT:
        raise SystemExit("unexpected signed-bundle entrypoint")
    if args.output_mime != OUTPUT_MIME:
        raise SystemExit(f"Material Anything emits {OUTPUT_MIME} only")
    if not 0 <= args.seed <= MAX_SEED:
        raise SystemExit(f"seed must be 0..{MAX_SEED}")
    if not MIN_STEPS <= args.num_steps <= MAX_STEPS:
        raise SystemExit(f"num-steps must be {MIN_STEPS}..{MAX_STEPS}")
    return args


@dataclass(frozen=True)
class Inputs:
    mesh: Path
    prompt: Path | None


def _checked_mesh(path: Path) -> None:
    try:
        if path.suffix.lower() == ".glb":
            validate_mesh_glb(path, profile="geometry")
            return
        mesh = trimesh.load(path, force="mesh", process=False)
        if not len(mesh.faces) or not numpy.isfinite(mesh.vertices).all():
            raise ValueError("the mesh has no faces or a non-finite vertex")
    except (ValueError, OSError) as error:
        raise SystemExit(f"{path.name} is not a usable triangle mesh: {error}") from error


def _checked_prompt(path: Path) -> None:
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as error:
        raise SystemExit(f"{path.name} is not valid UTF-8 text: {error}") from error
    if "\x00" in text:
        raise SystemExit(f"{path.name} must not contain NUL bytes")


def load_inputs(input_root: Path) -> Inputs:
    """Validate ``/inputs/manifest.json`` and return the declared mesh and optional prompt."""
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
    names = [item.name for item in manifest.files]
    if {entry.name for entry in input_root.iterdir()} != {*names, "manifest.json"}:
        raise SystemExit("job input files do not match the manifest")
    allowed = {"mesh", "prompt"}
    found: dict[str, Path] = {}
    for item in manifest.files:
        if item.slot not in allowed or item.slot in found:
            raise SystemExit(f"undeclared or repeated input slot {item.slot}")
        path = input_root / item.name
        if INPUT_NAME.fullmatch(item.name) is None or path.is_symlink() or not path.is_file():
            raise SystemExit(f"{item.name} must be a regular file with a plain name")
        suffix = path.suffix.lower()
        types, limit = (
            (MESH_TYPES, MAX_MESH_BYTES)
            if item.slot == "mesh"
            else (PROMPT_TYPES, MAX_PROMPT_BYTES)
        )
        if types.get(suffix) != item.media_type:
            raise SystemExit(
                f"{item.name} must be one of {', '.join(types)} of its own media type"
            )
        if not 1 <= item.size_bytes <= limit or path.stat().st_size != item.size_bytes:
            raise SystemExit(
                f"{item.name} does not match the job manifest or its size bound"
            )
        (_checked_mesh if item.slot == "mesh" else _checked_prompt)(path)
        found[item.slot] = path
    if "mesh" not in found:
        raise SystemExit("Material Anything requires one input file in the mesh slot")
    return Inputs(found["mesh"], found.get("prompt"))


def check_model_files(uv_refine: str) -> None:
    """Fail immediately, naming any missing mounted model file."""
    required = {
        ESTIMATOR_ROOT: MODEL_FILES[ESTIMATOR_ROOT],
        CONTROLNET_ROOT: MODEL_FILES[CONTROLNET_ROOT],
        SD15_ROOT: MODEL_FILES[SD15_ROOT],
    }
    if uv_refine == "on":
        required[REFINER_ROOT] = MODEL_FILES[REFINER_ROOT]
    for directory, names in required.items():
        for name in names:
            if not (directory / name).is_file():
                raise SystemExit(f"model file is not mounted: {directory / name}")


def _job_deadline() -> float:
    try:
        seconds = int(os.environ["VONK_JOB_TIMEOUT_SECONDS"])
    except (KeyError, ValueError) as error:
        raise SystemExit("job must declare VONK_JOB_TIMEOUT_SECONDS") from error
    if not 1 <= seconds <= 3600:
        raise SystemExit("job timeout must be between 1 and 3600 seconds")
    return time.monotonic() + seconds


def worker_command(
    inputs: Inputs, args: Namespace, *, scratch: Path, worker: Path = WORKER
) -> list[str]:
    staged = scratch / f"input{inputs.mesh.suffix.lower()}"
    shutil.copyfile(inputs.mesh, staged)
    command = [
        sys.executable,
        str(worker),
        "--mesh",
        str(staged),
        "--scratch",
        str(scratch),
        "--output",
        str(scratch / OUTPUT_NAME),
        "--seed",
        str(args.seed),
        "--num-steps",
        str(args.num_steps),
        "--uv-refine",
        args.uv_refine,
    ]
    if inputs.prompt is not None:
        command += ["--prompt-file", str(inputs.prompt)]
    return command


def worker_environment(base: dict[str, str] | None = None) -> dict[str, str]:
    environment = dict(os.environ if base is None else base)
    environment["PYTHONPATH"] = os.pathsep.join(
        (str(Path("/opt/vonk/source")), str(SOURCE_ROOT))
    )
    environment["HF_HUB_OFFLINE"] = "1"
    environment["TRANSFORMERS_OFFLINE"] = "1"
    return environment


def _kill_group(process: subprocess.Popen[bytes]) -> None:
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    process.wait(timeout=KILL_GRACE_SECONDS)


def run_worker(command: list[str], deadline: float) -> None:
    remaining = deadline - PUBLISH_RESERVE_SECONDS - time.monotonic()
    if remaining <= 0:
        raise SystemExit("job timeout leaves no budget for Material Anything")
    process = subprocess.Popen(
        command,
        env=worker_environment(),
        start_new_session=True,
    )
    try:
        returncode = process.wait(timeout=remaining)
    except subprocess.TimeoutExpired as error:
        _kill_group(process)
        raise SystemExit("Material Anything worker exceeded the job timeout") from error
    except BaseException:
        _kill_group(process)
        raise
    if returncode != 0:
        raise SystemExit(f"Material Anything worker exited with status {returncode}")


def publish_output(output_path: Path, output_dir: Path) -> Path:
    normalize_glb_json_padding(output_path)
    validate_mesh_glb(output_path, profile="textured-pbr")
    output_dir.mkdir(parents=True, exist_ok=True)
    target = output_dir / OUTPUT_NAME
    tmp = output_dir / f".{OUTPUT_NAME}.{os.getpid()}.tmp"
    shutil.copyfile(output_path, tmp)
    tmp.replace(target)
    return target


def main(argv: list[str] | None = None) -> None:
    args = _arguments(argv)
    deadline = _job_deadline()
    inputs = load_inputs(INPUT_ROOT)
    check_model_files(args.uv_refine)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="ma-") as scratch_str:
        scratch = Path(scratch_str)
        run_worker(worker_command(inputs, args, scratch=scratch), deadline)
        output_path = scratch / OUTPUT_NAME
        if not output_path.is_file():
            raise SystemExit("Material Anything worker did not produce mesh.glb")
        publish_output(output_path, args.output_dir)


if __name__ == "__main__":
    main()

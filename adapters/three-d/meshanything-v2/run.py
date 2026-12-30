"""MeshAnything V2 job adapter: one dense mesh to an artist-style low-poly mesh.

The job reads the single ``mesh`` input file, refuses anything that is not a non-empty finite
triangle mesh, runs MeshAnything V2 (Adjacent Mesh Tokenization) in ``worker.py`` on the mounted
``model.safetensors`` checkpoint, restores the source mesh's bounding box (inverting the creator's
``[-0.5, 0.5]`` training normalisation), validates the GLB and publishes ``retopo.glb``.
"""

from __future__ import annotations

import argparse
import os
import signal
import subprocess
import sys
import tempfile
import time
from argparse import Namespace
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import trimesh
from glb_validation import normalize_glb_json_padding, validate_mesh_glb
from vonk_agent_protocol.job_inputs import RecipeJobInputManifest

ENTRYPOINT = "/opt/vonk/source/run.py"
SOURCE_ROOT = Path("/opt/meshanything-v2")
CONFIG = Path("/models/target/config.json")
CHECKPOINT = Path("/models/target/model.safetensors")
WORKER = Path("/opt/vonk/source/worker.py")
INPUT_ROOT = Path("/inputs")
OUTPUT_MIME = "model/gltf-binary"
OUTPUT_NAME = "retopo.glb"
MAX_MANIFEST_BYTES = 262144
MAX_MESH_BYTES = 256 * 1024 * 1024
MESH_TYPES = {
    ".glb": "model/gltf-binary",
    ".obj": "model/obj",
    ".ply": "model/ply",
}
SAMPLING_MODES = ("greedy", "sample")
MAX_SEED = 2**31 - 1
# data_process.py normalises training meshes to [-0.5, 0.5] (unit box, side length 1.0),
# matching MeshAnythingV2.coor_continuous_range = (-0.5, 0.5).
NORMALIZED_EXTENT = 1.0
PUBLISH_RESERVE_SECONDS = 30
KILL_GRACE_SECONDS = 10


def _arguments(argv: list[str] | None = None) -> Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--entrypoint", required=True)
    parser.add_argument("--output-mime", required=True)
    parser.add_argument("--sampling", choices=SAMPLING_MODES, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.entrypoint != ENTRYPOINT:
        raise SystemExit("unexpected signed-bundle entrypoint")
    if args.output_mime != OUTPUT_MIME:
        raise SystemExit(f"MeshAnything V2 emits {OUTPUT_MIME} only")
    if not 0 <= args.seed <= MAX_SEED:
        raise SystemExit(f"seed must be 0..{MAX_SEED}")
    return args


@dataclass(frozen=True)
class SourceMesh:
    path: Path
    bounds: np.ndarray
    faces: int

    @property
    def center(self) -> np.ndarray:
        return (self.bounds[0] + self.bounds[1]) / 2.0

    @property
    def longest_side(self) -> float:
        return float((self.bounds[1] - self.bounds[0]).max())


def load_mesh(input_root: Path) -> SourceMesh:
    """Load the single declared ``mesh`` file after verifying it against manifest.json."""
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
    if len(manifest.files) != 1 or manifest.files[0].slot != "mesh":
        raise SystemExit("MeshAnything V2 takes exactly one file in the mesh slot")
    item = manifest.files[0]
    path = input_root / item.name
    if path.is_symlink() or not path.is_file():
        raise SystemExit(f"{item.name} must be a regular file")
    if not 1 <= item.size_bytes <= MAX_MESH_BYTES or (
        path.stat().st_size != item.size_bytes
    ):
        raise SystemExit(
            f"{item.name} must match the manifest and hold 1..{MAX_MESH_BYTES} bytes"
        )
    if MESH_TYPES.get(path.suffix.lower()) != item.media_type:
        raise SystemExit(
            f"{item.name} must be a .glb, .obj or .ply file of its media type"
        )
    try:
        mesh = trimesh.load(str(path), force="mesh")
    except Exception as error:
        raise SystemExit(
            f"{item.name} could not be loaded as a mesh: {error}"
        ) from error
    if not isinstance(mesh, trimesh.Trimesh) or len(mesh.faces) == 0:
        raise SystemExit(f"{item.name} is not a triangle mesh with faces")
    source = SourceMesh(
        path, np.asarray(mesh.bounds, dtype=np.float64), len(mesh.faces)
    )
    if not np.isfinite(source.bounds).all() or not source.longest_side > 0:
        raise SystemExit(f"{item.name} has no finite, non-degenerate extent")
    return source


def restore_scale(vertices: np.ndarray, source: SourceMesh) -> np.ndarray:
    """Invert the creator's [-0.5, 0.5] normalisation using the source mesh's bounding box."""
    return (
        vertices.astype(np.float64) * (source.longest_side / NORMALIZED_EXTENT)
        + source.center
    )


def _job_deadline() -> float:
    try:
        seconds = int(os.environ["VONK_JOB_TIMEOUT_SECONDS"])
    except (KeyError, ValueError) as error:
        raise SystemExit("job must declare VONK_JOB_TIMEOUT_SECONDS") from error
    if not 1 <= seconds <= 3600:
        raise SystemExit("job timeout must be between 1 and 3600 seconds")
    return time.monotonic() + seconds


def check_model_files(files: tuple[Path, ...] = (CHECKPOINT, CONFIG)) -> None:
    for path in files:
        if not path.is_file():
            raise SystemExit(f"required file is missing: {path}")


def build_workspace(root: Path, *, source: Path = SOURCE_ROOT) -> Path:
    """Create a workspace where relative ``MeshAnything/miche/shapevae-256.yaml`` resolves."""
    workspace = root / "workspace"
    workspace.mkdir()
    (workspace / "MeshAnything").symlink_to(
        source / "MeshAnything", target_is_directory=True
    )
    return workspace


def generation_command(
    mesh: SourceMesh, args: Namespace, *, output: Path, worker: Path = WORKER
) -> list[str]:
    return [
        sys.executable,
        str(worker),
        "--mesh",
        str(mesh.path),
        "--sampling",
        str(args.sampling),
        "--seed",
        str(args.seed),
        "--config",
        str(CONFIG),
        "--checkpoint",
        str(CHECKPOINT),
        "--output",
        str(output),
    ]


def generation_environment(base: dict[str, str] | None = None) -> dict[str, str]:
    environment = dict(os.environ if base is None else base)
    environment.update(PYTHONPATH=str(SOURCE_ROOT))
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
        raise SystemExit("MeshAnything V2 job budget exhausted before generation")
    process = subprocess.Popen(
        command, env=environment, cwd=cwd, start_new_session=True
    )
    try:
        code = process.wait(timeout=budget)
    except subprocess.TimeoutExpired:
        _kill_group(process)
        raise SystemExit("MeshAnything V2 generation exceeded the job budget") from None
    except BaseException:
        _kill_group(process)
        raise
    if code != 0:
        raise SystemExit(f"MeshAnything V2 generation failed with exit status {code}")


def rebuilt_glb(raw: Path, source: SourceMesh, staged: Path) -> Path:
    if not raw.is_file():
        raise SystemExit("MeshAnything V2 did not write a mesh")
    with np.load(raw) as generated:
        vertices = np.asarray(generated["vertices"])
        faces = np.asarray(generated["faces"])
    if len(vertices) == 0 or len(faces) == 0:
        raise SystemExit("MeshAnything V2 generated an empty mesh")
    restored = restore_scale(vertices, source)
    if not np.isfinite(restored).all():
        raise SystemExit("MeshAnything V2 generated non-finite vertices")
    mesh = trimesh.Trimesh(restored, faces, process=False)
    print(
        f"MeshAnything V2 faces {source.faces} -> {len(mesh.faces)}; "
        f"bounds {source.bounds.round(4).tolist()} -> {mesh.bounds.round(4).tolist()}",
        file=sys.stderr,
    )
    mesh.export(staged, file_type="glb")
    normalize_glb_json_padding(staged)
    try:
        validate_mesh_glb(staged, profile="geometry")
    except ValueError as error:
        raise SystemExit(f"MeshAnything V2 wrote an invalid GLB: {error}") from error
    return staged


def main(argv: list[str] | None = None) -> None:
    args = _arguments(argv)
    deadline = _job_deadline()
    source = load_mesh(INPUT_ROOT)
    check_model_files()
    scratch_root = args.output_dir / "tmp"
    scratch_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix="vonk-meshanything-v2-", dir=scratch_root
    ) as name:
        root = Path(name)
        workspace = build_workspace(root)
        raw = root / "generated.npz"
        run_generation(
            generation_command(source, args, output=raw),
            generation_environment(),
            workspace,
            deadline,
        )
        staged = rebuilt_glb(raw, source, root / OUTPUT_NAME)
        os.replace(staged, args.output_dir / OUTPUT_NAME)


if __name__ == "__main__":
    main()

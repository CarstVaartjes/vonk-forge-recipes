"""PartField job adapter: one 3D mesh to a part-segmented GLB and per-face labels JSON.

The job reads the single ``mesh`` input file, runs PartField feature extraction and clustering in
``worker.py`` on ``model_objaverse.ckpt``, preserves the source mesh's original coordinates and
geometry with per-face cluster colors in ``segmented.glb``, and writes ``labels.json`` containing
the integer cluster assignment for every triangle face.
"""

from __future__ import annotations

import argparse
import colorsys
import json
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
SOURCE_ROOT = Path("/opt/partfield")
CHECKPOINT = Path("/models/target/model_objaverse.ckpt")
WORKER = Path("/opt/vonk/source/worker.py")
INPUT_ROOT = Path("/inputs")
OUTPUT_GLB_NAME = "segmented.glb"
OUTPUT_LABELS_NAME = "labels.json"
MAX_MANIFEST_BYTES = 262144
MAX_MESH_BYTES = 256 * 1024 * 1024
MESH_TYPES = {
    ".glb": "model/gltf-binary",
    ".obj": "model/obj",
    ".ply": "model/ply",
}
CLUSTERING_METHODS = ("agglomerative", "kmeans")
MIN_CLUSTERS = 2
MAX_CLUSTERS = 64
MAX_SEED = 2**31 - 1
PUBLISH_RESERVE_SECONDS = 30
KILL_GRACE_SECONDS = 10

TAB20_RGB = (
    (31, 119, 180),
    (174, 199, 232),
    (255, 127, 14),
    (255, 187, 120),
    (44, 160, 44),
    (152, 223, 138),
    (214, 39, 40),
    (255, 152, 150),
    (148, 103, 189),
    (197, 176, 213),
    (140, 86, 75),
    (196, 156, 148),
    (227, 119, 194),
    (247, 182, 210),
    (127, 127, 127),
    (199, 199, 199),
    (188, 189, 34),
    (219, 219, 141),
    (23, 190, 207),
    (158, 218, 229),
)


def _palette(count: int) -> list[list[int]]:
    colors: list[list[int]] = []
    for idx in range(count):
        if idx < len(TAB20_RGB):
            colors.append(list(TAB20_RGB[idx]))
        else:
            hue = (idx * 0.618033988749895) % 1.0
            r, g, b = colorsys.hsv_to_rgb(hue, 0.72, 0.90)
            colors.append([int(round(r * 255)), int(round(g * 255)), int(round(b * 255))])
    return colors


def _arguments(argv: list[str] | None = None) -> Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--entrypoint", required=True)
    parser.add_argument("--num-clusters", type=int, required=True)
    parser.add_argument("--clustering", choices=CLUSTERING_METHODS, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.entrypoint != ENTRYPOINT:
        raise SystemExit("unexpected signed-bundle entrypoint")
    if not MIN_CLUSTERS <= args.num_clusters <= MAX_CLUSTERS:
        raise SystemExit(f"num-clusters must be {MIN_CLUSTERS}..{MAX_CLUSTERS}")
    if not 0 <= args.seed <= MAX_SEED:
        raise SystemExit(f"seed must be 0..{MAX_SEED}")
    return args


@dataclass(frozen=True)
class SourceMesh:
    path: Path
    faces: int


def load_mesh(input_root: Path) -> SourceMesh:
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
        raise SystemExit("PartField takes exactly one file in the mesh slot")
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
    bounds = np.asarray(mesh.bounds, dtype=np.float64)
    if not np.isfinite(bounds).all() or not float((bounds[1] - bounds[0]).max()) > 0:
        raise SystemExit(f"{item.name} has no finite, non-degenerate extent")
    return SourceMesh(path, len(mesh.faces))


def _job_deadline() -> float:
    try:
        seconds = int(os.environ["VONK_JOB_TIMEOUT_SECONDS"])
    except (KeyError, ValueError) as error:
        raise SystemExit("job must declare VONK_JOB_TIMEOUT_SECONDS") from error
    if not 1 <= seconds <= 3600:
        raise SystemExit("job timeout must be between 1 and 3600 seconds")
    return time.monotonic() + seconds


def check_model_files(files: tuple[Path, ...] = (CHECKPOINT,)) -> None:
    for path in files:
        if not path.is_file():
            raise SystemExit(f"required file is missing: {path}")


def generation_command(
    mesh: SourceMesh, args: Namespace, *, output: Path, worker: Path = WORKER
) -> list[str]:
    return [
        sys.executable,
        str(worker),
        "--mesh",
        str(mesh.path),
        "--num-clusters",
        str(args.num_clusters),
        "--clustering",
        str(args.clustering),
        "--seed",
        str(args.seed),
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
        raise SystemExit("PartField job budget exhausted before segmentation")
    process = subprocess.Popen(
        command, env=environment, cwd=cwd, start_new_session=True
    )
    try:
        code = process.wait(timeout=budget)
    except subprocess.TimeoutExpired:
        _kill_group(process)
        raise SystemExit("PartField segmentation exceeded the job budget") from None
    except BaseException:
        _kill_group(process)
        raise
    if code != 0:
        raise SystemExit(f"PartField segmentation failed with exit status {code}")


def publish_outputs(
    raw: Path,
    args: Namespace,
    staged_glb: Path,
    staged_labels: Path,
) -> None:
    if not raw.is_file():
        raise SystemExit("PartField did not write segmentation output")
    with np.load(raw) as data:
        vertices = np.asarray(data["vertices"], dtype=np.float64)
        faces = np.asarray(data["faces"], dtype=np.int64)
        labels = np.asarray(data["labels"], dtype=np.int32).reshape(-1)
    if len(vertices) == 0 or len(faces) == 0:
        raise SystemExit("PartField produced an empty mesh")
    if len(labels) != len(faces):
        raise SystemExit("PartField label count does not match face count")
    if not np.isfinite(vertices).all():
        raise SystemExit("PartField produced non-finite vertices")
    if int(labels.min()) < 0:
        raise SystemExit("PartField produced negative cluster labels")

    unique_labels = np.unique(labels)
    remap = {int(old): idx for idx, old in enumerate(unique_labels.tolist())}
    norm_labels = np.array([remap[int(v)] for v in labels.tolist()], dtype=np.int32)
    cluster_count = len(unique_labels)
    palette = _palette(cluster_count)
    palette_rgba = np.array([[r, g, b, 255] for r, g, b in palette], dtype=np.uint8)
    face_colors = palette_rgba[norm_labels]

    # Duplicate vertices per face so GLB vertex colours carry crisp, unblended part boundaries.
    tri_vertices = vertices[faces].reshape(-1, 3)
    tri_faces = np.arange(len(tri_vertices), dtype=np.int64).reshape(-1, 3)
    tri_colors = np.repeat(face_colors, 3, axis=0)
    mesh = trimesh.Trimesh(
        vertices=tri_vertices,
        faces=tri_faces,
        vertex_colors=tri_colors,
        process=False,
    )
    mesh.export(staged_glb, file_type="glb")
    normalize_glb_json_padding(staged_glb)
    try:
        validate_mesh_glb(staged_glb, profile="geometry")
    except ValueError as error:
        raise SystemExit(f"PartField wrote an invalid GLB: {error}") from error

    payload = {
        "schema_version": 1,
        "method": args.clustering,
        "requested_clusters": args.num_clusters,
        "cluster_count": cluster_count,
        "face_count": len(faces),
        "face_labels": norm_labels.tolist(),
        "palette": palette,
    }
    staged_labels.write_text(json.dumps(payload), encoding="utf-8")
    print(
        f"PartField faces={len(faces)} clusters={cluster_count} method={args.clustering}",
        file=sys.stderr,
    )


def main(argv: list[str] | None = None) -> None:
    args = _arguments(argv)
    deadline = _job_deadline()
    source = load_mesh(INPUT_ROOT)
    check_model_files()
    scratch_root = args.output_dir / "tmp"
    scratch_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="vonk-partfield-", dir=scratch_root) as name:
        root = Path(name)
        raw = root / "segmented.npz"
        run_generation(
            generation_command(source, args, output=raw),
            generation_environment(),
            root,
            deadline,
        )
        staged_glb = root / OUTPUT_GLB_NAME
        staged_labels = root / OUTPUT_LABELS_NAME
        publish_outputs(raw, args, staged_glb, staged_labels)
        os.replace(staged_glb, args.output_dir / OUTPUT_GLB_NAME)
        os.replace(staged_labels, args.output_dir / OUTPUT_LABELS_NAME)


if __name__ == "__main__":
    main()

"""PartUV job adapter: one mesh in, a part-aware UV-unwrapped and packed GLB out.

The job reads the single ``mesh`` input (.glb or .obj), strips existing UVs, splits non-2-manifold
edges as seams with PartUV's ``fix_mesh_trimesh``, runs the pinned PartField checkpoint to build
the hierarchical part tree, unwraps with ``partuv.pipeline_numpy`` at ``--threshold`` and
``--method``, packs the resulting charts into ``[0, 1]`` via headless Blender
(``pack_atlas.py``), verifies finite UV coordinates and ``TEXCOORD_0`` in the exported GLB,
and atomically publishes ``unwrapped.glb``.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import signal
import struct
import subprocess
import sys
import tempfile
import time
from argparse import Namespace
from collections import OrderedDict
from pathlib import Path

import numpy as np
import trimesh
import yaml
from glb_validation import normalize_glb_json_padding, validate_mesh_glb
from vonk_agent_protocol.job_inputs import RecipeJobInputManifest

ENTRYPOINT = "/opt/vonk/source/run.py"
PACK_SCRIPT = Path("/opt/vonk/source/pack_atlas.py")
INPUT_ROOT = Path("/inputs")
CHECKPOINT = Path("/models/target/model_objaverse.ckpt")
OUTPUT_MIME = "model/gltf-binary"
OUTPUT_NAME = "unwrapped.glb"
MAX_MANIFEST_BYTES = 262144
MAX_MESH_BYTES = 256 * 1024 * 1024
MESH_TYPES = {
    ".glb": "model/gltf-binary",
    ".obj": "model/obj",
}
MIN_THRESHOLD = 1.01
MAX_THRESHOLD = 4.0
METHODS = ("abf", "lscm")
MAX_SEED = 2**31 - 1
PUBLISH_RESERVE_SECONDS = 30
KILL_GRACE_SECONDS = 10

# PyTorch's WeightsUnpickler only allows SETITEM/SETITEMS on exact dict, OrderedDict, or
# Counter types (rejecting dict subclasses such as yacs.config.CfgNode), and plain dict has no
# __dict__ for BUILD when restoring CfgNode's pickled instance state. OrderedDict satisfies both.
CHECKPOINT_GLOBALS = [
    (OrderedDict, "yacs.config.CfgNode"),
]


def _arguments(argv: list[str] | None = None) -> Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--entrypoint", required=True)
    parser.add_argument("--output-mime", required=True)
    parser.add_argument("--threshold", type=float, required=True)
    parser.add_argument("--method", choices=METHODS, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.entrypoint != ENTRYPOINT:
        raise SystemExit("unexpected signed-bundle entrypoint")
    if args.output_mime != OUTPUT_MIME:
        raise SystemExit(f"PartUV emits {OUTPUT_MIME} only")
    if not MIN_THRESHOLD <= args.threshold <= MAX_THRESHOLD:
        raise SystemExit(f"threshold must be {MIN_THRESHOLD:g}..{MAX_THRESHOLD:g}")
    if not 0 <= args.seed <= MAX_SEED:
        raise SystemExit(f"seed must be 0..{MAX_SEED}")
    return args


def load_input_path(input_root: Path) -> Path:
    """Validate /inputs/manifest.json and return the single mesh file path."""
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
        raise SystemExit("PartUV takes exactly one file in the mesh slot")
    item = manifest.files[0]
    path = input_root / item.name
    if path.is_symlink() or not path.is_file():
        raise SystemExit(f"{item.name} must be a regular file")
    if (
        not 1 <= item.size_bytes <= MAX_MESH_BYTES
        or path.stat().st_size != item.size_bytes
    ):
        raise SystemExit(
            f"{item.name} must match the manifest and hold 1..{MAX_MESH_BYTES} bytes"
        )
    if MESH_TYPES.get(path.suffix.lower()) != item.media_type:
        raise SystemExit(f"{item.name} must be a .glb or .obj file of its media type")
    return path


def load_and_validate_mesh(path: Path) -> trimesh.Trimesh:
    """Load an input mesh as a single non-empty finite triangle mesh with UVs stripped."""
    try:
        loaded = trimesh.load(
            str(path),
            force="scene" if path.suffix.lower() in {".glb", ".gltf"} else None,
        )
    except Exception as error:
        raise SystemExit(f"{path.name} could not be loaded as a mesh: {error}") from error
    if isinstance(loaded, trimesh.Scene):
        geoms = loaded.dump()
        if not geoms:
            raise SystemExit(f"{path.name} contains no geometry")
        loaded = trimesh.util.concatenate(geoms)
    if isinstance(loaded, list):
        if not loaded:
            raise SystemExit(f"{path.name} contains no geometry")
        loaded = trimesh.util.concatenate(loaded)
    if not isinstance(loaded, trimesh.Trimesh) or len(loaded.faces) == 0:
        raise SystemExit(f"{path.name} is not a triangle mesh with faces")
    if not np.isfinite(loaded.vertices).all():
        raise SystemExit(f"{path.name} contains non-finite vertices")
    extents = np.asarray(loaded.bounds[1] - loaded.bounds[0], dtype=np.float64)
    if not np.isfinite(extents).all() or float(extents.max()) <= 0.0:
        raise SystemExit(f"{path.name} has a degenerate bounding box")
    loaded.visual = trimesh.visual.ColorVisuals(mesh=loaded)
    return loaded


def write_runtime_config(path: Path, *, threshold: float, method: str) -> Path:
    """Write PartUV's YAML config with recipe knobs applied."""
    config = {
        "verbose": False,
        "save_stuff": False,
        "num_cuda_streams": 10,
        "pipeline": {
            "threshold": float(threshold),
            "parallelDepth": 10,
            "component_maxDepth": 10,
            "checkSelfIntersection": False,
            # Non-2-manifold edges are already split as seams by fix_mesh_trimesh before
            # unwrapping; keep checkNon2Manifold false so residual generative artifacts do
            # not abort the C++ pipeline.
            "checkNon2Manifold": False,
            "num_omp_threads": 8,
            "num_cuda_streams": 10,
        },
        "unwrap": {
            "method": method,
            "abf_iters": 5,
            "agg_parts": 10,
            "pamo": True,
            "usePamoFaceThreshold": 1000,
        },
    }
    path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    return path


def _job_deadline() -> float:
    try:
        seconds = int(os.environ["VONK_JOB_TIMEOUT_SECONDS"])
    except (KeyError, ValueError) as error:
        raise SystemExit("job must declare VONK_JOB_TIMEOUT_SECONDS") from error
    if not 1 <= seconds <= 3600:
        raise SystemExit("job timeout must be between 1 and 3600 seconds")
    return time.monotonic() + seconds


def _kill_group(process: subprocess.Popen[bytes]) -> None:
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    process.wait(timeout=KILL_GRACE_SECONDS)


def run_blender_pack(
    work_dir: Path, deadline: float, *, pack_script: Path = PACK_SCRIPT
) -> Path:
    """Pack ``work_dir/final_components.obj`` into ``work_dir/final_packed.obj`` with Blender."""
    blender = shutil.which("blender")
    if blender is None:
        raise SystemExit("blender executable is required for UV island packing")
    budget = deadline - time.monotonic() - PUBLISH_RESERVE_SECONDS
    if budget <= 0:
        raise SystemExit("PartUV job budget exhausted before UV packing")
    command = [
        blender,
        "--background",
        "--factory-startup",
        "--python",
        str(pack_script),
        "--",
        "--mesh_folder",
        str(work_dir),
    ]
    process = subprocess.Popen(command, start_new_session=True)
    try:
        code = process.wait(timeout=budget)
    except subprocess.TimeoutExpired:
        _kill_group(process)
        raise SystemExit("Blender UV packing exceeded the job budget") from None
    except BaseException:
        _kill_group(process)
        raise
    if code != 0:
        raise SystemExit(f"Blender UV packing failed with exit status {code}")
    packed = work_dir / "final_packed.obj"
    if not packed.is_file() or packed.stat().st_size == 0:
        raise SystemExit("Blender UV packing did not produce final_packed.obj")
    return packed


def glb_has_texcoord0(path: Path) -> bool:
    """Verify the GLB JSON chunk declares at least one primitive with TEXCOORD_0."""
    raw = path.read_bytes()
    if len(raw) < 20:
        return False
    magic, _version, length = struct.unpack_from("<III", raw, 0)
    if magic != 0x46546C67 or length > len(raw):
        return False
    chunk_length, chunk_type = struct.unpack_from("<II", raw, 12)
    if chunk_type != 0x4E4F534A or 20 + chunk_length > len(raw):
        return False
    doc = json.loads(raw[20 : 20 + chunk_length].decode("utf-8"))
    meshes = doc.get("meshes") or []
    return any(
        "TEXCOORD_0" in (primitive.get("attributes") or {})
        for mesh in meshes
        for primitive in (mesh.get("primitives") or [])
    )


def _uv_visual(uv: np.ndarray) -> trimesh.visual.texture.TextureVisuals:
    """Attach UVs without trimesh's empty_material(), which synthesizes a 2x2 PNG.

    On OBJ export that dummy image is written as ``material_0.png``, and on GLB export
    trimesh includes trailing 4-byte alignment spaces in the image bufferView's
    byteLength, failing ``validate_mesh_glb`` MIME validation.
    """
    return trimesh.visual.texture.TextureVisuals(
        uv=uv,
        material=trimesh.visual.material.PBRMaterial(),
    )


def export_packed_glb(packed_obj: Path, staged: Path) -> Path:
    """Load the Blender-packed OBJ, validate finite UVs, export and validate a GLB."""
    loaded = trimesh.load(
        str(packed_obj), force="mesh", process=False, skip_materials=True
    )
    if not isinstance(loaded, trimesh.Trimesh) or len(loaded.faces) == 0:
        raise SystemExit("packed OBJ is empty or not a triangle mesh")
    uv = getattr(loaded.visual, "uv", None)
    if uv is None or len(uv) != len(loaded.vertices):
        raise SystemExit("packed OBJ is missing per-vertex UV coordinates")
    uv_array = np.asarray(uv, dtype=np.float64)
    if not np.isfinite(uv_array).all():
        raise SystemExit("packed OBJ contains non-finite UV coordinates")
    mesh = trimesh.Trimesh(
        vertices=np.asarray(loaded.vertices, dtype=np.float64),
        faces=np.asarray(loaded.faces, dtype=np.int64),
        visual=_uv_visual(uv_array[:, :2]),
        process=False,
    )
    mesh.export(staged, file_type="glb")
    normalize_glb_json_padding(staged)
    try:
        validate_mesh_glb(staged, profile="geometry")
    except ValueError as error:
        raise SystemExit(f"PartUV wrote an invalid GLB: {error}") from error
    if not glb_has_texcoord0(staged):
        raise SystemExit("PartUV output GLB is missing TEXCOORD_0 UV attributes")
    return staged


def seed_all(seed: int) -> None:
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def unwrap_and_pack(
    mesh_path: Path, args: Namespace, work_dir: Path, deadline: float
) -> Path:
    import partuv
    import torch
    from partuv.preprocess_utils.manifold import fix_mesh_trimesh
    from partuv.preprocess_utils.partfield_official.run_PF import PFInferenceModel

    if not CHECKPOINT.is_file():
        raise SystemExit(f"required checkpoint is missing: {CHECKPOINT}")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    seed_all(args.seed)

    mesh = load_and_validate_mesh(mesh_path)
    mesh = fix_mesh_trimesh(mesh)
    preprocessed_obj = work_dir / "preprocessed.obj"
    mesh.export(str(preprocessed_obj), file_type="obj")

    with torch.serialization.safe_globals(CHECKPOINT_GLOBALS):
        pf_model = PFInferenceModel(checkpoint_path=str(CHECKPOINT), device=device)
    tree_dict, _root, _mesh = pf_model.process_face(
        str(preprocessed_obj),
        output_path=None,
        mesh=mesh,
        device=device,
        save_features=False,
        save_segmentation=False,
        seed=args.seed,
        sample_on_faces=10,
        sample_batch_size=100_000,
    )
    if not tree_dict:
        raise SystemExit("PartField produced an empty hierarchy tree")

    cfg_path = write_runtime_config(
        work_dir / "config.yaml", threshold=args.threshold, method=args.method
    )
    final_parts, _individual_parts = partuv.pipeline_numpy(
        V=np.asarray(mesh.vertices, dtype=np.float64),
        F=np.asarray(mesh.faces, dtype=np.int32),
        tree_dict=tree_dict,
        configPath=str(cfg_path),
        threshold=float(args.threshold),
    )
    if final_parts.num_components <= 0:
        raise SystemExit("PartUV returned no UV components")

    uv_component = final_parts.to_components()
    unwrapped_obj = work_dir / "final_components.obj"
    unwrapped_mesh = trimesh.Trimesh(
        vertices=np.asarray(uv_component.V, dtype=np.float64),
        faces=np.asarray(uv_component.F, dtype=np.int64),
        visual=_uv_visual(np.asarray(uv_component.UV, dtype=np.float64)[:, :2]),
        process=False,
    )
    unwrapped_mesh.export(str(unwrapped_obj), file_type="obj", include_normals=False)
    print(
        f"PartUV unwrapped {len(mesh.faces)} faces into {final_parts.num_components} "
        f"charts (distortion={final_parts.distortion:.4f}, method={args.method}, "
        f"threshold={args.threshold})",
        file=sys.stderr,
    )

    packed_obj = run_blender_pack(work_dir, deadline)
    return export_packed_glb(packed_obj, work_dir / OUTPUT_NAME)


def main(argv: list[str] | None = None) -> None:
    args = _arguments(argv)
    deadline = _job_deadline()
    mesh_path = load_input_path(INPUT_ROOT)
    scratch_root = args.output_dir / "tmp"
    scratch_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="vonk-partuv-", dir=scratch_root) as name:
        staged = unwrap_and_pack(mesh_path, args, Path(name), deadline)
        os.replace(staged, args.output_dir / OUTPUT_NAME)


if __name__ == "__main__":
    main()

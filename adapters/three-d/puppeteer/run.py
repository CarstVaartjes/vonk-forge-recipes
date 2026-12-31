"""Offline Puppeteer rigging adapter: one unrigged GLB/OBJ mesh in, one rigged GLB out.

Runs Puppeteer's two-stage rigging pipeline (autoregressive skeleton generation conditioned on
Michelangelo shape latents, then topology-aware joint-attention skinning conditioned on
Michelangelo and PartField features) as isolated subprocesses so each stage's ``utils`` and
``third_partys`` packages never collide and Stage 1 VRAM is released before Stage 2 loads.

Also provides a pure-PyTorch ``torch_scatter`` shim (no aarch64/CUDA 13 wheel), stubs unused
PartField dataloader/boto3 imports, and exports a rigged glTF 2.0 binary via ``pygltflib``
instead of ``bpy`` (no aarch64 PyPI wheel).
"""

from __future__ import annotations

import argparse
import importlib.machinery
import os
import subprocess
import sys
import tempfile
import time
import types
from argparse import Namespace
from collections import OrderedDict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import trimesh
from glb_validation import normalize_glb_json_padding, validate_mesh_glb
from pygltflib import (
    ARRAY_BUFFER,
    ELEMENT_ARRAY_BUFFER,
    FLOAT,
    GLTF2,
    MAT4,
    SCALAR,
    UNSIGNED_INT,
    UNSIGNED_SHORT,
    VEC3,
    VEC4,
    Accessor,
    Attributes,
    Buffer,
    BufferView,
    Mesh,
    Node,
    Primitive,
    Scene,
    Skin,
)
from pygltflib import Asset as GltfAsset
from scipy.spatial import cKDTree
from vonk_agent_protocol.job_inputs import RecipeJobInputManifest

SOURCE_ROOT = Path("/opt/puppeteer")
INPUT_ROOT = Path("/inputs")
OPT_CONFIG_DIR = SOURCE_ROOT / "models/opt-350m"
SKELETON_CKPT = Path("/models/target/skeleton_ckpts/puppeteer_skeleton_w_diverse_pose.pth")
SKINNING_CKPT = Path("/models/target/skinning_ckpts/puppeteer_skin_w_diverse_pose_depth1.pth")
MICHELANGELO_CKPT = Path(
    "/models/michelangelo/checkpoints/aligned_shape_latents/shapevae-256.ckpt"
)
PARTFIELD_CKPT = Path("/models/partfield/model_objaverse.ckpt")
OUTPUT_MIME = "model/gltf-binary"
OUTPUT_NAME = "output.glb"
MAX_MANIFEST_BYTES = 262_144
MAX_MESH_BYTES = 256 * 1024 * 1024
MAX_SEED = 2**31 - 1
MAX_JOINTS = 70
MAX_INFLUENCES = 4
QUERY_NUM = 8192
FILTER_THRESHOLD = 0.35
MESH_TYPES = {
    ".glb": "model/gltf-binary",
    ".obj": "model/obj",
}


def _stub_module(name: str) -> types.ModuleType:
    module = types.ModuleType(name)
    module.__spec__ = importlib.machinery.ModuleSpec(name, loader=None)
    return module


def install_torch_scatter_shim() -> None:
    """Install a pure-PyTorch ``torch_scatter`` shim providing ``scatter_mean`` and ``scatter_max``."""
    if "torch_scatter" in sys.modules:
        return
    module = _stub_module("torch_scatter")

    def _broadcast(src: torch.Tensor, other: torch.Tensor, dim: int) -> torch.Tensor:
        if dim < 0:
            dim = src.dim() + dim
        if other.dim() == 1:
            for _ in range(0, dim):
                other = other.unsqueeze(0)
        for _ in range(other.dim(), src.dim()):
            other = other.unsqueeze(-1)
        return other.expand(src.size())

    def scatter_mean(
        src: torch.Tensor,
        index: torch.Tensor,
        dim: int = -1,
        out: torch.Tensor | None = None,
        dim_size: int | None = None,
    ) -> torch.Tensor:
        if dim < 0:
            dim = src.dim() + dim
        idx = _broadcast(src, index.long(), dim)
        if out is None:
            size = list(src.size())
            size[dim] = dim_size if dim_size is not None else (int(index.max()) + 1 if index.numel() else 0)
            out = src.new_zeros(size)
        sums = out.scatter_add(dim, idx, src)
        ones = src.new_ones(src.size())
        counts = out.new_zeros(out.size()).scatter_add(dim, idx, ones)
        return sums / counts.clamp(min=1.0)

    def scatter_max(
        src: torch.Tensor,
        index: torch.Tensor,
        dim: int = -1,
        out: torch.Tensor | None = None,
        dim_size: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if dim < 0:
            dim = src.dim() + dim
        idx = _broadcast(src, index.long(), dim)
        if out is None:
            size = list(src.size())
            size[dim] = dim_size if dim_size is not None else (int(index.max()) + 1 if index.numel() else 0)
            out = torch.full(size, float("-inf"), dtype=src.dtype, device=src.device)
        else:
            out = out.clone()
        out.scatter_reduce_(dim, idx, src, reduce="amax", include_self=True)
        out = torch.where(torch.isinf(out) & (out < 0), torch.zeros_like(out), out)
        # Argmax index fallback matching torch_scatter's (values, argmax) signature.
        argmax = torch.zeros_like(out, dtype=torch.long)
        return out, argmax

    module.scatter_mean = scatter_mean  # type: ignore[attr-defined]
    module.scatter_max = scatter_max  # type: ignore[attr-defined]
    sys.modules["torch_scatter"] = module


def install_skeleton_stubs() -> None:
    """Stub unused pyrender wrapper imported at module level by ``skeleton/utils/save_utils.py``."""
    mod_name = "data_utils.pyrender_wrapper"
    if mod_name not in sys.modules:
        wrapper = _stub_module(mod_name)
        setattr(wrapper, "PyRenderWrapper", type("PyRenderWrapper", (), {}))
        sys.modules[mod_name] = wrapper


def install_partfield_stubs() -> None:
    """Stub unused PartField/SkinData imports before importing skinning modules."""
    for name in ("boto3", "h5py"):
        if name not in sys.modules:
            sys.modules[name] = _stub_module(name)
    if "plyfile" not in sys.modules:
        ply = _stub_module("plyfile")
        for cls_name in ("PlyData", "PlyElement"):
            setattr(ply, cls_name, type(cls_name, (), {}))
        sys.modules["plyfile"] = ply
    dl_name = "third_partys.PartField.partfield.dataloader"
    if dl_name not in sys.modules:
        dl = _stub_module(dl_name)
        for cls_name in ("Demo_Dataset", "Demo_Remesh_Dataset", "Correspondence_Demo_Dataset"):
            setattr(dl, cls_name, type(cls_name, (), {}))
        sys.modules[dl_name] = dl


def _arguments(argv: list[str] | None = None) -> Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("orchestrate", "skeleton", "skinning"), default="orchestrate")
    parser.add_argument("--output-mime", default=OUTPUT_MIME)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--marching-cubes", choices=("true", "false"), default="true")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--work-dir", type=Path, default=None)
    parser.add_argument("--mesh-obj", type=Path, default=None)
    parser.add_argument("--rig-txt", type=Path, default=None)
    parser.add_argument("--skin-npy", type=Path, default=None)
    args = parser.parse_args(argv)
    if args.output_mime != OUTPUT_MIME:
        raise SystemExit(f"Puppeteer emits {OUTPUT_MIME} only")
    if not 0 <= args.seed <= MAX_SEED:
        raise SystemExit(f"seed must be 0..{MAX_SEED}")
    if args.stage == "orchestrate" and args.output_dir is None:
        raise SystemExit("--output-dir is required")
    return args


def _job_deadline() -> float:
    try:
        seconds = int(os.environ["VONK_JOB_TIMEOUT_SECONDS"])
    except (KeyError, ValueError) as error:
        raise SystemExit("job must declare VONK_JOB_TIMEOUT_SECONDS") from error
    if not 1 <= seconds <= 3600:
        raise SystemExit("job timeout must be between 1 and 3600 seconds")
    return time.monotonic() + seconds


def _check_deadline(deadline: float) -> None:
    if time.monotonic() >= deadline:
        raise SystemExit("rigging exceeded the declared job budget")


def load_input_path(input_root: Path) -> Path:
    """Return the single verified ``mesh`` input file from ``/inputs``."""
    manifest_path = input_root / "manifest.json"
    if (
        not input_root.is_dir()
        or input_root.is_symlink()
        or manifest_path.is_symlink()
        or not manifest_path.is_file()
        or manifest_path.stat().st_size > MAX_MANIFEST_BYTES
    ):
        raise SystemExit("a regular, bounded Vonk job input manifest is required")
    try:
        manifest = RecipeJobInputManifest.model_validate_json(manifest_path.read_bytes())
    except (OSError, ValueError) as error:
        raise SystemExit(f"invalid Vonk job input manifest: {error}") from error
    if len(manifest.files) != 1 or manifest.files[0].slot != "mesh":
        raise SystemExit("Puppeteer requires exactly one file in the mesh slot")
    item = manifest.files[0]
    suffix = Path(item.name).suffix.lower()
    if suffix not in MESH_TYPES or item.media_type != MESH_TYPES[suffix]:
        raise SystemExit("the mesh input must be a .glb or .obj file")
    if {entry.name for entry in input_root.iterdir()} != {item.name, "manifest.json"}:
        raise SystemExit("job input files do not match the manifest")
    path = input_root / item.name
    if path.is_symlink() or not path.is_file():
        raise SystemExit("the mesh input must be a regular file")
    if not 1 <= item.size_bytes <= MAX_MESH_BYTES:
        raise SystemExit("the mesh input must hold 1 byte to 256 MiB")
    if path.stat().st_size != item.size_bytes:
        raise SystemExit("mesh size does not match the job manifest")
    if suffix == ".glb":
        try:
            validate_mesh_glb(path, profile="geometry")
        except ValueError as error:
            raise SystemExit(f"Puppeteer input is not a valid GLB mesh: {error}") from error
    return path


def load_mesh(path: Path) -> trimesh.Trimesh:
    """Load a GLB or OBJ as a single finite triangle mesh."""
    loaded = trimesh.load(path, force="mesh", process=False)
    if not isinstance(loaded, trimesh.Trimesh) or loaded.is_empty:
        raise SystemExit("input file does not contain a non-empty mesh")
    vertices = np.asarray(loaded.vertices, dtype=np.float32)
    faces = np.asarray(loaded.faces, dtype=np.int64)
    if (
        vertices.ndim != 2
        or vertices.shape[1] != 3
        or faces.ndim != 2
        or faces.shape[1] != 3
        or not len(faces)
        or not np.isfinite(vertices).all()
    ):
        raise SystemExit("input mesh must contain finite triangle geometry")
    return trimesh.Trimesh(vertices=vertices, faces=faces, process=False)


def parse_rig_txt(rig_path: Path) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Parse RigNet-style ``joints``/``root``/``hier`` lines into names, positions, parent indices."""
    names: list[str] = []
    name_to_idx: dict[str, int] = {}
    positions: list[list[float]] = []
    hier: list[tuple[str, str]] = []
    root_name: str | None = None
    for raw in rig_path.read_text(encoding="utf-8").splitlines():
        parts = raw.strip().split()
        if not parts:
            continue
        if parts[0] == "joints" and len(parts) >= 5:
            name = parts[1]
            if name not in name_to_idx:
                name_to_idx[name] = len(names)
                names.append(name)
                positions.append([float(parts[2]), float(parts[3]), float(parts[4])])
        elif parts[0] == "root" and len(parts) >= 2:
            root_name = parts[1]
        elif parts[0] == "hier" and len(parts) >= 3:
            hier.append((parts[1], parts[2]))
    if not names:
        raise SystemExit("Puppeteer skeleton stage produced no joints")
    parents = np.full(len(names), -1, dtype=np.int32)
    for parent_name, child_name in hier:
        if parent_name in name_to_idx and child_name in name_to_idx:
            p_idx = name_to_idx[parent_name]
            c_idx = name_to_idx[child_name]
            if p_idx != c_idx and parents[c_idx] == -1:
                parents[c_idx] = p_idx
    if root_name in name_to_idx:
        parents[name_to_idx[root_name]] = -1
    return names, np.asarray(positions, dtype=np.float32), parents


def _append_blob(blob: bytearray, value: bytes) -> tuple[int, int]:
    while len(blob) % 4:
        blob.append(0)
    offset = len(blob)
    blob.extend(value)
    return offset, len(value)


def export_rigged_glb(
    vertices: np.ndarray,
    faces: np.ndarray,
    joint_names: list[str],
    joints_pos: np.ndarray,
    parents: np.ndarray,
    skin_weights: np.ndarray,
    output: Path,
) -> None:
    """Write a valid glTF 2.0 binary with mesh, skeleton hierarchy, and linear-blend skinning."""
    vertices = np.asarray(vertices, dtype=np.float32)
    faces = np.asarray(faces, dtype=np.uint32).reshape(-1)
    joints_pos = np.asarray(joints_pos, dtype=np.float32)
    parents = np.asarray(parents, dtype=np.int32).reshape(-1)
    skin_weights = np.asarray(skin_weights, dtype=np.float32)
    num_joints = len(joints_pos)
    if vertices.ndim != 2 or vertices.shape[1] != 3 or not len(vertices):
        raise SystemExit("Puppeteer received invalid vertices")
    if num_joints == 0 or joints_pos.shape != (num_joints, 3):
        raise SystemExit("Puppeteer predicted no valid joints")
    if skin_weights.shape != (len(vertices), num_joints):
        raise SystemExit("Puppeteer skinning weights do not match vertices/joints")

    mesh = trimesh.Trimesh(vertices=vertices, faces=faces.reshape(-1, 3), process=False)
    normals = np.asarray(mesh.vertex_normals, dtype=np.float32)

    k = min(MAX_INFLUENCES, num_joints)
    top = np.argpartition(skin_weights, -k, axis=1)[:, -k:]
    weights = np.take_along_axis(skin_weights, top, axis=1)
    order = np.argsort(weights, axis=1)[:, ::-1]
    joint_indices = np.take_along_axis(top, order, axis=1).astype(np.uint16)
    weights = np.take_along_axis(weights, order, axis=1).astype(np.float32)
    if k < MAX_INFLUENCES:
        pad = MAX_INFLUENCES - k
        joint_indices = np.pad(joint_indices, ((0, 0), (0, pad)), mode="constant")
        weights = np.pad(weights, ((0, 0), (0, pad)), mode="constant")
    row_sums = weights.sum(axis=1, keepdims=True)
    zero_rows = row_sums[:, 0] <= 1e-8
    weights = np.where(zero_rows[:, None], 0.0, weights / np.maximum(row_sums, 1e-8))
    if np.any(zero_rows):
        weights[zero_rows, 0] = 1.0
        joint_indices[zero_rows, 0] = 0
    weights = weights.astype(np.float32)

    inverse_bind = np.broadcast_to(np.eye(4, dtype=np.float32), (num_joints, 4, 4)).copy()
    inverse_bind[:, :3, 3] = -joints_pos
    inverse_bind_col = inverse_bind.transpose(0, 2, 1).astype(np.float32)

    blob = bytearray()
    views: list[BufferView] = []
    accessors: list[Accessor] = []

    def add_accessor(
        array: np.ndarray, component: int, kind: str, target: int | None = None
    ) -> int:
        contiguous = np.ascontiguousarray(array)
        offset, length = _append_blob(blob, contiguous.tobytes())
        views.append(BufferView(buffer=0, byteOffset=offset, byteLength=length, target=target))
        item = Accessor(
            bufferView=len(views) - 1,
            byteOffset=0,
            componentType=component,
            count=len(contiguous),
            type=kind,
        )
        if kind == VEC3:
            item.min = contiguous.min(axis=0).astype(float).tolist()
            item.max = contiguous.max(axis=0).astype(float).tolist()
        accessors.append(item)
        return len(accessors) - 1

    pos_acc = add_accessor(vertices, FLOAT, VEC3, ARRAY_BUFFER)
    norm_acc = add_accessor(normals, FLOAT, VEC3, ARRAY_BUFFER)
    joints_acc = add_accessor(joint_indices, UNSIGNED_SHORT, VEC4, ARRAY_BUFFER)
    weights_acc = add_accessor(weights, FLOAT, VEC4, ARRAY_BUFFER)
    idx_acc = add_accessor(faces, UNSIGNED_INT, SCALAR, ELEMENT_ARRAY_BUFFER)
    ibm_acc = add_accessor(inverse_bind_col, FLOAT, MAT4)

    nodes = [Node(name="Rigged mesh", mesh=0, skin=0)]
    for index in range(num_joints):
        parent = int(parents[index])
        local_pos = joints_pos[index] if parent < 0 else (joints_pos[index] - joints_pos[parent])
        children = (np.flatnonzero(parents == index) + 1).astype(int).tolist()
        nodes.append(
            Node(
                name=joint_names[index],
                translation=local_pos.astype(float).tolist(),
                children=children or None,
            )
        )
    roots = (np.flatnonzero(parents < 0) + 1).astype(int).tolist()
    gltf = GLTF2(
        asset=GltfAsset(version="2.0", generator="Vonk Forge Puppeteer adapter"),
        scenes=[Scene(nodes=[0, *roots])],
        scene=0,
        nodes=nodes,
        meshes=[
            Mesh(
                primitives=[
                    Primitive(
                        attributes=Attributes(
                            POSITION=pos_acc,
                            NORMAL=norm_acc,
                            JOINTS_0=joints_acc,
                            WEIGHTS_0=weights_acc,
                        ),
                        indices=idx_acc,
                    )
                ]
            )
        ],
        skins=[
            Skin(
                inverseBindMatrices=ibm_acc,
                joints=list(range(1, num_joints + 1)),
                skeleton=roots[0] if len(roots) == 1 else None,
            )
        ],
        buffers=[Buffer(byteLength=len(blob))],
        bufferViews=views,
        accessors=accessors,
    )
    gltf.set_binary_blob(bytes(blob))
    gltf.save_binary(output)


def _defaultdict_standin(*_args: Any) -> OrderedDict[Any, Any]:
    """Build an OrderedDict for pickled ``collections.defaultdict``.

    PyTorch's WeightsUnpickler only allows SETITEM/SETITEMS on exact ``dict``, ``OrderedDict``,
    or ``Counter`` types, rejecting ``defaultdict`` itself.
    """
    return OrderedDict()


def _skeleton_skinning_checkpoint_globals() -> list[Any]:
    """Minimal ``safe_globals`` allowlist for ``SKELETON_CKPT`` and ``SKINNING_CKPT``."""
    return [Namespace]


def _partfield_checkpoint_globals() -> list[Any]:
    """Minimal ``safe_globals`` allowlist for ``PARTFIELD_CKPT``.

    PyTorch's WeightsUnpickler only allows SETITEM/SETITEMS on exact ``dict``, ``OrderedDict``,
    or ``Counter`` types (rejecting dict subclasses such as ``yacs.config.CfgNode``), and plain
    ``dict`` has no ``__dict__`` for BUILD when restoring ``CfgNode``'s pickled instance state.
    ``OrderedDict`` satisfies both.
    """
    return [(OrderedDict, "yacs.config.CfgNode")]


def _michelangelo_checkpoint_globals() -> list[Any]:
    """Minimal ``safe_globals`` allowlist for ``MICHELANGELO_CKPT`` (``shapevae-256.ckpt``).

    PyTorch's WeightsUnpickler maps protocol-2 ``__builtin__.{dict,list,long}`` to
    ``builtins.{dict,list,int}`` (used as ``defaultdict`` factories in the checkpoint).
    """
    from omegaconf.base import ContainerMetadata, Metadata
    from omegaconf.dictconfig import DictConfig
    from omegaconf.listconfig import ListConfig
    from omegaconf.nodes import AnyNode

    scalar_fn = np.float64(0).__reduce__()[0]
    return [
        (_defaultdict_standin, "collections.defaultdict"),
        dict,
        list,
        int,
        np.dtype,
        type(np.dtype("float64")),
        (scalar_fn, "numpy.core.multiarray.scalar"),
        ContainerMetadata,
        Metadata,
        DictConfig,
        ListConfig,
        AnyNode,
        (Any, "typing.Any"),
    ]


def _run_skeleton_stage(mesh_obj: Path, rig_txt: Path, seed: int, marching_cubes: bool) -> None:
    install_skeleton_stubs()
    skel_root = SOURCE_ROOT / "skeleton"
    sys.path.insert(0, str(skel_root))
    os.chdir(skel_root)
    from data_utils.save_npz import normalize_to_unit_cube
    from skeleton_models.skeletongen import SkeletonGPT
    from utils.mesh_to_pc import MeshProcessor
    from utils.save_utils import (
        merge_duplicate_joints_and_fix_bones,
        pred_joints_and_bones,
        save_skeleton_to_txt_joint,
    )

    torch.manual_seed(seed)
    np.random.seed(seed)
    ns = Namespace(
        input_pc_num=8192,
        num_beams=1,
        llm=str(OPT_CONFIG_DIR),
        pad_id=-1,
        n_discrete_size=128,
        n_max_bones=100,
        seed=seed,
        precision="fp16",
        batchsize_per_gpu=1,
        hier_order=False,
        joint_token=True,
        seq_shuffle=True,
    )
    with torch.serialization.safe_globals(_michelangelo_checkpoint_globals()):
        model = SkeletonGPT(ns)
    model = model.cuda()
    with torch.serialization.safe_globals(_skeleton_skinning_checkpoint_globals()):
        pkg = torch.load(SKELETON_CKPT, map_location="cpu", weights_only=True)
    model.load_state_dict(pkg["model"])
    model.eval()

    mesh = trimesh.load(mesh_obj, force="mesh")
    pc_normal = MeshProcessor.convert_meshes_to_point_clouds(
        [mesh], 8192, apply_marching_cubes=marching_cubes, octree_depth=7
    )[0]
    pc_coor, center, scale = normalize_to_unit_cube(pc_normal[:, :3], scale_factor=0.9995)
    normals = pc_normal[:, 3:].astype(np.float32)
    pc_coor = pc_coor.astype(np.float32)
    bounds = np.array([pc_coor.min(axis=0), pc_coor.max(axis=0)])
    pc_center = (bounds[0] + bounds[1]) * 0.5
    pc_scale = float((bounds[1] - bounds[0]).max() + 1e-5)

    batch = {
        "pc_normal": torch.from_numpy(
            np.concatenate([pc_coor, normals], axis=-1, dtype=np.float16)
        )
        .unsqueeze(0)
        .cuda()
    }
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.float16):
        pred_bone_coords = model.generate(batch)
    if pred_bone_coords is None:
        raise SystemExit("Puppeteer skeleton generator returned no valid bones")
    pred_joints, pred_bones = pred_joints_and_bones(pred_bone_coords[0].cpu().numpy().squeeze())
    pred_joints, pred_bones = merge_duplicate_joints_and_fix_bones(pred_joints, pred_bones)
    pred_joints_denorm = (pred_joints * pc_scale + pc_center) / scale + center
    save_skeleton_to_txt_joint(pred_joints_denorm, pred_bones, str(rig_txt))


def _run_skinning_stage(mesh_obj: Path, rig_txt: Path, skin_npy: Path, seed: int) -> None:
    install_torch_scatter_shim()
    install_partfield_stubs()
    skin_root = SOURCE_ROOT / "skinning"
    sys.path.insert(0, str(skin_root))
    os.chdir(skin_root)
    import skinning_models.models as skin_models
    from utils.skin_data import SkinData
    from utils.util import post_filter

    torch.manual_seed(seed)
    np.random.seed(seed)
    ns = Namespace(
        batch_size=1,
        model="SkinningNetStacked",
        device="cuda",
        seed=seed,
        num_workers=0,
        depth=1,
        max_joints=MAX_JOINTS,
        use_TAJA=True,
        mesh_folder=str(mesh_obj.parent),
        input_skel_folder=str(rig_txt.parent),
        post_filter=True,
    )
    dataset = SkinData(ns, mode="generate", query_num=QUERY_NUM)
    if len(dataset) != 1:
        raise SystemExit("Puppeteer skinning stage expected one mesh/skeleton pair")
    sample_points, pc_w_norm, skeleton, valid_mask, dist_graph, vertices, _name, edges = dataset[0]
    if skeleton.shape[0] > MAX_JOINTS:
        raise SystemExit(f"Puppeteer skeleton exceeded {MAX_JOINTS} joints")

    with torch.serialization.safe_globals(
        _michelangelo_checkpoint_globals() + _partfield_checkpoint_globals()
    ):
        model = skin_models.SkinningNetStacked(ns)
    model = model.cuda()
    if PARTFIELD_CKPT.is_file():
        with torch.serialization.safe_globals(_partfield_checkpoint_globals()):
            pf_state = torch.load(PARTFIELD_CKPT, map_location="cpu", weights_only=True)
        model.point_embed.model.load_state_dict(pf_state["state_dict"])
    with torch.serialization.safe_globals(_skeleton_skinning_checkpoint_globals()):
        pkg = torch.load(SKINNING_CKPT, map_location="cpu", weights_only=True)
    model.load_state_dict(pkg["model"])
    model.eval()

    with torch.no_grad(), torch.autocast(device_type="cuda", enabled=False):
        pred = model(
            sample_points.unsqueeze(0).cuda(),
            skeleton.unsqueeze(0).cuda(),
            pc_w_norm.unsqueeze(0).cuda(),
            dist_graph.unsqueeze(0).cuda(),
            valid_mask=valid_mask.unsqueeze(0).cuda(),
        )[0].cpu().numpy()

    valid_idx = np.where(valid_mask.numpy())[0]
    if len(valid_idx) == 0:
        raise SystemExit("Puppeteer skinning stage found no valid joints")
    tree = cKDTree(sample_points[:, :3].numpy())
    _, nn_idx = tree.query(vertices.numpy())
    skin = pred[nn_idx][:, valid_idx]
    skin = post_filter(skin, edges.numpy(), num_ring=1)
    skin[skin < np.max(skin, axis=1, keepdims=True) * FILTER_THRESHOLD] = 0.0
    skin = skin / (skin.sum(axis=1, keepdims=True) + 1e-10)
    np.save(skin_npy, skin.astype(np.float32))


def _orchestrate(args: Namespace) -> None:
    deadline = _job_deadline()
    for required in (SKELETON_CKPT, SKINNING_CKPT, MICHELANGELO_CKPT, PARTFIELD_CKPT):
        if not required.is_file():
            raise SystemExit(f"pinned Puppeteer model file missing: {required}")
    mesh_path = load_input_path(INPUT_ROOT)
    mesh = load_mesh(mesh_path)
    _check_deadline(deadline)

    scratch = args.output_dir / "tmp"
    scratch.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="vonk-puppeteer-", dir=scratch) as work:
        work_dir = Path(work)
        skel_in = work_dir / "mesh"
        skel_out = work_dir / "skel"
        skel_in.mkdir()
        skel_out.mkdir()
        mesh_obj = skel_in / "asset.obj"
        rig_txt = skel_out / "asset.txt"
        skin_npy = work_dir / "asset_skin.npy"
        mesh.export(mesh_obj)

        remaining = max(1, int(deadline - time.monotonic()))
        subprocess.run(
            [
                sys.executable,
                str(Path(__file__).resolve()),
                "--stage",
                "skeleton",
                "--seed",
                str(args.seed),
                "--marching-cubes",
                args.marching_cubes,
                "--mesh-obj",
                str(mesh_obj),
                "--rig-txt",
                str(rig_txt),
            ],
            check=True,
            timeout=remaining,
        )
        _check_deadline(deadline)
        remaining = max(1, int(deadline - time.monotonic()))
        subprocess.run(
            [
                sys.executable,
                str(Path(__file__).resolve()),
                "--stage",
                "skinning",
                "--seed",
                str(args.seed),
                "--mesh-obj",
                str(mesh_obj),
                "--rig-txt",
                str(rig_txt),
                "--skin-npy",
                str(skin_npy),
            ],
            check=True,
            timeout=remaining,
        )
        _check_deadline(deadline)

        joint_names, joints_pos, parents = parse_rig_txt(rig_txt)
        skin_weights = np.load(skin_npy)
        staged = work_dir / OUTPUT_NAME
        export_rigged_glb(
            np.asarray(mesh.vertices, dtype=np.float32),
            np.asarray(mesh.faces, dtype=np.uint32),
            joint_names,
            joints_pos,
            parents,
            skin_weights,
            staged,
        )
        normalize_glb_json_padding(staged)
        try:
            validate_mesh_glb(staged, profile="skinned")
        except ValueError as error:
            raise SystemExit(f"Puppeteer produced an invalid GLB artifact: {error}") from error
        _check_deadline(deadline)
        os.replace(staged, args.output_dir / OUTPUT_NAME)


def main(argv: list[str] | None = None) -> None:
    args = _arguments(argv)
    if args.stage == "orchestrate":
        _orchestrate(args)
    elif args.stage == "skeleton":
        _run_skeleton_stage(
            args.mesh_obj, args.rig_txt, args.seed, args.marching_cubes == "true"
        )
    elif args.stage == "skinning":
        _run_skinning_stage(args.mesh_obj, args.rig_txt, args.skin_npy, args.seed)


if __name__ == "__main__":
    main()

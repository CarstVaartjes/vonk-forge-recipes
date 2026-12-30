"""Offline RigAnything job adapter: one unrigged GLB/OBJ mesh in, one rigged GLB out.

Replaces upstream's ``bpy``-based I/O (no PyPI aarch64 wheel) with ``trimesh`` loading and a
pure-Python ``pygltflib`` rigged-GLB exporter, staying directly in glTF Y-up coordinates (which
upstream's bpy import + rotation cancel back to). Also patches ``CustomCausalAttention.forward`` so
its cached keys/values match ``q.dtype`` under ``bf16`` autocast instead of casting to ``fp16``.
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
import time
from argparse import Namespace
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
import trimesh
import yaml
from easydict import EasyDict as edict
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
from vonk_agent_protocol.job_inputs import RecipeJobInputManifest

SOURCE_ROOT = Path("/opt/riganything")
INPUT_ROOT = Path("/inputs")
MODEL_ROOT = Path("/models/target")
CONFIG_PATH = MODEL_ROOT / "config.yaml"
CHECKPOINT_PATH = MODEL_ROOT / "riganything_ckpt.pt"
OUTPUT_MIME = "model/gltf-binary"
OUTPUT_NAME = "output.glb"
MAX_MANIFEST_BYTES = 262_144
MAX_MESH_BYTES = 256 * 1024 * 1024
MAX_SEED = 2**31 - 1
MESH_TYPES = {
    ".glb": "model/gltf-binary",
    ".obj": "model/obj",
}
NUM_POINTS = 1024
SMOOTH_ITERATIONS = 10
SMOOTH_NEIGHBOR_FACTOR = 0.35
TOP_K_WEIGHTS = 5
WEIGHT_THRESHOLD = 0.068
MAX_INFLUENCES = 4


def _arguments(argv: list[str] | None = None) -> Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-mime", required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.output_mime != OUTPUT_MIME:
        raise SystemExit(f"RigAnything emits {OUTPUT_MIME} only")
    if not 0 <= args.seed <= MAX_SEED:
        raise SystemExit(f"seed must be 0..{MAX_SEED}")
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
        manifest = RecipeJobInputManifest.model_validate_json(
            manifest_path.read_bytes()
        )
    except (OSError, ValueError) as error:
        raise SystemExit(f"invalid Vonk job input manifest: {error}") from error
    if len(manifest.files) != 1 or manifest.files[0].slot != "mesh":
        raise SystemExit("RigAnything requires exactly one file in the mesh slot")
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
            raise SystemExit(f"RigAnything input is not a valid GLB mesh: {error}") from error
    return path


def load_mesh(path: Path) -> trimesh.Trimesh:
    """Load a GLB or OBJ as a single finite triangle mesh in Y-up coordinates."""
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


def sample_pointcloud(
    mesh: trimesh.Trimesh, num_points: int, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Sample ``num_points`` surface points and unit normals, normalized to unit extent."""
    sample_seed = int(rng.integers(0, MAX_SEED))
    points, face_idx = trimesh.sample.sample_surface_even(
        mesh, num_points, seed=sample_seed
    )
    if len(points) == 0:
        points, face_idx = trimesh.sample.sample_surface(
            mesh, num_points, seed=sample_seed
        )
    points = np.asarray(points, dtype=np.float32)
    normals = np.asarray(mesh.face_normals[face_idx], dtype=np.float32)
    replace = len(points) < num_points
    indices = rng.choice(len(points), num_points, replace=replace)
    points = points[indices]
    normals = normals[indices]
    norm = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = np.where(norm > 1e-8, normals / np.maximum(norm, 1e-8), np.array([0.0, 1.0, 0.0], dtype=np.float32))
    center = (points.max(axis=0) + points.min(axis=0)) * 0.5
    centered = points - center
    scale = float(np.max(np.abs(centered)))
    if scale < 1e-8:
        raise SystemExit("input mesh is degenerate (zero bounding extent)")
    return centered / scale, normals.astype(np.float32), center.astype(np.float32), scale


def smooth_weights_per_vertex(
    mesh: trimesh.Trimesh,
    weights: np.ndarray,
    iterations: int = SMOOTH_ITERATIONS,
    neighbor_factor: float = SMOOTH_NEIGHBOR_FACTOR,
) -> np.ndarray:
    """Upstream neighbor-averaging skin weight smoothing."""
    smoothed = weights.copy()
    vertex_neighbors = mesh.vertex_neighbors
    for _ in range(iterations):
        updated = smoothed.copy()
        for index in range(len(mesh.vertices)):
            neighbors = vertex_neighbors[index]
            if len(neighbors) > 0:
                neighbor_avg = np.mean(smoothed[neighbors], axis=0)
                blended = (1.0 - neighbor_factor) * smoothed[index] + neighbor_factor * neighbor_avg
                total = float(np.sum(blended))
                if total > 0.0:
                    blended = blended / total
                updated[index] = blended
        smoothed = updated
    return smoothed


def postprocess_skinning(
    mesh: trimesh.Trimesh,
    raw_weights: np.ndarray,
    full_random_idx_inv: np.ndarray,
) -> np.ndarray:
    """Apply upstream top-k softmax, thresholding, normalization, and neighbor smoothing."""
    tensor = torch.from_numpy(np.asarray(raw_weights, dtype=np.float32))
    k = min(TOP_K_WEIGHTS, tensor.shape[1])
    _, indices = torch.topk(tensor, k=k, dim=1)
    masked = torch.full_like(tensor, -9999.0)
    masked.scatter_(1, indices, tensor.gather(1, indices))
    probs = F.softmax(masked, dim=1)
    probs[probs < WEIGHT_THRESHOLD] = 0.0
    probs = probs / (probs.sum(dim=1, keepdim=True) + 1e-6)
    vert_weights = probs.numpy()[full_random_idx_inv]
    smoothed = smooth_weights_per_vertex(mesh, vert_weights)
    return smoothed / (smoothed.sum(axis=1, keepdims=True) + 1e-6)


def patch_attention_dtype(attention_cls: type[Any]) -> None:
    """Keep cached K/V in ``q.dtype`` so SDPA works under ``bf16`` autocast."""
    from einops import rearrange

    def forward(
        self: Any,
        x: torch.Tensor,
        subset_attention_size: int | None = None,
        attn_mask: torch.Tensor | None = None,
        start_pos: int = 0,
    ) -> torch.Tensor:
        batch_size, seq_len, _ = x.shape
        if attn_mask is None:
            attn_mask = self.attention_mask
        else:
            attn_mask = attn_mask.to(torch.bool).to(x.device)
        q, k, v = self.to_qkv(x).split(self.d, dim=2)
        if self.use_flashatt_v2:
            raise NotImplementedError("Flash attention v2 is not supported yet")
        q = rearrange(q, "b l (nh dh) -> b nh l dh", dh=self.d_head)
        k = rearrange(k, "b l (nh dh) -> b nh l dh", dh=self.d_head)
        v = rearrange(v, "b l (nh dh) -> b nh l dh", dh=self.d_head)
        end_pos = min(start_pos + seq_len, self.max_seq_len)
        if start_pos < self.max_seq_len:
            self.k_cache[:, :, start_pos:end_pos, :] = k[:, :, : end_pos - start_pos, :].to(
                self.k_cache.dtype
            )
            self.v_cache[:, :, start_pos:end_pos, :] = v[:, :, : end_pos - start_pos, :].to(
                self.v_cache.dtype
            )
        if subset_attention_size is not None and subset_attention_size < q.shape[2]:
            raise NotImplementedError("Subset attention is not supported yet")
        k_to_use = self.k_cache[:batch_size, :, :end_pos, :].to(q.dtype)
        v_to_use = self.v_cache[:batch_size, :, :end_pos, :].to(q.dtype)
        cache_mask = attn_mask[:, :end_pos] if attn_mask is not None else None
        out = F.scaled_dot_product_attention(
            q,
            k_to_use,
            v_to_use,
            dropout_p=self.attn_dropout if self.training else 0.0,
            attn_mask=cache_mask,
        )
        out = rearrange(out, "b nh l dh -> b l (nh dh)")
        return self.attn_fc_dropout(self.fc(out))

    attention_cls.forward = forward


def _sanitize_parents(parents: np.ndarray) -> np.ndarray:
    """Convert upstream self-parented root/acyclic array into glTF parent indices (-1 for roots)."""
    num_joints = len(parents)
    result = np.full(num_joints, -1, dtype=np.int32)
    for index in range(num_joints):
        parent = int(parents[index])
        if 0 <= parent < num_joints and parent != index and parent < index:
            result[index] = parent
    return result


def _append_blob(blob: bytearray, value: bytes) -> tuple[int, int]:
    while len(blob) % 4:
        blob.append(0)
    offset = len(blob)
    blob.extend(value)
    return offset, len(value)


def export_rigged_glb(
    vertices: np.ndarray,
    faces: np.ndarray,
    joints_pos: np.ndarray,
    parents_raw: np.ndarray,
    skin_weights: np.ndarray,
    output: Path,
) -> None:
    """Write a valid glTF 2.0 binary with mesh, skeleton hierarchy, and linear-blend skinning."""
    vertices = np.asarray(vertices, dtype=np.float32)
    faces = np.asarray(faces, dtype=np.uint32).reshape(-1)
    joints_pos = np.asarray(joints_pos, dtype=np.float32)
    skin_weights = np.asarray(skin_weights, dtype=np.float32)
    if vertices.ndim != 2 or vertices.shape[1] != 3 or not len(vertices):
        raise SystemExit("RigAnything produced invalid vertices")
    if joints_pos.ndim != 2 or joints_pos.shape[1] != 3 or not len(joints_pos):
        raise SystemExit("RigAnything predicted no valid joints")
    if skin_weights.shape != (len(vertices), len(joints_pos)):
        raise SystemExit("RigAnything skinning weights do not match vertices/joints")
    parents = _sanitize_parents(np.asarray(parents_raw, dtype=np.int32).reshape(-1))
    num_joints = len(joints_pos)

    mesh = trimesh.Trimesh(vertices=vertices, faces=faces.reshape(-1, 3), process=False)
    normals = np.asarray(mesh.vertex_normals, dtype=np.float32)

    # glTF 2.0 JOINTS_0/WEIGHTS_0 hold at most 4 influences per vertex.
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

    # Translation-only joint transforms in glTF Y-up world space -> inverse bind matrices are -pos.
    inverse_bind = np.broadcast_to(np.eye(4, dtype=np.float32), (num_joints, 4, 4)).copy()
    inverse_bind[:, :3, 3] = -joints_pos
    # glTF stores matrices in column-major order.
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
                name=f"Bone_{index}",
                translation=local_pos.astype(float).tolist(),
                children=children or None,
            )
        )
    roots = (np.flatnonzero(parents < 0) + 1).astype(int).tolist()
    gltf = GLTF2(
        asset=GltfAsset(version="2.0", generator="Vonk Forge RigAnything adapter"),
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


def _load_model(model_dir: Path, device: str) -> Any:
    config_file = model_dir / "config.yaml"
    ckpt_file = model_dir / "riganything_ckpt.pt"
    if not config_file.is_file() or not ckpt_file.is_file():
        raise SystemExit(f"pinned RigAnything model files missing under {model_dir}")
    config = edict(yaml.safe_load(config_file.read_text(encoding="utf-8")))
    sys.path.insert(0, str(SOURCE_ROOT))
    from model.ar_rig_diffusion import RigARDiffusion
    from model.utils_ar_transformer import CustomCausalAttention

    patch_attention_dtype(CustomCausalAttention)
    model = RigARDiffusion(config, device=device).to(device)
    checkpoint = torch.load(ckpt_file, map_location="cpu", weights_only=True)
    state = checkpoint["model"] if isinstance(checkpoint, dict) and "model" in checkpoint else checkpoint
    model.load_state_dict(state, strict=False)
    model.eval()
    return model


def _run_rigging(model: Any, mesh: trimesh.Trimesh, seed: int, device: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    points, normals, center, scale = sample_pointcloud(mesh, NUM_POINTS, rng)
    full_points = (np.asarray(mesh.vertices, dtype=np.float32) - center) / scale
    full_normals = np.asarray(mesh.vertex_normals, dtype=np.float32)
    perm = rng.permutation(len(full_points))
    inv_perm = np.argsort(perm)
    batch = {
        "pointcloud": torch.from_numpy(points).unsqueeze(0).to(device),
        "normals": torch.from_numpy(normals).unsqueeze(0).to(device),
        "full_pointcloud": torch.from_numpy(full_points[perm]).unsqueeze(0).to(device),
        "full_normals": torch.from_numpy(full_normals[perm]).unsqueeze(0).to(device),
        "scale": torch.tensor([scale], dtype=torch.float32, device=device),
        "center": torch.from_numpy(center).to(device),
        "item_idx": ["asset"],
    }
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        result = model.generate_sequence(
            batch, create_visual=False, save_skeleton=False, compute_loss=False
        )
    npz_dict = result["npz_dict"]
    joints = np.asarray(npz_dict["joints"], dtype=np.float32)
    parents = np.asarray(npz_dict["parents"], dtype=np.int32)
    skin_weights = postprocess_skinning(mesh, npz_dict["skinning_weights"], inv_perm)
    return joints, parents, skin_weights


def main() -> None:
    deadline = _job_deadline()
    args = _arguments()
    if not args.model.is_dir():
        raise SystemExit(f"the pinned Model is missing at {args.model}")
    mesh_path = load_input_path(INPUT_ROOT)
    mesh = load_mesh(mesh_path)
    _check_deadline(deadline)
    device = "cuda:0"
    torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    model = _load_model(args.model, device)
    _check_deadline(deadline)
    joints, parents, skin_weights = _run_rigging(model, mesh, args.seed, device)
    _check_deadline(deadline)
    scratch = args.output_dir / "tmp"
    scratch.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="vonk-riganything-", dir=scratch) as staging:
        staged = Path(staging) / OUTPUT_NAME
        export_rigged_glb(
            np.asarray(mesh.vertices, dtype=np.float32),
            np.asarray(mesh.faces, dtype=np.uint32),
            joints,
            parents,
            skin_weights,
            staged,
        )
        normalize_glb_json_padding(staged)
        try:
            validate_mesh_glb(staged, profile="skinned")
        except ValueError as error:
            raise SystemExit(f"RigAnything produced an invalid GLB artifact: {error}") from error
        _check_deadline(deadline)
        os.replace(staged, args.output_dir / OUTPUT_NAME)


if __name__ == "__main__":
    main()

"""Offline UniRig auto-rigging adapter: one unrigged GLB/OBJ mesh in, one rigged GLB out.

Runs VAST-AI-Research/UniRig's two-stage pipeline (autoregressive skeleton generation conditioned
on Michelangelo shape latents, then PTv3Object + Michelangelo bone-point cross-attention skinning)
as isolated subprocesses so Stage 1 VRAM is released before Stage 2 loads.

Replaces unavailable Linux aarch64 / CUDA 13 (sm_121) native dependencies with pure-PyTorch and
pure-NumPy shims that preserve exact checkpoint parameter names and mathematical semantics:
- ``spconv.pytorch`` (``SparseConvTensor`` and ``SubMConv3d`` in KRSC weight layout)
- ``torch_scatter`` (``segment_csr``)
- ``torch_cluster`` (``fps`` farthest point sampling)
- ``flash_attn`` (varlen SDPA and ``MHA`` module with ``Wq``/``Wkv``/``Wqkv``/``out_proj``)
- ``pyrender`` / ``open3d`` voxelization (surface triangle rasterization + 3-axis span fill)
- ``bpy`` I/O (``trimesh`` loading and ``pygltflib`` binary glTF 2.0 export)
"""

from __future__ import annotations

import argparse
import importlib.machinery
import math
import os
import random
import subprocess
import sys
import tempfile
import time
import types
from collections import OrderedDict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import trimesh
import yaml
from box import Box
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

SOURCE_ROOT = Path("/opt/unirig")
INPUT_ROOT = Path("/inputs")
OPT_CONFIG_DIR = SOURCE_ROOT / "models/opt-350m"
SKELETON_CKPT = Path("/models/target/skeleton/articulation-xl_quantization_256/model.ckpt")
SKIN_CKPT = Path("/models/target/skin/articulation-xl/model.ckpt")
OUTPUT_MIME = "model/gltf-binary"
OUTPUT_NAME = "output.glb"
MAX_MANIFEST_BYTES = 262_144
MAX_MESH_BYTES = 256 * 1024 * 1024
MAX_SEED = 2**31 - 1
MAX_VOXEL_GRID = 196
MIN_VOXEL_GRID = 32
MAX_VOXEL_SAMPLES_PER_TRI = 256
MAX_INFLUENCES = 4
MESH_TYPES = {
    ".glb": "model/gltf-binary",
    ".obj": "model/obj",
}


def _stub_module(name: str, is_package: bool = False) -> types.ModuleType:
    module = types.ModuleType(name)
    module.__spec__ = importlib.machinery.ModuleSpec(name, loader=None, is_package=is_package)
    if is_package:
        module.__path__ = []
    return module


def _ensure_package(name: str) -> types.ModuleType:
    existing = sys.modules.get(name)
    if existing is not None:
        return existing
    module = _stub_module(name, is_package=True)
    sys.modules[name] = module
    if "." in name:
        parent_name, attr = name.rsplit(".", 1)
        setattr(_ensure_package(parent_name), attr, module)
    return module


def _segment_csr(
    src: torch.Tensor,
    indptr: torch.Tensor,
    out: torch.Tensor | None = None,
    reduce: str = "sum",
) -> torch.Tensor:
    reduce_map = {"sum": "sum", "mean": "mean", "min": "amin", "max": "amax"}
    if reduce not in reduce_map:
        raise ValueError(f"unsupported segment_csr reduce: {reduce}")
    num_segments = int(indptr.shape[0]) - 1
    result_shape = (num_segments, *src.shape[1:])
    indptr_l = indptr.to(device=src.device, dtype=torch.long)
    include_self = out is not None
    result = src.new_zeros(result_shape) if out is None else out.clone()
    if num_segments <= 0 or src.shape[0] == 0:
        return result
    start = int(indptr_l[0].item())
    end = int(indptr_l[-1].item())
    if end <= start:
        return result
    seg_src = src[start:end]
    counts = (indptr_l[1:] - indptr_l[:-1]).clamp(min=0)
    seg_ids = torch.repeat_interleave(
        torch.arange(num_segments, device=src.device, dtype=torch.long),
        counts,
    )
    index = seg_ids.view(-1, *([1] * (seg_src.dim() - 1))).expand_as(seg_src)
    result.scatter_reduce_(0, index, seg_src, reduce=reduce_map[reduce], include_self=include_self)
    return result


def install_torch_scatter_shim() -> None:
    """Install a pure-PyTorch ``torch_scatter`` shim providing ``segment_csr``."""
    if "torch_scatter" in sys.modules:
        return
    module = _stub_module("torch_scatter")
    module.segment_csr = _segment_csr  # type: ignore[attr-defined]
    sys.modules["torch_scatter"] = module


def _farthest_point_sampling(
    src: torch.Tensor,
    batch: torch.Tensor | None = None,
    ratio: float = 0.5,
    random_start: bool = True,
) -> torch.Tensor:
    if src.numel() == 0:
        return src.new_empty(0, dtype=torch.long)
    if batch is None:
        batch = torch.zeros(src.shape[0], dtype=torch.long, device=src.device)
    unique_batches = torch.unique(batch, sorted=True)
    selected_all: list[torch.Tensor] = []
    for b in unique_batches.tolist():
        mask = batch == b
        pts_idx = torch.nonzero(mask, as_tuple=False).squeeze(-1)
        pts = src[pts_idx].float()
        n = int(pts.shape[0])
        m = max(1, min(n, int(math.ceil(n * ratio))))
        chosen = torch.empty(m, dtype=torch.long, device=src.device)
        if random_start:
            farthest = int(torch.randint(0, n, (1,), device=src.device).item())
        else:
            farthest = 0
        distances = torch.full((n,), float("inf"), dtype=torch.float32, device=src.device)
        for i in range(m):
            chosen[i] = pts_idx[farthest]
            centroid = pts[farthest]
            dist = ((pts - centroid) ** 2).sum(dim=-1)
            distances = torch.minimum(distances, dist)
            farthest = int(torch.argmax(distances).item())
        selected_all.append(chosen)
    return torch.cat(selected_all, dim=0)


def install_torch_cluster_shim() -> None:
    """Install a pure-PyTorch ``torch_cluster`` shim providing ``fps``."""
    if "torch_cluster" in sys.modules:
        return
    module = _stub_module("torch_cluster")
    module.fps = _farthest_point_sampling  # type: ignore[attr-defined]
    sys.modules["torch_cluster"] = module


def _flash_attn_varlen_qkvpacked_sdpa(
    qkv: torch.Tensor,
    cu_seqlens: torch.Tensor,
    max_seqlen: int,
    dropout_p: float = 0.0,
    softmax_scale: float | None = None,
    causal: bool = False,
    **_kwargs: Any,
) -> torch.Tensor:
    del max_seqlen
    if cu_seqlens.numel() < 2 or qkv.shape[0] == 0:
        return qkv[:, 2]
    lengths = (cu_seqlens[1:] - cu_seqlens[:-1]).detach().cpu().tolist()
    if lengths and len(set(lengths)) == 1 and lengths[0] > 0:
        seg_len = int(lengths[0])
        num_segs = len(lengths)
        _, _, heads, dim = qkv.shape
        qkv_b = qkv.reshape(num_segs, seg_len, 3, heads, dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv_b[0], qkv_b[1], qkv_b[2]
        out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            dropout_p=dropout_p,
            is_causal=causal,
            scale=softmax_scale,
        )
        return out.transpose(1, 2).reshape(num_segs * seg_len, heads, dim)
    chunks: list[torch.Tensor] = []
    seqlens = cu_seqlens.detach().cpu().tolist()
    for start, end in zip(seqlens[:-1], seqlens[1:], strict=True):
        if end <= start:
            continue
        seg = qkv[start:end].permute(1, 2, 0, 3)  # (3, H, L, D)
        out = F.scaled_dot_product_attention(
            seg[0].unsqueeze(0),
            seg[1].unsqueeze(0),
            seg[2].unsqueeze(0),
            dropout_p=dropout_p,
            is_causal=causal,
            scale=softmax_scale,
        )
        chunks.append(out.squeeze(0).transpose(0, 1))
    return torch.cat(chunks, dim=0) if chunks else qkv[:, 2]


class _SDPAMHA(nn.Module):
    """Pure-PyTorch SDPA replacement for ``flash_attn.modules.mha.MHA``.

    Matches the exact checkpoint parameter names (``Wq``, ``Wkv``, ``Wqkv``, ``out_proj``).
    """

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        num_heads_kv: int | None = None,
        cross_attn: bool = False,
        qkv_proj_bias: bool = True,
        out_proj_bias: bool = True,
        dropout: float = 0.0,
        softmax_scale: float | None = None,
        causal: bool = False,
        dwconv: bool = False,
        device: Any = None,
        dtype: Any = None,
        **_kwargs: Any,
    ) -> None:
        super().__init__()
        if dwconv:
            raise NotImplementedError("dwconv is not supported by the SDPA MHA shim")
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.num_heads_kv = num_heads_kv if num_heads_kv is not None else num_heads
        if self.num_heads_kv != self.num_heads:
            raise NotImplementedError("grouped-query attention is not used by UniRig")
        if embed_dim % num_heads != 0:
            raise ValueError(f"embed_dim {embed_dim} must be divisible by num_heads {num_heads}")
        self.head_dim = embed_dim // num_heads
        self.cross_attn = cross_attn
        self.dropout = dropout
        self.softmax_scale = softmax_scale
        self.causal = causal
        factory_kwargs = {"device": device, "dtype": dtype}
        if cross_attn:
            self.Wq = nn.Linear(embed_dim, embed_dim, bias=qkv_proj_bias, **factory_kwargs)
            self.Wkv = nn.Linear(embed_dim, 2 * embed_dim, bias=qkv_proj_bias, **factory_kwargs)
        else:
            self.Wqkv = nn.Linear(embed_dim, 3 * embed_dim, bias=qkv_proj_bias, **factory_kwargs)
        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=out_proj_bias, **factory_kwargs)

    def forward(
        self,
        x: torch.Tensor,
        x_kv: torch.Tensor | None = None,
        **_kwargs: Any,
    ) -> torch.Tensor:
        bs, seq_q, _ = x.shape
        if self.cross_attn:
            kv_in = x if x_kv is None else x_kv
            seq_kv = kv_in.shape[1]
            q = self.Wq(x).view(bs, seq_q, self.num_heads, self.head_dim).transpose(1, 2)
            kv = self.Wkv(kv_in).view(bs, seq_kv, 2, self.num_heads, self.head_dim)
            k = kv[:, :, 0].transpose(1, 2)
            v = kv[:, :, 1].transpose(1, 2)
        else:
            qkv = self.Wqkv(x).view(bs, seq_q, 3, self.num_heads, self.head_dim)
            q = qkv[:, :, 0].transpose(1, 2)
            k = qkv[:, :, 1].transpose(1, 2)
            v = qkv[:, :, 2].transpose(1, 2)
        out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=self.causal,
            scale=self.softmax_scale,
        )
        return self.out_proj(out.transpose(1, 2).reshape(bs, seq_q, self.embed_dim))


def install_flash_attn_shim() -> None:
    """Install a pure-PyTorch SDPA replacement for ``flash_attn`` and ``flash_attn.modules.mha``."""
    if "flash_attn" in sys.modules:
        return
    fa = _ensure_package("flash_attn")
    fa.flash_attn_varlen_qkvpacked_func = _flash_attn_varlen_qkvpacked_sdpa  # type: ignore[attr-defined]
    fa_modules = _ensure_package("flash_attn.modules")
    mha = _stub_module("flash_attn.modules.mha")
    mha.MHA = _SDPAMHA  # type: ignore[attr-defined]
    fa_modules.mha = mha  # type: ignore[attr-defined]
    sys.modules["flash_attn.modules.mha"] = mha


class _SparseConvTensor:
    """Minimal pure-PyTorch replacement for ``spconv.pytorch.SparseConvTensor``."""

    def __init__(
        self,
        features: torch.Tensor,
        indices: torch.Tensor,
        spatial_shape: list[int] | tuple[int, ...],
        batch_size: int,
        indice_dict: dict[str, Any] | None = None,
    ) -> None:
        self.features = features
        self.indices = indices
        self.spatial_shape = list(spatial_shape)
        self.batch_size = int(batch_size)
        self.indice_dict: dict[str, Any] = {} if indice_dict is None else indice_dict

    def replace_feature(self, feature: torch.Tensor) -> _SparseConvTensor:
        return _SparseConvTensor(
            features=feature,
            indices=self.indices,
            spatial_shape=self.spatial_shape,
            batch_size=self.batch_size,
            indice_dict=self.indice_dict,
        )


def _expand_kernel_3d(kernel_size: int | tuple[int, int, int] | list[int]) -> tuple[int, int, int]:
    if isinstance(kernel_size, int):
        return (kernel_size, kernel_size, kernel_size)
    if len(kernel_size) != 3:
        raise ValueError(f"expected 3D kernel_size, got {kernel_size}")
    return (int(kernel_size[0]), int(kernel_size[1]), int(kernel_size[2]))


class _PureSubMConv3d(nn.Module):
    """Exact pure-PyTorch submanifold 3D convolution matching ``spconv.pytorch.SubMConv3d``.

    Stores weights in ``spconv``'s ``KRSC`` layout ``(out_channels, kd, kh, kw, in_channels)`` and
    evaluates exact cross-correlation over active voxel sites using packed int64 coordinate
    lookup via ``torch.searchsorted``. Effective padding is always ``kernel_size // 2`` (matching
    ``spconv``'s submanifold behavior regardless of any ``padding`` argument passed by callers).
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int | tuple[int, int, int] | list[int] = 3,
        stride: int | tuple[int, int, int] | list[int] = 1,
        padding: int | tuple[int, int, int] | list[int] = 0,
        dilation: int | tuple[int, int, int] | list[int] = 1,
        groups: int = 1,
        bias: bool = True,
        indice_key: str | None = None,
        **_kwargs: Any,
    ) -> None:
        super().__init__()
        del padding
        if groups != 1:
            raise ValueError("SubMConv3d shim only supports groups=1")
        if _expand_kernel_3d(stride) != (1, 1, 1):
            raise ValueError("SubMConv3d shim only supports stride=1")
        kd, kh, kw = _expand_kernel_3d(kernel_size)
        if kd % 2 == 0 or kh % 2 == 0 or kw % 2 == 0:
            raise ValueError("SubMConv3d shim requires odd kernel dimensions")
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = (kd, kh, kw)
        self.dilation = _expand_kernel_3d(dilation)
        self.indice_key = indice_key
        self.weight = nn.Parameter(torch.empty(out_channels, kd, kh, kw, in_channels))
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_channels))
        else:
            self.register_parameter("bias", None)
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))

    def _neighbor_pairs(
        self,
        sparse_tensor: _SparseConvTensor,
    ) -> list[tuple[int, int, int, torch.Tensor, torch.Tensor]]:
        cache_key = (
            f"subm:{self.indice_key}:{self.kernel_size}:{self.dilation}"
            if self.indice_key is not None
            else None
        )
        if cache_key is not None and cache_key in sparse_tensor.indice_dict:
            return sparse_tensor.indice_dict[cache_key]

        indices = sparse_tensor.indices.to(torch.int64)
        n = int(indices.shape[0])
        if n == 0:
            return []
        coords_min = indices[:, 1:].min(dim=0).values
        shifted = indices[:, 1:] - coords_min
        max_dims = shifted.max(dim=0).values + 1
        sx = int(max_dims[0].item())
        sy = int(max_dims[1].item())
        sz = int(max_dims[2].item())
        stride_z = 1
        stride_y = sz
        stride_x = sy * sz
        stride_b = sx * sy * sz

        keys = (
            indices[:, 0] * stride_b
            + shifted[:, 0] * stride_x
            + shifted[:, 1] * stride_y
            + shifted[:, 2] * stride_z
        )
        sorted_keys, order = torch.sort(keys)
        all_idx = torch.arange(n, device=indices.device, dtype=torch.long)

        kd, kh, kw = self.kernel_size
        rd, rh, rw = kd // 2, kh // 2, kw // 2
        dd, dh, dw = self.dilation
        pairs: list[tuple[int, int, int, torch.Tensor, torch.Tensor]] = []
        for kz in range(kd):
            ox = (kz - rd) * dd
            nx = shifted[:, 0] + ox
            valid_x = (nx >= 0) & (nx < sx)
            for ky in range(kh):
                oy = (ky - rh) * dh
                ny = shifted[:, 1] + oy
                valid_xy = valid_x & (ny >= 0) & (ny < sy)
                for kx in range(kw):
                    if kz == rd and ky == rh and kx == rw:
                        continue
                    oz = (kx - rw) * dw
                    nz = shifted[:, 2] + oz
                    valid = valid_xy & (nz >= 0) & (nz < sz)
                    if not bool(valid.any()):
                        continue
                    q_idx = all_idx[valid]
                    q_keys = (
                        indices[q_idx, 0] * stride_b
                        + nx[q_idx] * stride_x
                        + ny[q_idx] * stride_y
                        + nz[q_idx] * stride_z
                    )
                    pos = torch.searchsorted(sorted_keys, q_keys)
                    clamped = pos.clamp(max=n - 1)
                    matched = (pos < n) & (sorted_keys[clamped] == q_keys)
                    if bool(matched.any()):
                        dst = q_idx[matched]
                        src = order[clamped[matched]]
                        pairs.append((kz, ky, kx, dst, src))

        if cache_key is not None:
            sparse_tensor.indice_dict[cache_key] = pairs
        return pairs

    def forward(self, input_tensor: _SparseConvTensor) -> _SparseConvTensor:
        features = input_tensor.features
        if features.shape[0] == 0:
            out = features.new_zeros((0, self.out_channels))
            return input_tensor.replace_feature(out)

        compute_dtype = torch.float32 if features.dtype in (torch.float16, torch.bfloat16) else features.dtype
        feat = features.to(compute_dtype)
        weight = self.weight.to(compute_dtype)
        kd, kh, kw = self.kernel_size
        rd, rh, rw = kd // 2, kh // 2, kw // 2

        out = F.linear(feat, weight[:, rd, rh, rw, :])
        for kz, ky, kx, dst, src in self._neighbor_pairs(input_tensor):
            contrib = F.linear(feat[src], weight[:, kz, ky, kx, :])
            out.index_add_(0, dst, contrib)
        if self.bias is not None:
            out = out + self.bias.to(compute_dtype)
        return input_tensor.replace_feature(out.to(features.dtype))


def install_spconv_shim() -> None:
    """Install a pure-PyTorch ``spconv.pytorch`` shim for ``PTv3Object``."""
    if "spconv" in sys.modules:
        return
    _ensure_package("spconv")
    sp_pytorch = _ensure_package("spconv.pytorch")
    sp_pytorch.SparseConvTensor = _SparseConvTensor  # type: ignore[attr-defined]
    sp_pytorch.SubMConv3d = _PureSubMConv3d  # type: ignore[attr-defined]
    sp_modules = _ensure_package("spconv.pytorch.modules")
    sp_modules.is_spconv_module = lambda module: isinstance(module, _PureSubMConv3d)  # type: ignore[attr-defined]
    sp_pytorch.modules = sp_modules  # type: ignore[attr-defined]


def voxelize_mesh_numpy(
    vertices: np.ndarray,
    faces: np.ndarray,
    grid: int = 96,
    scale: float = 1.0,
    backend: str = "numpy",
) -> np.ndarray:
    """Pure-NumPy surface voxelization plus 3-axis span interior fill.

    Matches the output convention of UniRig's ``open3d`` voxelization branch in
    ``src/data/vertex_group.py`` without requiring ``pyrender``, EGL, or ``open3d``.
    """
    del backend
    if grid < 4:
        raise ValueError(f"voxel grid must be >= 4, got {grid}")
    verts = np.asarray(vertices, dtype=np.float32)
    tris = np.asarray(faces, dtype=np.int64)
    voxel_size = (2.0 * scale) / float(grid)
    origin = np.full(3, -scale, dtype=np.float32)

    voxel = np.zeros((grid, grid, grid), dtype=bool)
    # Mark all mesh vertices directly.
    v_idx = np.clip(
        np.floor((verts - origin) / voxel_size).astype(np.int64),
        0,
        grid - 1,
    )
    voxel[v_idx[:, 0], v_idx[:, 1], v_idx[:, 2]] = True

    # Rasterize triangle surfaces via bounded per-triangle barycentric subdivision.
    v0 = verts[tris[:, 0]]
    v1 = verts[tris[:, 1]]
    v2 = verts[tris[:, 2]]
    e01 = np.linalg.norm(v1 - v0, axis=-1)
    e02 = np.linalg.norm(v2 - v0, axis=-1)
    e12 = np.linalg.norm(v2 - v1, axis=-1)
    max_edge = np.maximum(np.maximum(e01, e02), e12)
    steps_per_tri = np.clip(
        np.ceil(max_edge / max(voxel_size * 0.75, 1e-6)).astype(np.int64),
        1,
        MAX_VOXEL_SAMPLES_PER_TRI,
    )

    unique_steps = np.unique(steps_per_tri)
    for steps in unique_steps.tolist():
        sel = np.nonzero(steps_per_tri == steps)[0]
        if steps == 1:
            pts = (v0[sel] + v1[sel] + v2[sel]) / 3.0
            idx = np.clip(np.floor((pts - origin) / voxel_size).astype(np.int64), 0, grid - 1)
            voxel[idx[:, 0], idx[:, 1], idx[:, 2]] = True
            continue
        iu, iv = np.triu_indices(steps + 1)
        # Barycentric weights on the (steps+1) triangular lattice.
        u = (iv - iu).astype(np.float32) / float(steps)
        v = iu.astype(np.float32) / float(steps)
        w = 1.0 - u - v
        chunk_size = max(1, 200_000 // max(1, len(u)))
        for start in range(0, len(sel), chunk_size):
            batch = sel[start : start + chunk_size]
            pts = (
                w[None, :, None] * v0[batch, None, :]
                + u[None, :, None] * v1[batch, None, :]
                + v[None, :, None] * v2[batch, None, :]
            ).reshape(-1, 3)
            idx = np.clip(np.floor((pts - origin) / voxel_size).astype(np.int64), 0, grid - 1)
            voxel[idx[:, 0], idx[:, 1], idx[:, 2]] = True

    # 3-axis min/max span interior fill (matching upstream open3d branch).
    active_x, active_y, active_z = np.where(voxel)
    if active_x.size == 0:
        return np.zeros((1, 3), dtype=np.float32)
    min_b = np.array([active_x.min(), active_y.min(), active_z.min()], dtype=np.int64)
    max_b = np.array([active_x.max(), active_y.max(), active_z.max()], dtype=np.int64)
    sub = voxel[min_b[0] : max_b[0] + 1, min_b[1] : max_b[1] + 1, min_b[2] : max_b[2] + 1]
    sx, sy, sz = sub.shape
    xs = np.arange(sx, dtype=np.int32)[:, None, None]
    ys = np.arange(sy, dtype=np.int32)[None, :, None]
    zs = np.arange(sz, dtype=np.int32)[None, None, :]
    inf = max(sx, sy, sz) + 1

    tmp_x = np.where(sub, xs, inf)
    x_min = tmp_x.min(axis=0)
    tmp_x = np.where(sub, xs, -1)
    x_max = tmp_x.max(axis=0)
    in_x = (xs >= x_min[None, :, :]) & (xs <= x_max[None, :, :])

    tmp_y = np.where(sub, ys, inf)
    y_min = tmp_y.min(axis=1)
    tmp_y = np.where(sub, ys, -1)
    y_max = tmp_y.max(axis=1)
    in_y = (ys >= y_min[:, None, :]) & (ys <= y_max[:, None, :])

    tmp_z = np.where(sub, zs, inf)
    z_min = tmp_z.min(axis=2)
    tmp_z = np.where(sub, zs, -1)
    z_max = tmp_z.max(axis=2)
    in_z = (zs >= z_min[:, :, None]) & (zs <= z_max[:, :, None])

    filled = sub | ((in_x.astype(np.uint8) + in_y.astype(np.uint8) + in_z.astype(np.uint8)) >= 2)
    fx, fy, fz = np.where(filled)
    grid_indices = np.stack([fx + min_b[0], fy + min_b[1], fz + min_b[2]], axis=1).astype(
        np.float32
    )
    return origin + (grid_indices + 0.5) * voxel_size


def install_lightning_shim() -> None:
    """Install a minimal ``lightning.pytorch`` shim providing ``LightningModule = nn.Module``."""
    if "lightning.pytorch" in sys.modules:
        return
    _ensure_package("lightning")
    pl_mod = _ensure_package("lightning.pytorch")
    pl_mod.LightningModule = nn.Module  # type: ignore[attr-defined]


def install_all_shims() -> None:
    """Install all pure-PyTorch shims required before importing UniRig modules."""
    install_lightning_shim()
    install_torch_scatter_shim()
    install_torch_cluster_shim()
    install_flash_attn_shim()
    install_spconv_shim()


def _skeleton_checkpoint_globals() -> list[Any]:
    """Minimal safe globals observed in ``skeleton/articulation-xl_quantization_256/model.ckpt``."""
    return [OrderedDict]


def _skin_checkpoint_globals() -> list[Any]:
    """Minimal safe globals observed in ``skin/articulation-xl/model.ckpt``.

    Maps ``box.box.Box`` (a ``dict`` subclass rejected by ``WeightsUnpickler`` on ``SETITEM``)
    to ``collections.OrderedDict``; inference reads only ``checkpoint["state_dict"]``.
    """
    return [OrderedDict, (OrderedDict, "box.box.Box")]


def _load_state_dict(ckpt_path: Path, safe_globs: list[Any]) -> dict[str, torch.Tensor]:
    with torch.serialization.safe_globals(safe_globs):
        checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    raw = checkpoint["state_dict"] if isinstance(checkpoint, dict) and "state_dict" in checkpoint else checkpoint
    cleaned: dict[str, torch.Tensor] = {}
    for key, value in raw.items():
        if key.startswith("model."):
            cleaned[key[len("model.") :]] = value
        else:
            cleaned[key] = value
    return cleaned


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _arguments(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--stage",
        choices=("orchestrate", "skeleton", "skinning"),
        default="orchestrate",
    )
    parser.add_argument("--output-mime", default=OUTPUT_MIME)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--voxel-grid", type=int, default=96)
    parser.add_argument("--num-beams", type=int, default=15)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--mesh-npz", type=Path, default=None)
    parser.add_argument("--skeleton-npz", type=Path, default=None)
    parser.add_argument("--skin-npy", type=Path, default=None)
    args = parser.parse_args(argv)
    if args.output_mime != OUTPUT_MIME:
        raise SystemExit(f"UniRig emits {OUTPUT_MIME} only")
    if not 0 <= args.seed <= MAX_SEED:
        raise SystemExit(f"seed must be 0..{MAX_SEED}")
    if not MIN_VOXEL_GRID <= args.voxel_grid <= MAX_VOXEL_GRID:
        raise SystemExit(f"voxel-grid must be {MIN_VOXEL_GRID}..{MAX_VOXEL_GRID}")
    if not 1 <= args.num_beams <= 15:
        raise SystemExit("num-beams must be 1..15")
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
        raise SystemExit("UniRig requires exactly one file in the mesh slot")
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
            raise SystemExit(f"UniRig input is not a valid GLB mesh: {error}") from error
    return path


def load_mesh(path: Path) -> trimesh.Trimesh:
    loaded = trimesh.load(str(path), force="mesh", process=False)
    if isinstance(loaded, trimesh.Scene):
        geoms = [g for g in loaded.geometry.values() if isinstance(g, trimesh.Trimesh)]
        if not geoms:
            raise SystemExit("input scene contains no triangle meshes")
        mesh = trimesh.util.concatenate(geoms)
    elif isinstance(loaded, trimesh.Trimesh):
        mesh = loaded
    else:
        raise SystemExit(f"unsupported mesh payload: {type(loaded).__name__}")
    verts = np.asarray(mesh.vertices, dtype=np.float32)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    if verts.ndim != 2 or verts.shape[1] != 3 or verts.shape[0] < 3:
        raise SystemExit("input mesh must have at least 3 vertices")
    if faces.ndim != 2 or faces.shape[1] != 3 or faces.shape[0] < 1:
        raise SystemExit("input mesh must have at least 1 triangle face")
    if not np.isfinite(verts).all():
        raise SystemExit("input mesh contains non-finite vertices")
    return mesh


def _normalize_coords(vertices: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    min_vals = vertices.min(axis=0)
    max_vals = vertices.max(axis=0)
    center = (min_vals + max_vals) * 0.5
    scale = float(np.max(max_vals - min_vals) * 0.5)
    if scale < 1e-6:
        raise SystemExit("input mesh has degenerate zero extent")
    return ((vertices - center) / scale).astype(np.float32), center.astype(np.float32), scale


def _load_yaml_box(path: Path) -> Box:
    with path.open("r", encoding="utf-8") as handle:
        return Box(yaml.safe_load(handle))


def _sanitize_skeleton(
    joints: np.ndarray,
    tails: np.ndarray,
    parents: list[int | None],
    names: list[str],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    j = np.asarray(joints, dtype=np.float32)
    t = np.asarray(tails, dtype=np.float32)
    if j.ndim != 2 or j.shape[1] != 3 or j.shape[0] < 1:
        raise SystemExit("UniRig skeleton stage produced no joints")
    num_joints = j.shape[0]
    if t.shape != j.shape:
        t = j.copy()
    p_arr = np.full(num_joints, -1, dtype=np.int64)
    for idx in range(num_joints):
        if idx == 0:
            p_arr[idx] = -1
            continue
        pid = parents[idx] if idx < len(parents) else None
        if pid is None or not (0 <= int(pid) < idx):
            p_arr[idx] = 0
        else:
            p_arr[idx] = int(pid)
    clean_names = [str(names[i]) if i < len(names) else f"bone_{i}" for i in range(num_joints)]
    return j, t, p_arr, clean_names


def _run_skeleton_stage(
    mesh_npz: Path,
    skeleton_out: Path,
    seed: int,
    num_beams: int,
) -> None:
    _seed_everything(seed)
    install_all_shims()
    os.chdir(SOURCE_ROOT)
    if str(SOURCE_ROOT) not in sys.path:
        sys.path.insert(0, str(SOURCE_ROOT))

    from src.data.order import OrderConfig, get_order
    from src.data.raw_data import RawSkeleton
    from src.data.sampler import sample_surface
    from src.model.unirig_ar import UniRigAR
    from src.tokenizer.parse import get_tokenizer
    from src.tokenizer.spec import TokenizerConfig

    data = np.load(mesh_npz)
    verts = np.asarray(data["vertices"], dtype=np.float32)
    v_normals = np.asarray(data["vertex_normals"], dtype=np.float32)
    faces = np.asarray(data["faces"], dtype=np.int64)
    f_normals = np.asarray(data["face_normals"], dtype=np.float32)

    norm_verts, center, scale = _normalize_coords(verts)
    num_samples = 65536
    vertex_samples = min(8192, norm_verts.shape[0])
    perm = np.random.permutation(norm_verts.shape[0])[:vertex_samples]
    sampled_surf, face_idx, _ = sample_surface(
        num_samples=num_samples - vertex_samples,
        vertices=norm_verts,
        faces=faces,
        return_weight=True,
    )
    pc_verts = np.concatenate([norm_verts[perm], sampled_surf], axis=0).astype(np.float32)
    pc_normals = np.concatenate([v_normals[perm], f_normals[face_idx]], axis=0).astype(np.float32)

    tok_cfg = _load_yaml_box(SOURCE_ROOT / "configs/tokenizer/tokenizer_parts_articulationxl_256.yaml")
    tokenizer = get_tokenizer(TokenizerConfig.parse(tok_cfg))
    order = get_order(OrderConfig.parse(tok_cfg.order_config))

    model_cfg = _load_yaml_box(SOURCE_ROOT / "configs/model/unirig_ar_350m_1024_81920_float32.yaml")
    llm_cfg = dict(model_cfg.llm)
    llm_cfg["pretrained_model_name_or_path"] = str(OPT_CONFIG_DIR)
    llm_cfg["_attn_implementation"] = "sdpa"
    model = UniRigAR(
        llm=Box(llm_cfg),
        mesh_encoder=model_cfg.mesh_encoder,
        tokenizer=tokenizer,
    )
    state_dict = _load_state_dict(SKELETON_CKPT, _skeleton_checkpoint_globals())
    model.load_state_dict(state_dict, strict=True)
    device = torch.device("cuda")
    model = model.to(device).eval()

    sys_cfg = _load_yaml_box(SOURCE_ROOT / "configs/system/ar_inference_articulationxl.yaml")
    gen_kwargs = dict(sys_cfg.generate_kwargs)
    assign_cls = gen_kwargs.pop("assign_cls", "articulationxl")
    gen_kwargs.pop("no_cls", None)
    gen_kwargs.pop("use_dir_cls", None)
    gen_kwargs["num_beams"] = num_beams

    verts_t = torch.from_numpy(pc_verts).to(device)
    norms_t = torch.from_numpy(pc_normals).to(device)
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        detok = model.generate(
            vertices=verts_t,
            normals=norms_t,
            cls=assign_cls,
            **gen_kwargs,
        )

    raw_skel = RawSkeleton.from_detokenize_output(detok, order=order)
    joints_norm, tails_norm, parents, names = _sanitize_skeleton(
        raw_skel.joints,
        raw_skel.tails,
        raw_skel.parents,
        raw_skel.names,
    )
    joints_world = joints_norm * scale + center
    tails_world = tails_norm * scale + center
    skeleton_out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        skeleton_out,
        joints=joints_world.astype(np.float32),
        tails=tails_world.astype(np.float32),
        parents=parents.astype(np.int64),
        names=np.array(names, dtype=str),
    )


def _reskin_and_transfer(
    sampled_vertices: np.ndarray,
    vertices: np.ndarray,
    parents: np.ndarray,
    faces: np.ndarray,
    sampled_skin: np.ndarray,
    nearest_samples: int = 7,
    alpha: float = 2.0,
    threshold: float = 0.03,
) -> np.ndarray:
    """Transfer predicted point-cloud skin weights back to mesh vertices (matching ``SkinWriter``)."""
    j = int(sampled_skin.shape[1])
    k = min(nearest_samples, int(sampled_vertices.shape[0]))
    tree = cKDTree(sampled_vertices)
    _, nearest = tree.query(vertices, k=k, p=2)
    if nearest.ndim == 1:
        nearest = nearest[:, None]
    skin = np.median(sampled_skin[nearest], axis=1).astype(np.float32)

    if faces.shape[0] > 0:
        edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]], axis=0)
        edges = np.concatenate([edges, edges[:, [1, 0]]], axis=0)
        sum_skin = skin.copy()
        for i in reversed(range(j)):
            p = int(parents[i])
            if p >= 0:
                sum_skin[:, p] += sum_skin[:, i]
        mask = sum_skin[edges[:, 1]] < sum_skin[edges[:, 0]]
        neighbor_skin = np.zeros_like(sum_skin)
        neighbor_co = np.zeros((vertices.shape[0], j), dtype=np.float32)
        dis = np.linalg.norm(vertices[edges[:, 1]] - vertices[edges[:, 0]], axis=1, keepdims=True)
        co = np.exp(-dis * alpha)
        np.add.at(neighbor_skin, edges[:, 1], sum_skin[edges[:, 0]] * co * mask)
        np.add.at(neighbor_co, edges[:, 1], co * mask)
        sum_skin = (sum_skin + neighbor_skin) / (1.0 + neighbor_co)
        for i in range(j):
            p = int(parents[i])
            if p >= 0:
                sum_skin[:, p] -= sum_skin[:, i]
        skin = np.clip(sum_skin, 0.0, None)

    skin = np.nan_to_num(skin, nan=0.0, posinf=0.0, neginf=0.0)
    above = (skin >= threshold).any(axis=-1, keepdims=True)
    skin[(skin < threshold) & above] = 0.0
    row_sum = skin.sum(axis=-1, keepdims=True)
    zero_rows = row_sum[:, 0] <= 1e-8
    if zero_rows.any():
        skin[zero_rows, 0] = 1.0
        row_sum = skin.sum(axis=-1, keepdims=True)
    return (skin / row_sum).astype(np.float32)


def _run_skinning_stage(
    mesh_npz: Path,
    skeleton_npz: Path,
    skin_out: Path,
    seed: int,
    voxel_grid: int,
) -> None:
    _seed_everything(seed)
    install_all_shims()
    os.chdir(SOURCE_ROOT)
    if str(SOURCE_ROOT) not in sys.path:
        sys.path.insert(0, str(SOURCE_ROOT))

    import src.data.vertex_group as vg
    from src.data.sampler import sample_surface
    from src.model.unirig_skin import UniRigSkin

    # Replace pyrender/open3d voxelization with pure-NumPy implementation.
    vg.voxelization = voxelize_mesh_numpy

    data = np.load(mesh_npz)
    verts = np.asarray(data["vertices"], dtype=np.float32)
    v_normals = np.asarray(data["vertex_normals"], dtype=np.float32)
    faces = np.asarray(data["faces"], dtype=np.int64)
    f_normals = np.asarray(data["face_normals"], dtype=np.float32)

    skel = np.load(skeleton_npz)
    joints = np.asarray(skel["joints"], dtype=np.float32)
    tails = np.asarray(skel["tails"], dtype=np.float32)
    parents = np.asarray(skel["parents"], dtype=np.int64)
    num_bones = int(joints.shape[0])

    norm_verts, center, scale = _normalize_coords(verts)
    norm_joints = ((joints - center) / scale).astype(np.float32)
    norm_tails = ((tails - center) / scale).astype(np.float32)

    grid_coords = voxelize_mesh_numpy(norm_verts, faces, grid=voxel_grid)
    vert_voxel_skin = vg.voxel_skin(
        grid=voxel_grid,
        grid_coords=grid_coords,
        joints=norm_joints,
        vertices=norm_verts,
        faces=faces,
        alpha=0.5,
        link_dis=0.00001,
        grid_query=7,
        vertex_query=1,
        grid_weight=3.0,
        mode="square",
    )
    vert_voxel_skin = np.nan_to_num(vert_voxel_skin, nan=0.0, posinf=0.0, neginf=0.0).astype(
        np.float32
    )

    num_samples = 32768
    vertex_samples = min(8192, norm_verts.shape[0])
    perm = np.random.permutation(norm_verts.shape[0])[:vertex_samples]
    surf_verts, face_idx, rand_len = sample_surface(
        num_samples=num_samples - vertex_samples,
        vertices=norm_verts,
        faces=faces,
        return_weight=True,
    )
    v_orig = vert_voxel_skin[faces[face_idx, 0]]
    v_vecs = vert_voxel_skin[faces[face_idx, 1:]] - v_orig[:, None, :]
    surf_voxel_skin = (v_vecs * rand_len).sum(axis=1) + v_orig

    sampled_verts = np.concatenate([norm_verts[perm], surf_verts], axis=0).astype(np.float32)
    sampled_norms = np.concatenate([v_normals[perm], f_normals[face_idx]], axis=0).astype(
        np.float32
    )
    sampled_voxel_skin = np.concatenate([vert_voxel_skin[perm], surf_voxel_skin], axis=0).astype(
        np.float32
    )

    model_cfg = _load_yaml_box(SOURCE_ROOT / "configs/model/unirig_skin.yaml")
    model = UniRigSkin(**model_cfg)
    state_dict = _load_state_dict(SKIN_CKPT, _skin_checkpoint_globals())
    model.load_state_dict(state_dict, strict=True)
    device = torch.device("cuda")
    model = model.to(device).eval()

    batch = {
        "num_bones": torch.tensor([num_bones], dtype=torch.long, device=device),
        "vertices": torch.from_numpy(sampled_verts).unsqueeze(0).to(device),
        "normals": torch.from_numpy(sampled_norms).unsqueeze(0).to(device),
        "joints": torch.from_numpy(norm_joints).unsqueeze(0).to(device),
        "tails": torch.from_numpy(norm_tails).unsqueeze(0).to(device),
        "voxel_skin": torch.from_numpy(sampled_voxel_skin).unsqueeze(0).to(device),
        "parents": torch.from_numpy(parents).unsqueeze(0).to(device),
        "offset": torch.tensor([sampled_verts.shape[0]], dtype=torch.long, device=device),
    }

    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        preds = model.predict_step(batch)

    sampled_skin = preds[0].float().cpu().numpy()
    sampled_skin = np.nan_to_num(sampled_skin, nan=0.0, posinf=0.0, neginf=0.0)
    full_skin = _reskin_and_transfer(
        sampled_vertices=sampled_verts,
        vertices=norm_verts,
        parents=parents,
        faces=faces,
        sampled_skin=sampled_skin,
    )
    skin_out.parent.mkdir(parents=True, exist_ok=True)
    np.save(skin_out, full_skin)


def _top_k_skin_influences(
    weights: np.ndarray,
    num_joints: int,
    joints: np.ndarray,
    vertices: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Keep up to 4 normalized bone influences per vertex for glTF ``JOINTS_0``/``WEIGHTS_0``."""
    w = np.nan_to_num(np.asarray(weights, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    w = np.clip(w, 0.0, None)
    num_verts = w.shape[0]
    k = min(MAX_INFLUENCES, num_joints)
    top_idx = np.argsort(-w, axis=1)[:, :k]
    top_w = np.take_along_axis(w, top_idx, axis=1)
    row_sum = top_w.sum(axis=1, keepdims=True)
    zero_rows = row_sum[:, 0] <= 1e-8
    if zero_rows.any():
        tree = cKDTree(joints)
        _, nearest = tree.query(vertices[zero_rows])
        top_idx[zero_rows, :] = 0
        top_idx[zero_rows, 0] = nearest
        top_w[zero_rows, :] = 0.0
        top_w[zero_rows, 0] = 1.0
        row_sum = top_w.sum(axis=1, keepdims=True)
    top_w = top_w / row_sum
    joints_out = np.zeros((num_verts, MAX_INFLUENCES), dtype=np.uint16)
    weights_out = np.zeros((num_verts, MAX_INFLUENCES), dtype=np.float32)
    joints_out[:, :k] = top_idx.astype(np.uint16)
    weights_out[:, :k] = top_w.astype(np.float32)
    return joints_out, weights_out


def export_rigged_glb(
    vertices: np.ndarray,
    vertex_normals: np.ndarray,
    faces: np.ndarray,
    names: list[str],
    joints: np.ndarray,
    parents: np.ndarray,
    weights: np.ndarray,
    output_path: Path,
) -> None:
    """Write a rigged and skinned binary glTF 2.0 file via ``pygltflib``."""
    verts = np.ascontiguousarray(vertices, dtype=np.float32)
    norms = np.ascontiguousarray(
        np.nan_to_num(vertex_normals, nan=0.0, posinf=0.0, neginf=0.0),
        dtype=np.float32,
    )
    if norms.shape != verts.shape:
        raise ValueError(f"vertex_normals shape {norms.shape} does not match vertices {verts.shape}")
    norm_lens = np.linalg.norm(norms, axis=1, keepdims=True)
    zero_norms = norm_lens[:, 0] <= 1e-8
    norms[zero_norms] = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    norm_lens[zero_norms] = 1.0
    norms = norms / norm_lens
    tris = np.ascontiguousarray(faces, dtype=np.uint32).reshape(-1)
    j_pos = np.asarray(joints, dtype=np.float32)
    num_joints = int(j_pos.shape[0])
    joints_u16, weights_f32 = _top_k_skin_influences(weights, num_joints, j_pos, verts)

    blob = bytearray()
    buffer_views: list[BufferView] = []
    accessors: list[Accessor] = []

    def _append_buffer(array: np.ndarray, target: int | None) -> int:
        while len(blob) % 4 != 0:
            blob.append(0)
        raw = array.tobytes()
        offset = len(blob)
        blob.extend(raw)
        bv_idx = len(buffer_views)
        buffer_views.append(BufferView(buffer=0, byteOffset=offset, byteLength=len(raw), target=target))
        return bv_idx

    def _add_accessor(
        array: np.ndarray,
        component_type: int,
        acc_type: str,
        target: int | None,
        with_bounds: bool = False,
    ) -> int:
        bv_idx = _append_buffer(array, target)
        kwargs: dict[str, Any] = {
            "bufferView": bv_idx,
            "byteOffset": 0,
            "componentType": component_type,
            "count": int(array.shape[0]),
            "type": acc_type,
        }
        if with_bounds:
            kwargs["min"] = [float(x) for x in array.min(axis=0)]
            kwargs["max"] = [float(x) for x in array.max(axis=0)]
        acc_idx = len(accessors)
        accessors.append(Accessor(**kwargs))
        return acc_idx

    pos_acc = _add_accessor(verts, FLOAT, VEC3, ARRAY_BUFFER, with_bounds=True)
    norm_acc = _add_accessor(norms, FLOAT, VEC3, ARRAY_BUFFER, with_bounds=True)
    idx_acc = _add_accessor(tris, UNSIGNED_INT, SCALAR, ELEMENT_ARRAY_BUFFER)
    jnt_acc = _add_accessor(joints_u16, UNSIGNED_SHORT, VEC4, ARRAY_BUFFER)
    wgt_acc = _add_accessor(weights_f32, FLOAT, VEC4, ARRAY_BUFFER)

    # Inverse bind matrices: column-major 4x4 translating world vertex to joint-local origin.
    ibm = np.zeros((num_joints, 16), dtype=np.float32)
    ibm[:, 0] = 1.0
    ibm[:, 5] = 1.0
    ibm[:, 10] = 1.0
    ibm[:, 15] = 1.0
    ibm[:, 12] = -j_pos[:, 0]
    ibm[:, 13] = -j_pos[:, 1]
    ibm[:, 14] = -j_pos[:, 2]
    ibm_acc = _add_accessor(ibm, FLOAT, MAT4, None)

    nodes: list[Node] = [Node(name="Mesh", mesh=0, skin=0)]
    children_by_parent: dict[int, list[int]] = {}
    roots: list[int] = []
    for j in range(num_joints):
        p = int(parents[j])
        node_idx = j + 1
        if 0 <= p < num_joints and p != j:
            local = (j_pos[j] - j_pos[p]).tolist()
            children_by_parent.setdefault(p, []).append(node_idx)
        else:
            local = j_pos[j].tolist()
            roots.append(node_idx)
        nodes.append(Node(name=names[j], translation=[float(v) for v in local]))
    for parent_j, child_nodes in children_by_parent.items():
        nodes[parent_j + 1].children = child_nodes

    joint_node_indices = [j + 1 for j in range(num_joints)]
    skeleton_root = roots[0] if len(roots) == 1 else None
    skin = Skin(
        joints=joint_node_indices,
        inverseBindMatrices=ibm_acc,
        skeleton=skeleton_root,
    )
    mesh = Mesh(
        primitives=[
            Primitive(
                attributes=Attributes(
                    POSITION=pos_acc,
                    NORMAL=norm_acc,
                    JOINTS_0=jnt_acc,
                    WEIGHTS_0=wgt_acc,
                ),
                indices=idx_acc,
            )
        ]
    )
    gltf = GLTF2(
        asset=GltfAsset(version="2.0", generator="vonk-forge/unirig-pytorch-single"),
        scene=0,
        scenes=[Scene(nodes=[0, *roots])],
        nodes=nodes,
        meshes=[mesh],
        skins=[skin],
        buffers=[Buffer(byteLength=len(blob))],
        bufferViews=buffer_views,
        accessors=accessors,
    )
    gltf.set_binary_blob(bytes(blob))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    gltf.save_binary(str(output_path))


def _run_subprocess(stage: str, extra: list[str], deadline: float) -> None:
    remaining = max(1.0, deadline - time.monotonic())
    cmd = [sys.executable, str(Path(__file__).resolve()), "--stage", stage, *extra]
    result = subprocess.run(cmd, timeout=remaining, check=False)
    if result.returncode != 0:
        raise SystemExit(f"UniRig {stage} stage failed with exit code {result.returncode}")


def _orchestrate(args: argparse.Namespace) -> None:
    deadline = _job_deadline()
    input_path = load_input_path(INPUT_ROOT)
    mesh = load_mesh(input_path)
    verts = np.asarray(mesh.vertices, dtype=np.float32)
    v_normals = np.asarray(mesh.vertex_normals, dtype=np.float32)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    f_normals = np.asarray(mesh.face_normals, dtype=np.float32)
    v_normals = np.nan_to_num(v_normals, nan=0.0, posinf=0.0, neginf=0.0)
    f_normals = np.nan_to_num(f_normals, nan=0.0, posinf=0.0, neginf=0.0)

    with tempfile.TemporaryDirectory(prefix="unirig-") as tmp:
        work = Path(tmp)
        mesh_npz = work / "mesh.npz"
        skeleton_npz = work / "skeleton.npz"
        skin_npy = work / "skin.npy"
        np.savez(
            mesh_npz,
            vertices=verts,
            vertex_normals=v_normals,
            faces=faces,
            face_normals=f_normals,
        )

        _check_deadline(deadline)
        _run_subprocess(
            "skeleton",
            [
                "--mesh-npz",
                str(mesh_npz),
                "--skeleton-npz",
                str(skeleton_npz),
                "--seed",
                str(args.seed),
                "--num-beams",
                str(args.num_beams),
            ],
            deadline,
        )

        _check_deadline(deadline)
        _run_subprocess(
            "skinning",
            [
                "--mesh-npz",
                str(mesh_npz),
                "--skeleton-npz",
                str(skeleton_npz),
                "--skin-npy",
                str(skin_npy),
                "--seed",
                str(args.seed),
                "--voxel-grid",
                str(args.voxel_grid),
            ],
            deadline,
        )

        skel = np.load(skeleton_npz)
        joints = np.asarray(skel["joints"], dtype=np.float32)
        parents = np.asarray(skel["parents"], dtype=np.int64)
        names = [str(n) for n in skel["names"].tolist()]
        weights = np.load(skin_npy)

        output_path = args.output_dir / OUTPUT_NAME
        export_rigged_glb(verts, v_normals, faces, names, joints, parents, weights, output_path)
        normalize_glb_json_padding(output_path)
        validate_mesh_glb(output_path, profile="skinned")


def main(argv: list[str] | None = None) -> None:
    args = _arguments(argv)
    if args.stage == "skeleton":
        if args.mesh_npz is None or args.skeleton_npz is None:
            raise SystemExit("--mesh-npz and --skeleton-npz are required for skeleton stage")
        _run_skeleton_stage(args.mesh_npz, args.skeleton_npz, args.seed, args.num_beams)
    elif args.stage == "skinning":
        if args.mesh_npz is None or args.skeleton_npz is None or args.skin_npy is None:
            raise SystemExit(
                "--mesh-npz, --skeleton-npz, and --skin-npy are required for skinning stage"
            )
        _run_skinning_stage(
            args.mesh_npz, args.skeleton_npz, args.skin_npy, args.seed, args.voxel_grid
        )
    else:
        _orchestrate(args)


if __name__ == "__main__":
    main()

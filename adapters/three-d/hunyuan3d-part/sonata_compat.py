"""Pure-PyTorch compatibility layer for Sonata and X-Part native extension uses.

Neither ``spconv``/``cumm``, ``torch_scatter``, nor ``torch_cluster`` ships Linux ``aarch64``
wheels for CUDA 13 (``sm_121``). Hunyuan3D-Part's Sonata backbone and X-Part VAE encoder use only:

- ``spconv.pytorch.SparseConvTensor`` (container with ``replace_feature`` and ``indice_dict``),
- ``spconv.pytorch.SubMConv3d(C, C, kernel_size=3, bias=True, indice_key=...)``
  (submanifold 3x3x3 sparse convolution with stride=1, dilation=1, groups=1 and KRSC weight
  layout ``(out_channels, kD, kH, kW, in_channels)``),
- ``spconv.pytorch.modules.is_spconv_module``,
- ``torch_scatter.segment_csr(src, indptr, out=None, reduce=...)``, and
- ``torch_cluster.fps(src, batch=None, ratio=None, random_start=True, batch_size=None, ptr=None)``.

Calling :func:`install` before importing ``partgen`` registers those exact modules in
``sys.modules`` (with valid ``__spec__`` objects) so upstream checkpoints load untouched and
run on CPU or CUDA without custom kernels.
"""

from __future__ import annotations

import importlib.machinery
import math
import sys
import types
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

_REDUCE_MAP = {
    "sum": "sum",
    "mean": "mean",
    "min": "amin",
    "max": "amax",
}

_POSITIVE_HALF_OFFSETS: tuple[tuple[int, int, int], ...] = tuple(
    (dz, dy, dx)
    for dz in (-1, 0, 1)
    for dy in (-1, 0, 1)
    for dx in (-1, 0, 1)
    if (dz, dy, dx) > (0, 0, 0)
)


class SparseConvTensor:
    """Minimal pure-PyTorch stand-in for ``spconv.pytorch.SparseConvTensor``."""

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

    def replace_feature(self, feature: torch.Tensor) -> SparseConvTensor:
        return SparseConvTensor(
            features=feature,
            indices=self.indices,
            spatial_shape=self.spatial_shape,
            batch_size=self.batch_size,
            indice_dict=self.indice_dict,
        )


def _build_subm3x3_pairs(
    indices: torch.Tensor,
) -> dict[tuple[int, int, int], tuple[torch.Tensor, torch.Tensor]]:
    """Build ``(dst, src)`` index pairs for every non-center 3x3x3 neighbor offset."""
    n = int(indices.shape[0])
    if n == 0:
        return {}
    batch = indices[:, 0].to(torch.int64)
    raw_coords = indices[:, 1:].to(torch.int64)
    if int(batch.min().item()) < 0:
        raise ValueError("SparseConvTensor batch indices must be non-negative")
    # Shift so every active coordinate is >= 1, guaranteeing +/-1 offsets stay in [0, s-1].
    coords = raw_coords - raw_coords.min(dim=0).values + 1
    sz = int(coords[:, 0].max().item()) + 2
    sy = int(coords[:, 1].max().item()) + 2
    sx = int(coords[:, 2].max().item()) + 2
    b_max = int(batch.max().item()) + 1
    if b_max * sz * sy * sx >= (1 << 62):
        raise ValueError(
            f"sparse coordinate grid ({b_max}, {sz}, {sy}, {sx}) exceeds int64 key capacity"
        )
    keys = ((batch * sz + coords[:, 0]) * sy + coords[:, 1]) * sx + coords[:, 2]
    sorted_keys, sort_order = torch.sort(keys)
    pairs: dict[tuple[int, int, int], tuple[torch.Tensor, torch.Tensor]] = {}
    for dz, dy, dx in _POSITIVE_HALF_OFFSETS:
        delta = (dz * sy + dy) * sx + dx
        query = keys + delta
        pos = torch.searchsorted(sorted_keys, query)
        pos_clamped = pos.clamp_max(n - 1)
        hit = (pos < n) & (sorted_keys[pos_clamped] == query)
        dst = torch.nonzero(hit, as_tuple=False).squeeze(-1)
        if dst.numel() == 0:
            continue
        src = sort_order[pos_clamped[dst]]
        pairs[(1 + dz, 1 + dy, 1 + dx)] = (dst, src)
        # By symmetry, coord[src] = coord[dst] + offset => coord[dst] = coord[src] - offset.
        pairs[(1 - dz, 1 - dy, 1 - dx)] = (src, dst)
    return pairs


def _as_triple(value: int | tuple[int, int, int], name: str) -> tuple[int, int, int]:
    if isinstance(value, int):
        return (value, value, value)
    if len(value) == 3 and all(isinstance(v, int) for v in value):
        return (int(value[0]), int(value[1]), int(value[2]))
    raise ValueError(f"{name} must be an int or 3-tuple of ints, got {value!r}")


class SubMConv3d(nn.Module):
    """Exact pure-PyTorch ``spconv.pytorch.SubMConv3d`` for 3x3x3 kernels (KRSC weights)."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int | tuple[int, int, int] = 3,
        stride: int | tuple[int, int, int] = 1,
        padding: int | tuple[int, int, int] = 0,
        dilation: int | tuple[int, int, int] = 1,
        groups: int = 1,
        bias: bool = True,
        indice_key: str | None = None,
        algo: Any = None,
    ) -> None:
        super().__init__()
        k = _as_triple(kernel_size, "kernel_size")
        s = _as_triple(stride, "stride")
        d = _as_triple(dilation, "dilation")
        if k != (3, 3, 3):
            raise NotImplementedError(f"SubMConv3d supports kernel_size=3 only, got {k}")
        if s != (1, 1, 1):
            raise NotImplementedError(f"SubMConv3d supports stride=1 only, got {s}")
        if d != (1, 1, 1):
            raise NotImplementedError(f"SubMConv3d supports dilation=1 only, got {d}")
        if groups != 1:
            raise NotImplementedError(f"SubMConv3d supports groups=1 only, got {groups}")
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.kernel_size = k
        self.stride = s
        self.padding = _as_triple(padding, "padding")
        self.dilation = d
        self.groups = groups
        self.indice_key = indice_key
        self.algo = algo
        # spconv 2.x KRSC weight layout: (out_channels, kD, kH, kW, in_channels).
        self.weight = nn.Parameter(torch.empty(out_channels, 3, 3, 3, in_channels))
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_channels))
        else:
            self.register_parameter("bias", None)
        nn.init.kaiming_uniform_(self.weight)

    def forward(self, input: SparseConvTensor) -> SparseConvTensor:
        features = input.features
        n = int(features.shape[0])
        if n == 0:
            return input.replace_feature(features.new_zeros((0, self.out_channels)))
        if self.indice_key is not None and self.indice_key in input.indice_dict:
            pairs = input.indice_dict[self.indice_key]
        else:
            pairs = _build_subm3x3_pairs(input.indices)
            if self.indice_key is not None:
                input.indice_dict[self.indice_key] = pairs

        dtype = features.dtype
        center_w = self.weight[:, 1, 1, 1, :].to(dtype=dtype)
        bias = None if self.bias is None else self.bias.to(dtype=dtype)
        out = F.linear(features, center_w, bias)
        for (kd, kh, kw), (dst, src) in pairs.items():
            w = self.weight[:, kd, kh, kw, :].to(dtype=dtype)
            contrib = F.linear(features.index_select(0, src), w, None)
            out.index_add_(0, dst, contrib)
        return input.replace_feature(out)


def is_spconv_module(module: nn.Module) -> bool:
    return isinstance(module, SubMConv3d)


def segment_csr(
    src: torch.Tensor,
    indptr: torch.Tensor,
    out: torch.Tensor | None = None,
    reduce: str = "sum",
) -> torch.Tensor:
    """Exact pure-PyTorch ``torch_scatter.segment_csr`` over dimension 0."""
    if reduce not in _REDUCE_MAP:
        raise ValueError(f"unsupported segment_csr reduce={reduce!r}")
    if indptr.ndim != 1 or indptr.numel() < 1:
        raise ValueError("indptr must be a non-empty 1D tensor")
    num_segments = int(indptr.shape[0]) - 1
    out_shape = (num_segments, *src.shape[1:])
    if out is None:
        result = src.new_zeros(out_shape)
    else:
        result = out
    if num_segments == 0 or src.shape[0] == 0:
        return result
    counts = (indptr[1:] - indptr[:-1]).to(dtype=torch.long)
    seg_ids = torch.repeat_interleave(
        torch.arange(num_segments, device=src.device, dtype=torch.long), counts
    )
    if seg_ids.shape[0] != src.shape[0]:
        raise ValueError(
            f"indptr total count ({seg_ids.shape[0]}) does not match src rows ({src.shape[0]})"
        )
    index = seg_ids.view(src.shape[0], *([1] * (src.ndim - 1))).expand_as(src)
    result.scatter_reduce_(
        0, index, src, reduce=_REDUCE_MAP[reduce], include_self=out is not None
    )
    return result


def _resolve_batch_ratio(
    ratio: torch.Tensor | float | None,
    batch_id: int,
) -> float:
    if ratio is None:
        return 0.5
    if isinstance(ratio, torch.Tensor):
        if ratio.ndim == 0:
            return float(ratio.item())
        if ratio.ndim == 1:
            if batch_id < 0 or batch_id >= ratio.shape[0]:
                raise ValueError(
                    f"ratio tensor of length {ratio.shape[0]} cannot index batch {batch_id}"
                )
            return float(ratio[batch_id].item())
        raise ValueError(f"ratio tensor must be 0D or 1D, got shape {tuple(ratio.shape)}")
    return float(ratio)


def _fps_segment(
    pts: torch.Tensor,
    ratio: float,
    random_start: bool,
) -> torch.Tensor:
    n = int(pts.shape[0])
    if n == 0 or ratio <= 0.0:
        return pts.new_empty(0, dtype=torch.long)
    m = max(1, min(n, int(math.ceil(n * ratio))))
    pts_f = pts.to(dtype=torch.float32)
    chosen = torch.empty(m, dtype=torch.long, device=pts.device)
    if random_start:
        farthest = torch.randint(0, n, (1,), device=pts.device).squeeze(0)
    else:
        farthest = torch.zeros((), dtype=torch.long, device=pts.device)
    distances = torch.full((n,), float("inf"), dtype=torch.float32, device=pts.device)
    for i in range(m):
        chosen[i] = farthest
        if i + 1 == m:
            break
        diff = pts_f - pts_f[farthest]
        dist = (diff * diff).sum(dim=-1)
        distances = torch.minimum(distances, dist)
        farthest = torch.argmax(distances)
    return chosen


def fps(
    src: torch.Tensor,
    batch: torch.Tensor | None = None,
    ratio: torch.Tensor | float | None = None,
    random_start: bool = True,
    batch_size: int | None = None,
    ptr: torch.Tensor | list[int] | None = None,
) -> torch.Tensor:
    """Pure-PyTorch ``torch_cluster.fps`` farthest point sampling."""
    del batch_size
    if src.ndim == 1:
        src = src.unsqueeze(-1)
    elif src.ndim != 2:
        raise ValueError(f"fps expects 1D or 2D src tensor, got shape {tuple(src.shape)}")
    if src.shape[0] == 0:
        return src.new_empty(0, dtype=torch.long)

    if ptr is not None:
        bounds = (
            [int(v) for v in ptr.detach().cpu().tolist()]
            if isinstance(ptr, torch.Tensor)
            else [int(v) for v in ptr]
        )
        if len(bounds) < 2:
            return src.new_empty(0, dtype=torch.long)
        selected_ptr: list[torch.Tensor] = []
        for b_idx, (start, end) in enumerate(zip(bounds[:-1], bounds[1:], strict=True)):
            if end <= start:
                continue
            r = _resolve_batch_ratio(ratio, b_idx)
            local_idx = _fps_segment(src[start:end], r, random_start)
            if local_idx.numel() > 0:
                selected_ptr.append(local_idx + start)
        return (
            torch.cat(selected_ptr, dim=0)
            if selected_ptr
            else src.new_empty(0, dtype=torch.long)
        )

    if batch is None:
        return _fps_segment(src, _resolve_batch_ratio(ratio, 0), random_start)

    if batch.ndim != 1 or batch.shape[0] != src.shape[0]:
        raise ValueError(
            f"batch must be 1D with length {src.shape[0]}, got shape {tuple(batch.shape)}"
        )
    selected_batch: list[torch.Tensor] = []
    for b in torch.unique(batch, sorted=True).tolist():
        b_int = int(b)
        pts_idx = torch.nonzero(batch == b_int, as_tuple=False).squeeze(-1)
        if pts_idx.numel() == 0:
            continue
        r = _resolve_batch_ratio(ratio, b_int)
        local_idx = _fps_segment(src.index_select(0, pts_idx), r, random_start)
        if local_idx.numel() > 0:
            selected_batch.append(pts_idx.index_select(0, local_idx))
    return (
        torch.cat(selected_batch, dim=0)
        if selected_batch
        else src.new_empty(0, dtype=torch.long)
    )


def _make_module(name: str, *, is_package: bool = False) -> types.ModuleType:
    module = types.ModuleType(name)
    module.__spec__ = importlib.machinery.ModuleSpec(name, loader=None)
    if is_package:
        module.__path__ = []
    return module


def install() -> None:
    """Register pure-PyTorch ``spconv``, ``torch_scatter`` and ``torch_cluster`` shims."""
    if "spconv.pytorch" not in sys.modules:
        spconv_pkg = _make_module("spconv", is_package=True)
        pytorch_pkg = _make_module("spconv.pytorch", is_package=True)
        modules_mod = _make_module("spconv.pytorch.modules")
        modules_mod.is_spconv_module = is_spconv_module  # type: ignore[attr-defined]
        pytorch_pkg.SparseConvTensor = SparseConvTensor  # type: ignore[attr-defined]
        pytorch_pkg.SubMConv3d = SubMConv3d  # type: ignore[attr-defined]
        pytorch_pkg.modules = modules_mod  # type: ignore[attr-defined]
        spconv_pkg.pytorch = pytorch_pkg  # type: ignore[attr-defined]
        sys.modules["spconv"] = spconv_pkg
        sys.modules["spconv.pytorch"] = pytorch_pkg
        sys.modules["spconv.pytorch.modules"] = modules_mod

    if "torch_scatter" not in sys.modules:
        scatter_mod = _make_module("torch_scatter")
        scatter_mod.segment_csr = segment_csr  # type: ignore[attr-defined]
        sys.modules["torch_scatter"] = scatter_mod

    if "torch_cluster" not in sys.modules:
        cluster_mod = _make_module("torch_cluster")
        cluster_mod.fps = fps  # type: ignore[attr-defined]
        sys.modules["torch_cluster"] = cluster_mod

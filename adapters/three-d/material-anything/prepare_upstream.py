"""Patch extracted 3DTopia/MaterialAnything sources for aarch64 CUDA 13 without CuPy.

Replaces ``lib/voronoi.py`` (which imports CuPy and compiles NVRTC kernels at import time) with an
exact Euclidean nearest-neighbor Voronoi propagation backed by ``scipy.ndimage.distance_transform_edt``.
"""

from __future__ import annotations

from pathlib import Path

SOURCE_ROOT = Path("/opt/material-anything")

VORONOI_REPLACEMENT = '''"""Exact Euclidean Voronoi dilation replacing upstream's CuPy JFA kernel."""

from __future__ import annotations

import numpy as np
import torch
from scipy.ndimage import distance_transform_edt


def voronoi_solve(texture: torch.Tensor, mask: torch.Tensor, device: object = "cuda") -> torch.Tensor:
    """Propagate valid texels (``mask > 0``) to their nearest Euclidean neighbor.

    Args:
        texture: Multi-channel tensor of shape ``(H, W, C)``.
        mask: Single-channel tensor of shape ``(H, W)``.
        device: Target device for the returned tensor (defaults to ``texture.device``).
    """
    target_device = texture.device if device is None else torch.device(device)
    valid = (mask.detach().to("cpu").numpy() > 0)
    if not np.any(valid) or np.all(valid):
        return texture.to(device=target_device)
    _distances, indices = distance_transform_edt(~valid, return_indices=True)
    tex_np = texture.detach().to("cpu").numpy()
    filled = tex_np[indices[0], indices[1]]
    return torch.from_numpy(filled).to(device=target_device, dtype=texture.dtype)
'''


def patch_source(root: Path = SOURCE_ROOT) -> None:
    voronoi_path = root / "lib" / "voronoi.py"
    if not voronoi_path.is_file():
        raise SystemExit(f"expected upstream file missing: {voronoi_path}")
    original = voronoi_path.read_text(encoding="utf-8")
    if "import cupy as cp" not in original:
        raise SystemExit("unexpected lib/voronoi.py contents (missing 'import cupy as cp')")
    voronoi_path.write_text(VORONOI_REPLACEMENT, encoding="utf-8")


if __name__ == "__main__":
    patch_source()

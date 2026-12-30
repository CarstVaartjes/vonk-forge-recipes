"""Make PartField's inference model pure PyTorch without torch_scatter or dnnlib_util.

Each edit requires exactly one match, so a moved upstream pin fails the image build instead of
running unpatched code:
1. Replace ``from torch_scatter import scatter_mean`` in ``encoder_pc.py`` with a pure-PyTorch
   ``scatter_mean`` helper matching ``torch_scatter.scatter_mean(src, index, out=out)``.
2. Remove the unused ``from .dnnlib_util import ScopedTorchProfiler, printarr`` import from
   ``encoder_pc.py`` (``dnnlib_util`` imports removed ``distutils``, ``boto3``, ``loguru`` and
   ``psutil``).
"""

from __future__ import annotations

import sys
from pathlib import Path, PurePosixPath

ENCODER_PC = PurePosixPath("partfield/model/PVCNN/encoder_pc.py")

PURE_SCATTER_MEAN = """def scatter_mean(src, index, dim=-1, out=None, dim_size=None):
    if out is None:
        shape = list(src.shape)
        if dim_size is None:
            dim_size = int(index.max().item()) + 1 if index.numel() > 0 else 0
        shape[dim] = dim_size
        out = src.new_zeros(shape)
    expanded = index.expand_as(src)
    out.scatter_add_(dim, expanded, src)
    count = src.new_zeros(out.shape)
    count.scatter_add_(dim, expanded, torch.ones_like(src))
    return out / count.clamp_min(1.0)
"""


def replace_exact(path: Path, old: str, new: str, expected: int = 1) -> None:
    value = path.read_text(encoding="utf-8")
    if value.count(old) != expected:
        raise SystemExit(f"unexpected PartField source layout: {path.name}: {old!r}")
    path.write_text(value.replace(old, new), encoding="utf-8")


def patch_encoder_pc(root: Path) -> None:
    path = root.joinpath(*ENCODER_PC.parts)
    replace_exact(
        path,
        "from torch_scatter import scatter_mean #, scatter_max\n",
        PURE_SCATTER_MEAN,
    )
    replace_exact(
        path,
        "from .dnnlib_util import ScopedTorchProfiler, printarr\n",
        "# removed unused dnnlib_util import (pulls distutils/boto3/loguru/psutil)\n",
    )


def main(argv: list[str]) -> None:
    if len(argv) != 2:
        raise SystemExit("usage: prepare_upstream.py <partfield-root>")
    patch_encoder_pc(Path(argv[1]))


if __name__ == "__main__":
    main(sys.argv)

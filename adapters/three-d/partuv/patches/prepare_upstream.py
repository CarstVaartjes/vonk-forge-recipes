"""Patch EricWang12/PartUV source tree for Linux aarch64 + CUDA 13 (sm_120/sm_121).

Changes applied (every anchor is asserted so upstream drift fails loudly):
1. Remove the x86_64-only ``-mfpmath=sse`` flag from ``CMakeLists.txt``.
2. Set ``CMAKE_CUDA_ARCHITECTURES`` to ``120`` (cubin sm_120 loads on GB10 sm_121)
   and ``CMAKE_CUDA_STANDARD`` to ``17`` (required by CUDA 13 Thrust headers).
3. Replace the ``torch_scatter`` imports in ``conv_pointnet.py`` and
   ``encoder_pc.py`` with pure-PyTorch ``scatter_reduce`` helpers (``torch_scatter``
   has no Linux aarch64 wheel on PyPI).
4. Load the PartField checkpoint with ``weights_only=True`` in ``run_PF.py`` (the
   adapter wraps ``PFInferenceModel`` with ``safe_globals(CHECKPOINT_GLOBALS)``).
"""

from __future__ import annotations

import sys
from pathlib import Path

SCATTER_SHIM = '''# pure-PyTorch replacement for torch_scatter (no Linux aarch64 wheel)
def scatter_mean(src, index, out=None, dim=-1, dim_size=None):
    if out is None:
        size = list(src.shape)
        size[dim] = dim_size if dim_size is not None else int(index.max().item()) + 1
        out = src.new_zeros(size)
    return out.scatter_reduce(dim, index.expand_as(src), src, reduce="mean", include_self=False)


def scatter_max(src, index, out=None, dim=-1, dim_size=None):
    if out is None:
        size = list(src.shape)
        size[dim] = dim_size if dim_size is not None else int(index.max().item()) + 1
        out = src.new_zeros(size)
    return (
        out.scatter_reduce(dim, index.expand_as(src), src, reduce="amax", include_self=False),
        None,
    )
'''


def _replace_exact(path: Path, old: str, new: str) -> None:
    text = path.read_text(encoding="utf-8")
    count = text.count(old)
    if count != 1:
        raise SystemExit(
            f"expected exactly 1 occurrence of patch anchor in {path}, found {count}:\n{old!r}"
        )
    path.write_text(text.replace(old, new, 1), encoding="utf-8")


def patch_partuv(root: Path) -> None:
    pyproject = root / "pyproject.toml"
    _replace_exact(
        pyproject,
        "cmake.verbose = true",
        "build.verbose = true",
    )

    cmake = root / "CMakeLists.txt"
    _replace_exact(
        cmake,
        "set(CMAKE_CUDA_ARCHITECTURES 80 89 90 120)",
        "set(CMAKE_CUDA_ARCHITECTURES 120)",
    )
    _replace_exact(
        cmake,
        "set(CMAKE_CUDA_STANDARD 14)",
        "set(CMAKE_CUDA_STANDARD 17)",
    )
    _replace_exact(
        cmake,
        'set(CMAKE_CXX_FLAGS_RELEASE "${CMAKE_CXX_FLAGS_RELEASE} -ffast-math -mfpmath=sse -Ofast -fno-omit-frame-pointer -march=native")',
        'set(CMAKE_CXX_FLAGS_RELEASE "${CMAKE_CXX_FLAGS_RELEASE} -ffast-math -O3 -fno-omit-frame-pointer")',
    )

    # Patch triangle_intersection CMake hint to point at the root extern/easy_profiler tree
    # (upstream references CMAKE_CURRENT_SOURCE_DIR inside src/triangle_intersection/).
    tri_cmake = root / "src" / "triangle_intersection" / "CMakeLists.txt"
    _replace_exact(
        tri_cmake,
        'HINTS "${CMAKE_CURRENT_SOURCE_DIR}/extern/easy_profiler/lib/cmake/easy_profiler"',
        'HINTS "${CMAKE_SOURCE_DIR}/extern/easy_profiler/lib/cmake/easy_profiler"',
    )

    # Replace torch_scatter imports in PartField PVCNN modules with pure PyTorch scatter_reduce.
    conv_pointnet = (
        root
        / "preprocess_utils"
        / "partfield_official"
        / "partfield"
        / "model"
        / "PVCNN"
        / "conv_pointnet.py"
    )
    _replace_exact(
        conv_pointnet,
        "    from torch_scatter import scatter_mean, scatter_max\n",
        "\n".join(f"    {line}" if line else "" for line in SCATTER_SHIM.splitlines()) + "\n",
    )

    encoder_pc = (
        root
        / "preprocess_utils"
        / "partfield_official"
        / "partfield"
        / "model"
        / "PVCNN"
        / "encoder_pc.py"
    )
    _replace_exact(
        encoder_pc,
        "from torch_scatter import scatter_mean #, scatter_max\n",
        SCATTER_SHIM + "\n",
    )

    # Switch PartField checkpoint loading from weights_only=False to weights_only=True;
    # run.py wraps PFInferenceModel with torch.serialization.safe_globals(CHECKPOINT_GLOBALS).
    run_pf = root / "preprocess_utils" / "partfield_official" / "run_PF.py"
    _replace_exact(
        run_pf,
        "        ckpt = torch.load(checkpoint_path, map_location=device,weights_only=False)\n",
        "        ckpt = torch.load(checkpoint_path, map_location=device, weights_only=True)\n",
    )


def main(argv: list[str] | None = None) -> None:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 1:
        raise SystemExit("usage: prepare_upstream.py <partuv-source-root>")
    patch_partuv(Path(args[0]))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Prebuild sparknet's RoCE proxy and verify installed runtime components."""

from __future__ import annotations

import ctypes
import importlib
import importlib.metadata as meta
import os
import re
import subprocess
from pathlib import Path

EXPECTED_PACKAGES = (
    ("tilelang", "TILELANG_VERSION"),
    ("tile_kernels", "TILE_KERNELS_VERSION"),
    ("dgx-spark-networking", "SPARKNET_VERSION"),
)
OVERLAY_MODULES = (
    "vllm.weightless",
    "vllm.utils.cpu_affinity",
    "vllm.models.hy_v4_flash.glp",
    "vllm.models.hy_v4_flash.tilelang_glp",
    "vllm.models.hy_v4_flash.nvidia.l2_discard",
    "vllm.models.hy_v4_flash.nvidia.sm121_ops",
    "vllm.models.hy_v4_flash.nvidia.prefill_moe_fp4",
    "vllm.models.hy_v4_flash.nvidia.sparkspec_core",
    "vllm.models.hy_v4_flash.nvidia.ytree_hy41",
    "vllm.models.hy_v4_flash.nvidia.copy_hy41",
    "vllm.models.hy_v4_flash.nvidia.sparse_prob_draft",
    "vllm.models.hy_v4_flash.nvidia.startup_accel",
    "vllm.models.hy_v4_flash.nvidia.model_state",
)


def check_packages() -> None:
    for dist_name, env_key in EXPECTED_PACKAGES:
        expected = os.environ[env_key]
        installed = meta.version(dist_name)
        if installed != expected:
            raise AssertionError(f"{dist_name}: got {installed!r}, expected {expected!r}")
    print("cutlass-dsl:", meta.version("nvidia-cutlass-dsl"), flush=True)


def check_cuda() -> None:
    for binary in ("nvcc", "ptxas"):
        output = subprocess.check_output([f"/usr/local/cuda/bin/{binary}", "--version"], text=True)
        if "release 13.5, V13.5.37" not in output:
            raise AssertionError(f"{binary} version mismatch:\n{output}")
    cudart = ctypes.CDLL("/usr/local/cuda/lib64/libcudart.so.13")
    version = ctypes.c_int()
    if cudart.cudaRuntimeGetVersion(ctypes.byref(version)) != 0 or version.value != 13050:
        raise AssertionError(f"unexpected libcudart runtime version: {version.value}")


def check_sparknet() -> None:
    from sparknet.integration.vllm import SparknetOneShotAllReduce
    from sparknet.oneshot._proxy import load as load_proxy

    abi = load_proxy().roce_abi_version()
    if abi != 10:
        raise AssertionError(f"expected sparknet RoCE ABI 10, got {abi}")
    print("sparknet RoCE ABI:", abi, "backend:", SparknetOneShotAllReduce.backend_name, flush=True)


def check_native_ops() -> None:
    import torch

    cu_source = Path("/opt/spark-hy41/csrc/hy41_sm121_ops.cu").read_text(encoding="utf-8")
    op_names = re.findall(r'm\.def\("([A-Za-z0-9_]+)\(', cu_source)
    if not op_names:
        raise AssertionError("failed to extract TORCH_LIBRARY op names from hy41_sm121_ops.cu")

    so_path = Path("/opt/spark-hy41/native/hy41_sm121_ops.so")
    if not so_path.is_file():
        raise AssertionError(f"missing native library: {so_path}")
    torch.ops.load_library(str(so_path))
    missing = [op for op in op_names if not hasattr(torch.ops.hy41_sm121, op)]
    if missing:
        raise AssertionError(f"unregistered hy41_sm121 ops: {missing}")
    print(f"verified {len(op_names)} hy41_sm121 ops", flush=True)


def check_vllm_overlay() -> None:
    for mod_name in OVERLAY_MODULES:
        importlib.import_module(mod_name)
    from vllm.models.deepseek_v41.nvidia.model_state import DeepseekV41ModelState
    from vllm.models.hy_v4_flash.nvidia.model_state import HYV4FlashModelState
    import vllm.models.hy_v4_flash.tilelang_glp as tilelang_glp

    if not issubclass(HYV4FlashModelState, DeepseekV41ModelState):
        raise AssertionError("HYV4FlashModelState is not a DeepseekV41ModelState subclass")
    if tilelang_glp._pick_threads(3072, 8) != 384:
        raise AssertionError("unexpected tilelang_glp thread pick for H=3072")


def main() -> None:
    check_packages()
    check_cuda()
    check_sparknet()
    check_native_ops()
    check_vllm_overlay()
    print("build verification passed", flush=True)


if __name__ == "__main__":
    main()

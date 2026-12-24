import ctypes
import hashlib
import importlib.metadata as metadata
import os
import subprocess
from pathlib import Path

assert metadata.version("nvidia-cutlass-dsl") == "4.7.1"
assert metadata.version("tilelang") == os.environ["TILELANG_VERSION"]
assert metadata.version("tile_kernels") == os.environ["TILE_KERNELS_VERSION"]
assert metadata.version("dgx-spark-networking") == os.environ["SPARKNET_VERSION"]

# Verify CUDA 13.5 toolchain
for tool in ("nvcc", "ptxas"):
    out = subprocess.check_output([f"/usr/local/cuda/bin/{tool}", "--version"], text=True)
    assert "release 13.5, V13.5.37" in out, out
cudart = ctypes.CDLL("/usr/local/cuda/lib64/libcudart.so.13")
rt_ver = ctypes.c_int()
assert cudart.cudaRuntimeGetVersion(ctypes.byref(rt_ver)) == 0 and rt_ver.value == 13050

# Verify patched NCCL 2.30.7
nccl = "/usr/local/lib/python3.12/dist-packages/nvidia/nccl/lib/libnccl.so.2"
ver = ctypes.c_int()
assert ctypes.CDLL(nccl).ncclGetVersion(ctypes.byref(ver)) == 0
assert ver.value == int(os.environ["NCCL_VERSION_CODE"]), ver.value
built_sha = Path("/opt/spark-ernie55/nccl/libnccl.so.2.sha256").read_text().strip()
assert hashlib.sha256(Path(nccl).read_bytes()).hexdigest() == built_sha

# Verify rebuilt SM121 vLLM extensions and patched FlashInfer SM120 sparse MLA .so
for name in ("_C_stable_libtorch", "_moe_C_stable_libtorch"):
    assert Path(f"/opt/spark-ernie55/vllm/vllm/{name}.abi3.so").read_bytes()[:4] == b"\x7fELF"
fi_so = Path("/usr/local/lib/python3.12/dist-packages/flashinfer_jit_cache/jit_cache/sparse_mla_sm120/sparse_mla_sm120.so")
fi_sha = Path("/opt/spark-ernie55/flashinfer/sparse_mla_sm120.so.sha256").read_text().strip()
assert hashlib.sha256(fi_so.read_bytes()).hexdigest() == fi_sha

# Prebuild direct_io io_uring helper and sparknet RoCE proxy
from vllm.model_executor.model_loader.direct_io import _native as direct_native
native_path = getattr(direct_native, "prebuild", direct_native._build)()
assert "liburing.so" in subprocess.check_output(["ldd", str(native_path)], text=True)

from sparknet.oneshot._proxy import load as load_sparknet
from sparknet.integration.vllm import SparknetOneShotAllReduce
abi = load_sparknet().roce_abi_version()
print("sparknet v0.9.4 RoCE proxy ABI:", abi, "adapter:", SparknetOneShotAllReduce.backend_name)
assert abi == 10, f"expected sparknet ABI 10, got {abi}"
from sparknet.oneshot._oneshot_split_tilelang import get_split_launcher  # noqa: F401

import torch
sm121_so = Path("/opt/spark-ernie55/native/ernie55_sm121_ops.so")
assert sm121_so.is_file(), f"missing {sm121_so}"
torch.ops.load_library(str(sm121_so))
for op_name in (
    "split_sigmoid_sum",
    "topk10_routing",
    "fused_split_sigmoid_topk10_routing",
    "mxfp4_markov_greedy_pairs",
    "inv_rope_mxfp8_cast",
    "gated_mxfp8_cast",
    "situ_mxfp8_cast",
    "rmsnorm_mxfp8_cast",
    "vocab_embed_masked_bf16",
    "rmsnorm_fp8_quant_deepgemm",
    "situ_mul_fp8_quant_deepgemm",
    "mhc_post_mean_bf16",
    "roce_stage_v4",
    "roce_copy_sys_to_gpu_v4",
    "roce_add_sys_bf16_v4",
    "prepare_mhc_fn_bf16x2",
    "mhc_sp_fused_post_pre_rmsnorm_fp8",
    "vha_tp2_fp8_inv_rope_quant_noz",
    "sigmoid_mul_fp8_quant_deepgemm",
    "sp_unpack_peer_fp8_dbo",
    "dsa_sparse_mla_extend_bf16",
):
    assert hasattr(torch.ops.ernie55_sm121, op_name), f"missing op {op_name}"

# Verify b12x is absent and ERNIE 5.5 model package loads cleanly
import importlib.util
assert importlib.util.find_spec("b12x") is None, "b12x must not be installed"
import vllm.models.ernie5_5  # noqa: F401
print("spark-ernie55 standalone build checks passed")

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
print("sparknet RoCE proxy ABI:", load_sparknet().roce_abi_version())

# Verify b12x is absent and ERNIE 5.5 model package loads cleanly
import importlib.util
assert importlib.util.find_spec("b12x") is None, "b12x must not be installed"
import vllm.models.ernie5_5  # noqa: F401
print("spark-ernie55 standalone build checks passed")

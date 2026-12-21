import ctypes
import hashlib
import importlib.metadata as metadata
import os
import subprocess
from pathlib import Path

import nvidia.nccl
import torch
from packaging.requirements import Requirement

SHARED = ("nvidia-cutlass-dsl", "quack-kernels")
for consumer in ("vllm", "quack-kernels", "flashinfer-python", "nvidia-cudnn-frontend", "tokenspeed-mla"):
    try:
        requirements = metadata.requires(consumer) or ()
    except metadata.PackageNotFoundError:
        continue
    for raw_requirement in requirements:
        requirement = Requirement(raw_requirement)
        if not requirement.name.startswith(SHARED):
            continue
        if requirement.marker and not requirement.marker.evaluate({"extra": ""}):
            continue
        installed = metadata.version(requirement.name)
        if requirement.specifier and installed not in requirement.specifier:
            raise RuntimeError(f"{consumer} requires {requirement}, but {installed} is installed")

import cutlass.base_dsl.enums  # noqa: F401
import quack.compile_utils  # noqa: F401

assert metadata.version("spark-ds41") == os.environ["SPARK_DS41_VERSION"]
nccl = str(Path(nvidia.nccl.__path__[0]) / "lib/libnccl.so.2")
code = int(os.environ["NCCL_VERSION_CODE"])
compiled = torch.cuda.nccl.version()
assert tuple(compiled[:3]) == (code // 10000, code // 100 % 100, code % 100), (compiled, code)
version = ctypes.c_int()
assert ctypes.CDLL(nccl).ncclGetVersion(ctypes.byref(version)) == 0
assert version.value == code, version.value
with open(nccl, "rb") as handle:
    built = open("/opt/spark-ds41f/nccl/libnccl.so.2.sha256").read().strip()
    assert hashlib.sha256(handle.read()).hexdigest() == built, "NCCL is not the patched build"
for name in ("_C_stable_libtorch", "_moe_C_stable_libtorch"):
    with open(f"/opt/spark-ds41f/candidate/vllm/vllm/{name}.abi3.so", "rb") as handle:
        assert handle.read(4) == b"\x7fELF"

from spark_ds41.direct_io import _native as direct_native
from spark_ds41.engram_rows import _native as engram_native
from spark_ds41.expert_slots import _native as expert_slots_native
from spark_ds41.kv_offload import _native as kv_offload_native

for label, mod in (
    ("direct_io", direct_native),
    ("engram_rows", engram_native),
    ("expert_slots", expert_slots_native),
    ("kv_offload", kv_offload_native),
):
    builder = getattr(mod, "prebuild", mod._build)
    native_path = builder()
    linked = subprocess.check_output(["ldd", str(native_path)], text=True)
    assert "liburing.so" in linked, f"{label} was built without io_uring"
print("canonical runtime build checks passed")

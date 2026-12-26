"""Verify the Vonk packaging of sojufx's Hy4.1 flash NVFP4 image at build time (no GPU)."""

from __future__ import annotations

import importlib.metadata as md
import os
import shutil
from pathlib import Path

EXPECTED = {
    # docker/Dockerfile's PyTorch pins and the fork's requirements/cuda.txt
    "torch": "2.14.0+cu132",
    "flashinfer-python": "0.7.6.post1",
    "vllm": "0.35.0rc1.dev1031+g5443de9e9",
}
# patches/hy41-spark.diff: one line or name the patch adds, per file the launch runs
PATCHED = {
    "config/engram.py": 'for option in ("dp_shared_memory", "embedding_across_dp"):',
    "model_executor/layers/quantization/modelopt.py": "from .online.trunk import trunk_method",
    "model_executor/layers/quantization/online/trunk.py": "VLLM_HY4_TRUNK",
    "models/hy_v4_flash/common/engram.py": "self.disk_offload = storage.disk_offload",
    "models/hy_v4_flash/common/engram_disk.c": "engram_disk_open",
    "models/hy_v4_flash/common/engram_disk.py": "class DiskEngramReader",
}

if not os.access("/opt/vonk/bin/vllm", os.X_OK):
    raise SystemExit("the Vonk vLLM launcher is not executable")
# engram_disk.py compiles engram_disk.c with gcc at every start
if shutil.which("gcc") is None:
    raise SystemExit("the image has no gcc for the Engram reader")

import vllm  # noqa: E402  (after the file checks, so a missing launcher fails first)
from flashinfer.jit.fused_moe import gen_cutlass_fused_moe_sm120_module  # noqa: E402

origin = Path(vllm.__file__).resolve().parent
for relative, marker in PATCHED.items():
    if marker not in (origin / relative).read_text(encoding="utf-8"):
        raise SystemExit(f"{relative} does not carry the kit's patch ({marker!r})")
for package, version in EXPECTED.items():
    found = md.version(package)
    if found != version:
        raise SystemExit(f"{package} is {found}, the kit runs {version}")
spec = gen_cutlass_fused_moe_sm120_module()
if not spec.is_aot:
    raise SystemExit(f"FlashInfer would compile {spec.name} at start: no prebuilt module")
print("HY41_RUNTIME_OK", md.version("vllm"), spec.get_library_path())

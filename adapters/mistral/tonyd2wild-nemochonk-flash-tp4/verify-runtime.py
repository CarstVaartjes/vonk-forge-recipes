"""Verify the Vonk packaging of tonyd2wild's Mistral 5 Flash TP4 image at build time (no GPU, no fabric)."""

from __future__ import annotations

import ctypes
import importlib.metadata as md
import os
import sys
from pathlib import Path

SOURCE = Path("/opt/nemochonk/src")
SITE = Path("/usr/local/lib/python3.12/dist-packages")
SYSLIB = Path("/opt/flash-syslib")
EXPECTED = {
    # scripts/constraints.txt (the Nano kit's, vendored at dec2f58): the omni image's packages the fork keeps
    "torch": "2.14.0+cu132",
    "flashinfer-python": "0.7.6.post1",
    "humming-kernels": "0.1.20",
    "nvidia-cutlass-dsl": "4.8.0",
    "transformers": "5.22.0",
    "triton": "3.8.0",
    # vonk-constraints.txt: what the fork adds (the Nano kit's README, Python env)
    "huggingface_hub": "2.8.0",
    "mistral_common": "2.0.0rc1",
}
# patches/flash_00_all_combined.diff: one line each part adds, per patched file
PATCHED = {
    "vllm/models/mistral/mistral_large5/nvidia/moe.py": "is_device_capability_family(120)",
    "vllm/models/mistral/mistral_large5/nvidia/mxfp4_routed_experts.py": "is_device_capability_family(120)",
    "vllm/models/mistral/mistral_large5/nvidia/sparse_mqa.py": "capability.major in (9, 10, 12)",
    "vllm/v1/worker/gpu/sample/prompt_logprob.py": "CHUNK_SIZE = 128",
    "vllm/models/mistral/mistral_large5/nvidia/fp8_scales.py": "VLLM_ML5_ONLINE_MXFP8",
    "vllm/models/mistral/mistral_large5/nvidia/model.py": "def online_mxfp8_block_scale(",
    "vllm/model_executor/layers/logits_processor.py": "_mxfp8_head",
    "vllm/distributed/device_communicators/cuda_communicator.py": "VLLM_ROCE_1SHOT_ALLREDUCE",
}

if not os.access("/opt/vonk/bin/vllm", os.X_OK):
    raise SystemExit("the Vonk vLLM launcher is not executable")
if not os.access("/opt/nemochonk/venv/bin/vllm", os.X_OK):
    raise SystemExit("the fork's vllm entry point is missing from the venv")
if Path(sys.base_prefix).resolve() != Path("/usr").resolve():
    raise SystemExit(f"the venv runs {sys.base_prefix}, not the NGC image's /usr/bin/python3")

import vllm  # noqa: E402  (after the file checks, so a missing launcher fails first)

origin = Path(vllm.__file__).resolve().parent
if origin != SOURCE / "vllm":
    raise SystemExit(f"vllm resolves to {origin}, not the patched fork in {SOURCE}")
for library in ("_C_stable_libtorch.abi3.so", "_moe_C_stable_libtorch.abi3.so"):
    if not (origin / library).is_file():
        raise SystemExit(f"the precompiled {library} was not placed in the fork's tree")
for relative, marker in PATCHED.items():
    if marker not in (SOURCE / relative).read_text(encoding="utf-8"):
        raise SystemExit(f"{relative} does not carry the kit's patch ({marker!r})")
for package, version in EXPECTED.items():
    found = md.version(package)
    if found != version:
        raise SystemExit(f"{package} is {found}, the kit runs {version}")
if not md.version("meteorjson"):
    raise SystemExit("meteorjson is not installed")

import torch  # noqa: E402

if Path(torch.__file__).resolve().parent != SITE / "torch":
    raise SystemExit(f"torch resolves to {torch.__file__}, not the omni dist-packages in {SITE}")

# README section 3, step 5: cv2 (mistral_common's image path) loads with syslib/ on the path.
import cv2  # noqa: E402,F401

# The 1-shot all-reduce: the module in the fork's tree, its verbs library, and its kernel compiled by NVRTC
# (the module compiles it at start; that step needs no GPU).
from vllm.distributed.device_communicators import roce_1shot_all_reduce  # noqa: E402

ctypes.CDLL(str(SYSLIB / "libroce_1shot_verbs.so"))
errors: list[str] = []
for arch in ("compute_121", "compute_120", "sm_120", "sm_90"):  # the module's own order
    try:
        if roce_1shot_all_reduce.compile_roce_1shot_ptx(arch):
            break
    except RuntimeError as error:
        errors.append(f"{arch}: {error}")
else:
    raise SystemExit("NVRTC cannot compile the 1-shot all-reduce kernel: " + "; ".join(errors))
print("NEMOCHONK_FLASH_RUNTIME_OK", md.version("vllm"))

"""Verify the Vonk packaging of tonyd2wild's Mistral 5 Nano image at build time (no GPU)."""

from __future__ import annotations

import importlib.metadata as md
import os
from pathlib import Path

SOURCE = Path("/opt/nemochonk/src")
EXPECTED = {
    # scripts/constraints.txt: the image's packages the fork must keep
    "torch": "2.14.0+cu132",
    "flashinfer-python": "0.7.6.post1",
    "humming-kernels": "0.1.20",
    "nvidia-cutlass-dsl": "4.8.0",
    "transformers": "5.22.0",
    # vonk-constraints.txt: what the fork adds (the creator's README)
    "huggingface_hub": "2.8.0",
    "mistral_common": "2.0.0rc1",
}
# patches/all_patches.diff: one line each patch adds, per patched file
PATCHED = {
    "vllm/models/mistral/mistral_large5/nvidia/moe.py": "is_device_capability_family(120)",
    "vllm/models/mistral/mistral_large5/nvidia/mxfp4_routed_experts.py": "is_device_capability_family(120)",
    "vllm/models/mistral/mistral_large5/nvidia/sparse_mqa.py": "capability.major in (9, 10, 12)",
    "vllm/models/mistral/mistral_large5/nvidia/fp8_scales.py": "VLLM_ML5_ONLINE_MXFP8",
    "vllm/models/mistral/mistral_large5/nvidia/model.py": "def online_mxfp8_block_scale(",
    "vllm/model_executor/layers/logits_processor.py": "_mxfp8_head",
    "vllm/model_executor/kernels/linear/__init__.py": "envs.VLLM_DISABLED_KERNELS or []",
    "vllm/model_executor/layers/fused_moe/experts/fused_humming_moe.py": "VLLM_ML5_FAST_MOE_ACT",
    "vllm/model_executor/layers/quantization/online/int4.py": "class Int4PerGroup16AsymLMHeadMethod(",
    "vllm/models/mistral/mistral_large5/nvidia/mlp.py": "def _clamped_relu2_bf16_exact_into(",
    "vllm/v1/worker/gpu/sample/prompt_logprob.py": "CHUNK_SIZE = 128",
}

if not os.access("/opt/vonk/bin/vllm", os.X_OK):
    raise SystemExit("the Vonk vLLM launcher is not executable")
if not os.access("/opt/nemochonk/venv/bin/vllm", os.X_OK):
    raise SystemExit("the fork's vllm entry point is missing from the venv")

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
print("NEMOCHONK_RUNTIME_OK", md.version("vllm"))

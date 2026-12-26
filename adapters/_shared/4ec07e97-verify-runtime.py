"""Verify the Vonk packaging of sojufx's Mistral 5 Nano NVFP4 image at build time (no GPU)."""

from __future__ import annotations

import importlib.metadata as md
import os
from pathlib import Path

EXPECTED = {
    # docker/Dockerfile's PyTorch pins and the fork's requirements/cuda.txt
    "torch": "2.14.0+cu132",
    "flashinfer-python": "0.7.6.post1",
    "vllm": "0.35.0rc1.dev1031+g5443de9e9",
}
# patches/nemochonk-sm121.diff: one line the patch adds, per patched file
PATCHED = {
    "model_executor/layers/fused_moe/activation.py": "MoEActivation.CLAMPED_RELU2_NO_MUL",
    "model_executor/layers/fused_moe/experts/flashinfer_cutlass_moe.py": "self.clamped_relu2_limit = None",
    "model_executor/layers/logits_processor.py": "apply_with_output_dtype",
    "model_executor/layers/quantization/__init__.py": '"mistral_nvfp4_routed_experts"',
    "models/mistral/mistral_large5/nvidia/model.py": "Fp8PtpcOnlineLinearMethod",
    "models/mistral/mistral_large5/nvidia/nvfp4_routed_experts.py": "import json",
    "transformers_utils/configs/mistral.py": "PackNvfp4RoutedExperts",
    "v1/worker/gpu/sample/prompt_logprob.py": "from uuid import uuid4",
    "v1/worker/gpu/spec_decode/eagle/config.py": '"mistral_large5_mtp"',
}

if not os.access("/opt/vonk/bin/vllm", os.X_OK):
    raise SystemExit("the Vonk vLLM launcher is not executable")
if not Path("/tuning/fp4-modules.json").is_file():
    raise SystemExit("the kit's tuning/fp4-modules.json is not at /tuning")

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
print("NEMOCHONK_RUNTIME_OK", md.version("vllm"), spec.get_library_path())

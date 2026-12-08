"""Verify the Vonk packaging of the Ling 3.2 Flash vLLM image and the kit's three patches at build time."""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path

if not os.access("/opt/vonk/bin/vllm", os.X_OK):
    raise SystemExit("Vonk vLLM launcher is not executable")
if not Path("/opt/vonk/bin/peer_watch.py").is_file():
    raise SystemExit("the peer watchdog is missing next to the launcher")
spec = importlib.util.find_spec("vllm")
if spec is None or spec.origin is None:
    raise SystemExit("the vllm package is not importable in the base image")
package = Path(spec.origin).parent
registry = package / "model_executor" / "models" / "registry.py"
if "BailingMoeV3VLForConditionalGeneration" not in registry.read_text(encoding="utf-8"):
    raise SystemExit("this vLLM build does not register Ling 3.2 (BailingMoeV3VLForConditionalGeneration)")
for patched, marker in (
    ("model_executor/layers/quantization/fp8.py", "ling32flash-nvfp4 patch"),
    ("v1/attention/ops/triton_decode_attention.py", "fp8fix"),
    ("v1/worker/extensible_kv_cache.py", "fp8fix"),
):
    if marker not in (package / patched).read_text(encoding="utf-8"):
        raise SystemExit(f"the kit's patch is not applied to vllm/{patched}")

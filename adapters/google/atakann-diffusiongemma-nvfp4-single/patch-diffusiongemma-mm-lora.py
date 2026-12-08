#!/usr/bin/env python3
"""Backport vLLM #57589 (ff0c885494): DiffusionGemma sets the flag its borrowed Gemma4 image path reads.

vLLM 0.30.0 gives DiffusionGemmaForConditionalGeneration Gemma4's ``_process_image_input``, which reads
``self._enable_mm_lora``, but never sets it, so every image request raised AttributeError in the
engine core and stopped the server. Upstream main sets the flag in ``__init__`` exactly as below.
"""

import sys
from pathlib import Path

ANCHOR = """        # ---- Vision tower ----
        vision_config = getattr(config, "vision_config", None)
"""
FIX = """        # ---- Vision tower ----
        # Gemma4's image path, borrowed below, reads this flag.
        lora_config = vllm_config.lora_config
        self._enable_mm_lora = bool(
            lora_config is not None and lora_config.enable_tower_connector_lora
        )
        vision_config = getattr(config, "vision_config", None)
"""


def patch_text(source: str) -> str:
    if "self._enable_mm_lora = " in source:
        return source
    if source.count(ANCHOR) != 1:
        raise ValueError("vLLM's DiffusionGemma model changed; review the backport")
    return source.replace(ANCHOR, FIX, 1)


if __name__ == "__main__":
    target = Path(sys.argv[1])
    target.write_text(patch_text(target.read_text()))

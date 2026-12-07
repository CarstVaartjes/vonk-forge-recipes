"""The atakann DiffusionGemma backport sets the flag Gemma4's borrowed image path reads (vLLM #57589)."""

from __future__ import annotations

import runpy
from types import SimpleNamespace
from typing import Any

import pytest
from repo_root import ROOT

PATCHER = runpy.run_path(
    str(
        ROOT
        / "adapters/google/atakann-diffusiongemma-nvfp4-single/patch-diffusiongemma-mm-lora.py"
    )
)

# vLLM 0.30.0's DiffusionGemmaForConditionalGeneration.__init__ around the anchor, reduced.
V0_30_0 = """
class DiffusionGemma:
    def __init__(self, *, vllm_config, config):
        text_config = config
        text_config.attention_k_eq_v = True

        # ---- Vision tower ----
        vision_config = getattr(config, "vision_config", None)
        self.vision_config = vision_config
"""


def _model(lora_config: Any) -> Any:
    namespace: dict[str, Any] = {}
    code = compile(PATCHER["patch_text"](V0_30_0), "<diffusion_gemma>", "exec")
    exec(code, namespace)  # noqa: S102
    return namespace["DiffusionGemma"](
        vllm_config=SimpleNamespace(lora_config=lora_config), config=SimpleNamespace()
    )


@pytest.mark.parametrize(
    ("lora_config", "expected"),
    [
        (None, False),
        (SimpleNamespace(enable_tower_connector_lora=False), False),
        (SimpleNamespace(enable_tower_connector_lora=True), True),
    ],
)
def test_patched_model_has_the_image_path_flag(
    lora_config: Any, expected: bool
) -> None:
    assert _model(lora_config)._enable_mm_lora is expected


def test_patch_is_idempotent_and_refuses_a_changed_model() -> None:
    once = PATCHER["patch_text"](V0_30_0)
    assert PATCHER["patch_text"](once) == once
    with pytest.raises(ValueError):
        PATCHER["patch_text"](V0_30_0.replace("# ---- Vision tower ----", "# vision"))

from __future__ import annotations

import runpy
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from repo_root import ROOT
from test_hunyuan_single_recipes import video_module

from recipe_tooling.qualification.recipe_source import read_recipe_document
from vonk_forge_contracts import RecipeDefinition, read_recipe


def _recipe(slug: str) -> RecipeDefinition:
    return read_recipe(read_recipe_document(ROOT / "recipes" / f"{slug}.json"))


def _arguments(recipe: RecipeDefinition) -> dict[str, object]:
    return {item.name: item.value for item in recipe.runtime.arguments}


def test_qwen_image_2512_options_keep_square_default_and_resolve_supported_canvases() -> (
    None
):
    recipe = _recipe("qwen-image-2512-diffusers-single")
    default = recipe.with_option_choices({})
    assert (_arguments(default)["width"], _arguments(default)["height"]) == (1328, 1328)

    expected = {
        "landscape": (1664, 928),
        "portrait": (928, 1664),
        "landscape-4-3": (1472, 1104),
        "portrait-3-4": (1104, 1472),
        "landscape-3-2": (1584, 1056),
        "portrait-2-3": (1056, 1584),
    }
    for choice, size in expected.items():
        arguments = _arguments(recipe.with_option_choices({"aspect-ratio": choice}))
        assert (arguments["width"], arguments["height"]) == size
        assert size[0] % 16 == size[1] % 16 == 0


def test_hunyuan_i2v_option_resolves_to_checkpoint_supported_native_steps() -> None:
    recipe = _recipe("hunyuan-video-15-i2v-step-distilled-diffusers-single")

    module = video_module()
    default = _arguments(recipe.with_option_choices({}))
    twelve = _arguments(recipe.with_option_choices({"inference-steps": "twelve-step"}))
    assert default["num-inference-steps"] == 8
    assert twelve["num-inference-steps"] == 12
    for steps in (default["num-inference-steps"], twelve["num-inference-steps"]):
        assert module._variant("image-to-image", 480, steps, 1.0) == (
            "HunyuanVideo15ImageToVideoPipeline"
        )


def test_qwen_image_option_arguments_reach_the_native_pipeline(
    tmp_path, monkeypatch
) -> None:

    recipe = _recipe("qwen-image-2512-diffusers-single")
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    (inputs / "prompt.txt").write_text("A red fox", encoding="utf-8")

    class Image:
        def save(self, path, *, format):
            Path(path).write_bytes(format.encode())

    class Pipeline:
        def __init__(self):
            self.call: dict[str, object] | None = None

        def to(self, device):
            assert device == "cuda"
            return self

        def __call__(self, **kwargs):
            self.call = kwargs
            return SimpleNamespace(images=[Image()])

    pipeline = Pipeline()
    torch = SimpleNamespace(
        bfloat16=object(),
        Generator=lambda *, device: SimpleNamespace(manual_seed=lambda seed: seed),
    )
    diffusers = SimpleNamespace(
        QwenImagePipeline=SimpleNamespace(
            from_pretrained=lambda *args, **kwargs: pipeline
        )
    )
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "diffusers", diffusers)
    adapter = runpy.run_path(
        str(ROOT / "adapters/image/qwen-image-2512-diffusers/qwen_image.py")
    )
    adapter["_prompt"].__globals__["_INPUT_DIR"] = inputs

    for choice, size in ((None, (1328, 1328)), ("landscape", (1664, 928))):
        selected = recipe.with_option_choices(
            {} if choice is None else {"aspect-ratio": choice}
        )
        argv = ["qwen_image.py"]
        for argument in selected.runtime.arguments:
            argv.extend((f"--{argument.name}", str(argument.value)))
        output = tmp_path / (choice or "square")
        argv.extend(("--output-dir", str(output)))
        monkeypatch.setattr(sys, "argv", argv)
        adapter["main"]()
        assert pipeline.call is not None
        assert (pipeline.call["width"], pipeline.call["height"]) == size
        assert (output / "qwen-image.png").is_file()


@pytest.mark.parametrize(
    "slug",
    [
        "glm-5-3-flash-exl3-dflash2-tensorfold-mia-dual",
        "glm-5-3-flash-exl3-dflash2-tensorfold-mia-four",
    ],
)
def test_glm_mia_1104_engine_options_bind_to_the_engines_values(slug: str) -> None:
    """tool_call_guard and extra_eos reach the engine as patches 0010 and 0009 read them.

    Patch 0009 looks each TF_EXTRA_EOS name up in the tokenizer, so "none" would be token id 6697 and end replies that
    write the word; the engine's off value is unset or empty (the kit leaves the variable out).
    """
    recipe = _recipe(slug)

    def env(**choices: str) -> dict[str, object]:
        resolved = recipe.with_option_choices(choices)
        return {item.name: item.value for item in resolved.runtime.environment}

    assert env()["TF_EXTRA_EOS"] == "<|assistant|>"
    assert "TF_TOOL_CALL_GUARD" not in env()
    assert env(extra_eos="assistant")["TF_EXTRA_EOS"] == "<|assistant|>"
    assert env(extra_eos="checkpoint")["TF_EXTRA_EOS"] == ""
    assert env(tool_call_guard="off").get("TF_TOOL_CALL_GUARD") is None
    assert env(tool_call_guard="on")["TF_TOOL_CALL_GUARD"] == "1"
    for choices in ({}, {"extra_eos": "checkpoint"}, {"tool_call_guard": "on"}):
        assert "none" not in env(**choices).values()

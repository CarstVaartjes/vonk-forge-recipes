# pyright: reportArgumentType=false
# pyright: reportAttributeAccessIssue=false
# pyright: reportGeneralTypeIssues=false
# pyright: reportIndexIssue=false
# The tests index recipe documents loaded as plain JSON.
from __future__ import annotations

import unittest
from pathlib import Path
from typing import Any

from documents import json_document
from repo_root import ROOT

from recipe_tooling.qualification.recipe_source import read_recipe_document

RECIPES = {
    name: ROOT / "recipes" / filename
    for name, filename in {
        "nano": "nemotron-3-nano-30b-a3b-vllm-single.json",
        "omni": "nemotron-3-nano-omni-30b-a3b-vllm-single.json",
        "super": "nemotron-3-super-120b-a12b-vllm-single.json",
    }.items()
}


def read(path: Path) -> dict[str, object]:
    return json_document(path.read_text(encoding="utf-8"))


def recipe_model(recipe: dict[str, Any], index: int = 0) -> dict[str, object]:
    return read(ROOT / "models" / (recipe["models"][index]["model"]["slug"] + ".json"))


def arguments(recipe: dict[str, Any]) -> dict[str, object]:
    return {item["name"]: item.get("value") for item in recipe["runtime"]["arguments"]}


class NemotronExecutableRecipeTests(unittest.TestCase):
    def test_custom_reasoning_parser_is_selected_from_model_manifest(self) -> None:
        expected = {
            "nano": "nano_v3_reasoning_parser.py",
            "super": "super_v3_reasoning_parser.py",
        }
        for name, filename in expected.items():
            with self.subTest(profile=name):
                recipe: dict[str, Any] = read_recipe_document(RECIPES[name])
                args = arguments(recipe)
                assert args["reasoning-parser-plugin"].split("/")[-1] == filename
                model = recipe_model(recipe)
                selected = {item["file_id"] for item in recipe["models"][0]["files"]}
                manifest = next(
                    item for item in model["files"] if item["path"] == filename
                )
                assert manifest["id"] in selected
                assert "runtime" in manifest["roles"]

    def test_super_uses_fp4_mamba_and_mtp_contract(self) -> None:
        recipe = read_recipe_document(RECIPES["super"])
        args = arguments(recipe)
        assert args["quantization"] == "modelopt_fp4"
        assert args["moe-backend"] == "marlin"
        assert args["mamba-ssm-cache-dtype"] == "float16"
        assert json_document(args["speculative-config"]) == {
            "method": "mtp",
            "num_speculative_tokens": 3,
            "model": "/models/drafter",
            "moe_backend": "triton",
        }
        assert len(recipe["models"]) == 2
        models: Any = recipe["models"]
        drafter = models[1]["files"][0]
        assert drafter["mount"]["target"] == "/models/drafter"


if __name__ == "__main__":
    unittest.main()

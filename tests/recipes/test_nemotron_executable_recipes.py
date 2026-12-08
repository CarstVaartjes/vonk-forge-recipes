# pyright: reportArgumentType=false
# pyright: reportAttributeAccessIssue=false
# pyright: reportGeneralTypeIssues=false
# pyright: reportIndexIssue=false
# The tests index recipe documents loaded as plain JSON.
from __future__ import annotations

import re
import unittest
from pathlib import Path
from typing import Any

from catalog_documents import catalog_models
from documents import json_document, recipe_api, recipe_display
from repo_root import ROOT

from recipe_tooling import catalog_index
from recipe_tooling.qualification.recipe_source import read_recipe_document
from vonk_forge_contracts import RecipeDefinition
from vonk_forge_contracts.resolver import validate_recipe_models

RECIPES = {
    name: ROOT / "recipes" / filename
    for name, filename in {
        "nano": "nemotron-3-nano-30b-a3b-vllm-single.json",
        "omni": "nemotron-3-nano-omni-30b-a3b-vllm-single.json",
        "super": "nemotron-3-super-120b-a12b-vllm-single.json",
    }.items()
}
REVISIONS = {
    "nano": "6efb4a2a1c1fa277ce7b3df7a1416255011b1c99",
    "omni": "16993199e436da4ba75ddc410855f87e0d996ee6",
    "super": "ff433f5493e25d631c9f12b5d55c674229923d02",
}


def read(path: Path) -> dict[str, object]:
    return json_document(path.read_text(encoding="utf-8"))


def recipe_model(recipe: dict[str, Any], index: int = 0) -> dict[str, object]:
    return read(ROOT / "models" / (recipe["models"][index]["model"]["slug"] + ".json"))


def arguments(recipe: dict[str, Any]) -> dict[str, object]:
    return {item["name"]: item.get("value") for item in recipe["runtime"]["arguments"]}


class NemotronExecutableRecipeTests(unittest.TestCase):
    def test_each_profile_resolves_exact_model_snapshots(self) -> None:
        for name, path in RECIPES.items():
            with self.subTest(profile=name):
                recipe = RecipeDefinition.model_validate(read_recipe_document(path))
                validate_recipe_models(recipe, catalog_models())
                model = recipe_model(read_recipe_document(path))
                assert model["source"]["revision"] == REVISIONS[name]
                assert recipe.runtime.engine == "vllm"
                assert recipe.topology.node_count == 1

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

    def test_omni_is_explicitly_text_only(self) -> None:
        recipe = read_recipe_document(RECIPES["omni"])
        assert arguments(recipe)["language-model-only"]
        assert {"text", "text-only"} <= set(
            recipe_display(recipe["identity"]["slug"]).tags
        )
        assert recipe["interfaces"][0]["adapter"] == "openai"
        # The launch switches the checkpoint's inputs off: a recipe fact, in its API
        # document (the Model display records the omni checkpoint).
        served = recipe_api(recipe["identity"]["slug"]).api.input_modalities
        assert served.text
        assert (served.image, served.audio, served.video) == (False, False, False)

    def test_source_builds_are_offline_and_digest_pinned(self) -> None:
        tool = vars(catalog_index)
        for path in RECIPES.values():
            recipe = read_recipe_document(path)
            build = recipe["execution"]["build"]
            context = ROOT / build["context"]["path"]
            _archive, _, digest = tool["source_bundle"](context)
            assert build["network"]["hosts"] == []
            assert re.search(r"^[a-f0-9]{64}$", digest)
            dockerfile = (ROOT / build["dockerfile"]).read_text(encoding="utf-8")
            assert "pip install" not in dockerfile
            assert "apt-get" not in dockerfile


if __name__ == "__main__":
    unittest.main()

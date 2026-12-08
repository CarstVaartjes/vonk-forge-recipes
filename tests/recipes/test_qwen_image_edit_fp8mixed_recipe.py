from __future__ import annotations

import json
import unittest
from pathlib import Path
from typing import Any

from repo_root import ROOT

from recipe_tooling.qualification.recipe_source import read_recipe_document
from vonk_forge_contracts import document_sha256


def read(path: Path) -> dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def model_for(recipe: dict[str, Any]) -> dict[str, object]:
    slug = recipe["models"][0]["model"]["slug"]
    return read(ROOT / "models" / f"{slug}.json")


class QwenImageEditFP8MixedRecipeTests(unittest.TestCase):
    path = ROOT / "recipes/qwen-image-edit-2511-fp8mixed-comfyui-single.json"

    def test_exact_fp8mixed_model_and_selected_file(self) -> None:
        recipe = read_recipe_document(self.path)
        model = model_for(recipe)
        assert (
            model["source"]["revision"]  # pyright: ignore[reportIndexIssue]
            == "f68ace85e60b4a02a323e394253731947657b7d2"
        )
        assert model["format"]["quantization"] == "fp8mixed"  # pyright: ignore[reportIndexIssue]
        models: Any = recipe["models"]
        assert models[0]["id"] == "primary"
        assert len(models[0]["files"]) == 1
        assert recipe["interfaces"][0]["adapter"] == "image-job"
        assert recipe["runtime"]["engine"] == "comfyui"

    def test_comfy_workflow_is_pinned_and_offline(self) -> None:
        recipe = read_recipe_document(self.path)
        args = {
            item["name"]: item.get("value") for item in recipe["runtime"]["arguments"]
        }
        assert args["workflow"].endswith("qwen-image-edit-2511-fp8mixed.json")
        assert len(args["workflow-sha256"]) == 64

    def test_shared_comfyui_recipes_have_self_contained_model_selections(self) -> None:
        for path in sorted((ROOT / "recipes").glob("*-comfyui-single.json")):
            with self.subTest(recipe=path.name):
                recipe = read_recipe_document(path)
                assert recipe["runtime"]["engine"] == "comfyui"
                for selection in recipe["models"]:
                    model = read(ROOT / "models" / f"{selection['model']['slug']}.json")
                    canonical = document_sha256(model)
                    assert selection["model"]["content_sha256"] == canonical


if __name__ == "__main__":
    unittest.main()

from __future__ import annotations

import json
import unittest
from typing import Any

from repo_root import ROOT

from recipe_tooling.qualification.recipe_source import read_recipe_document
from vonk_forge_contracts import document_sha256


def load(path: str) -> dict[str, Any]:
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def digest(model: dict[str, Any]) -> str:
    return document_sha256(model)


class GlmModelInventoryTests(unittest.TestCase):
    def test_mia_catalog_does_not_offer_an_unused_readme_only_model_revision(
        self,
    ) -> None:
        recipe = read_recipe_document(
            ROOT / "recipes/glm-5-3-flash-exl3-dflash2-vllm-mia-triple.json"
        )
        primary = next(
            selection["model"]
            for selection in recipe["models"]
            if selection["id"] == "primary"
        )
        selected = load(f"models/{primary['slug']}.json")
        payload = {
            item["path"]: item["sha256"]
            for item in selected["files"]
            if item["roles"] != ["metadata"]
        }
        used = {
            selection["model"]["content_sha256"]
            for recipe_path in (ROOT / "recipes").glob("*.json")
            for selection in load(str(recipe_path.relative_to(ROOT)))["models"]
        }
        for path in (ROOT / "models").glob("*.json"):
            candidate = load(str(path.relative_to(ROOT)))
            if (
                candidate["identity"]["model"] != selected["identity"]["model"]
                or candidate["identity"]["slug"] == primary["slug"]
                or digest(candidate) in used
            ):
                continue
            other_payload = {
                item["path"]: item["sha256"]
                for item in candidate["files"]
                if item["roles"] != ["metadata"]
            }
            assert payload != other_payload, (
                f"{path.name} duplicates the recipe's model payload"
            )

    def test_exl3_serving_closure_does_not_prepare_an_unselected_drafter(self) -> None:
        # Wrong implementation: a target Model retains its historical drafter
        # dependency after each recipe selects a different drafter. Cache
        # preparation then resolves both and collides on shared metadata keys.
        models = {
            digest(document): document
            for path in (ROOT / "models").glob("*.json")
            for document in [load(str(path.relative_to(ROOT)))]
        }
        for path in (ROOT / "recipes").glob("glm-5-3-flash-exl3-dflash2*.json"):
            recipe = load(str(path.relative_to(ROOT)))
            selected = {item["model"]["content_sha256"] for item in recipe["models"]}
            closure = set()
            pending = list(selected)
            while pending:
                current = pending.pop()
                if current in closure:
                    continue
                closure.add(current)
                pending.extend(
                    item["content_sha256"] for item in models[current]["dependencies"]
                )
            assert closure == selected, (
                f"{path.name} prepares an unselected companion checkpoint"
            )


if __name__ == "__main__":
    unittest.main()

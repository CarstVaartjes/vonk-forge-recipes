from __future__ import annotations

import hashlib
import json
import unittest
from pathlib import Path
from typing import Any

from generated_catalog import GENERATED
from repo_root import ROOT

from recipe_tooling import catalog_index
from recipe_tooling.qualification.recipe_source import read_recipe_document

DOCKERFILES = (
    ROOT / "adapters/llm/laguna-vllm/Dockerfile",
    ROOT / "adapters/llm/laguna-s-vllm/Dockerfile",
)
RECIPE = ROOT / "recipes/laguna-xs-2-1-nvfp4-vllm-single.json"
S_RECIPE = ROOT / "recipes/laguna-s-2-1-nvfp4-vllm-single.json"


def load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def digest(document: dict[str, Any]) -> str:
    return hashlib.sha256(
        json.dumps(
            document, sort_keys=True, separators=(",", ":"), ensure_ascii=False
        ).encode()
    ).hexdigest()


class LagunaVllmAdapterRuntimeTests(unittest.TestCase):
    def test_adapter_oci_labels_and_cache_contract_are_immutable(self) -> None:
        for path in DOCKERFILES:
            source = path.read_text(encoding="utf-8")
            assert (
                'org.opencontainers.image.source="https://github.com/vllm-project/vllm"'
                in source
            )
            assert 'org.opencontainers.image.licenses="Apache-2.0"' in source
            assert "USER 10001:10001" in source
            assert "/outputs/cache" in source

    def test_model_selection_stays_outside_the_runtime_image(self) -> None:
        for path in (RECIPE, S_RECIPE):
            recipe = read_recipe_document(path)
            assert recipe["models"][0]["files"][0]["mount"]["target"] == "/models"
            assert recipe["models"][0]["model"]["content_sha256"]
            assert recipe["topology"]["node_count"] == 1

    def test_recipe_package_binds_the_source_bundle(self) -> None:
        tool = vars(catalog_index)
        for path in (RECIPE, S_RECIPE):
            recipe = read_recipe_document(path)
            context = recipe["execution"]["build"]["context"]
            archive, _, bundle_digest = tool["source_bundle"](ROOT / context["path"])
            assert bundle_digest
            assert archive
            index = load(GENERATED / "catalog-index.json")
            entry = next(
                item
                for item in index["recipes"]
                if item["source_path"] == f"recipes/{path.name}"
            )
            assert entry["package"]["recipe_content_sha256"] == digest(recipe)

    def test_runtime_is_offline_and_non_root(self) -> None:
        for path in (RECIPE, S_RECIPE):
            recipe = read_recipe_document(path)
            assert {item["name"] for item in recipe["runtime"]["environment"]} == {
                "HF_HUB_OFFLINE",
                "TRANSFORMERS_OFFLINE",
            }
            assert recipe["runtime"]["engine"] == "vllm"


if __name__ == "__main__":
    unittest.main()

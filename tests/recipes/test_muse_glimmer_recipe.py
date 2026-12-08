from __future__ import annotations

import hashlib
import json
import unittest
from pathlib import Path
from typing import Any

from documents import json_document
from generated_catalog import GENERATED
from repo_root import ROOT

from recipe_tooling.qualification.recipe_source import read_recipe_document
from vonk_forge_contracts import read_recipe


def load(path: Path) -> dict[str, Any]:
    return json_document(path.read_text(encoding="utf-8"))


def digest(document: dict[str, Any]) -> str:
    return hashlib.sha256(
        json.dumps(
            document, sort_keys=True, separators=(",", ":"), ensure_ascii=False
        ).encode()
    ).hexdigest()


class MuseGlimmerRecipeTests(unittest.TestCase):
    def test_offline_single_spark_multimodal_contract(self) -> None:
        recipe = read_recipe_document(
            ROOT / "recipes/muse-glimmer-30b-bf16-vllm-single.json"
        )
        arguments = {
            item["name"]: item["value"] for item in recipe["runtime"]["arguments"]
        }
        assert recipe["settings"]["context_tokens"]["value"] == 32768
        assert arguments["generation-config"] == "auto"
        assert json_document(arguments["limit-mm-per-prompt"]) == {
            "image": 4,
            "video": 0,
        }
        assert recipe["interfaces"][0]["adapter"] == "openai"
        assert recipe["topology"]["node_count"] == 1

    def test_runtime_and_package_are_immutable(self) -> None:
        dockerfile = (ROOT / "adapters/llm/muse-glimmer-vllm/Dockerfile").read_text()
        assert "@sha256:" in dockerfile
        assert "huggingface.co" not in dockerfile
        recipe = read_recipe_document(
            ROOT / "recipes/muse-glimmer-30b-bf16-vllm-single.json"
        )
        index = load(GENERATED / "catalog-index.json")
        entry = next(
            item
            for item in index["recipes"]
            if item["source_path"] == f"recipes/{recipe['identity']['slug']}.json"
        )
        assert entry["package"]["recipe_content_sha256"] == digest(recipe)

    def test_nvfp4_dflash_option_compiles_vllm_none_sentinel(self) -> None:

        recipe = read_recipe(
            read_recipe_document(
                ROOT / "recipes/muse-glimmer-30b-nvfp4-vllm-mia-single.json"
            )
        )
        default = recipe.with_option_choices({})
        default_value = next(
            item.value
            for item in default.runtime.arguments
            if item.name == "speculative-config"
        )
        assert json_document(str(default_value)) == {
            "method": "dflash",
            "model": "/models/drafter",
            "num_speculative_tokens": 16,
        }
        default_kv = next(
            item.value
            for item in default.runtime.arguments
            if item.name == "kv-cache-dtype"
        )
        assert default_kv == "fp8_e4m3"

        auto_kv = recipe.with_option_choices({"kv-cache": "auto"})
        assert (
            next(
                item.value
                for item in auto_kv.runtime.arguments
                if item.name == "kv-cache-dtype"
            )
            == "auto"
        )
        assert json_document(
            str(
                next(
                    item.value
                    for item in auto_kv.runtime.arguments
                    if item.name == "speculative-config"
                )
            )
        ) == {
            "method": "dflash",
            "model": "/models/drafter",
            "num_speculative_tokens": 16,
        }

        disabled = recipe.with_option_choices({"speculative-decoding": "off"})
        disabled_value = next(
            item.value
            for item in disabled.runtime.arguments
            if item.name == "speculative-config"
        )
        assert disabled_value == "None"
        assert (
            next(
                item.value
                for item in disabled.runtime.arguments
                if item.name == "kv-cache-dtype"
            )
            == "fp8_e4m3"
        )

        both = recipe.with_option_choices(
            {"speculative-decoding": "off", "kv-cache": "auto"}
        )
        args = {item.name: item.value for item in both.runtime.arguments}
        assert args["speculative-config"] == "None"
        assert args["kv-cache-dtype"] == "auto"


if __name__ == "__main__":
    unittest.main()

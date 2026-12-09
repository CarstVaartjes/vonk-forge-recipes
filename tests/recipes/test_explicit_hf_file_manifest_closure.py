from __future__ import annotations

import unittest

from catalog_documents import model_digest
from repo_root import ROOT

from vonk_forge_contracts import ModelDefinition, RecipeDefinition


class ExplicitHuggingFaceManifestTests(unittest.TestCase):
    def test_triposg_binds_bria_config_and_weights_with_license_gate(self) -> None:
        recipe = RecipeDefinition.model_validate_json(
            (ROOT / "recipes/triposg-pytorch-single.json").read_text(encoding="utf-8")
        )
        triposg = ModelDefinition.model_validate_json(
            (ROOT / "models/triposg.json").read_text(encoding="utf-8")
        )
        bria = ModelDefinition.model_validate_json(
            (ROOT / "models/bria-rmbg-1-4.json").read_text(encoding="utf-8")
        )
        selections = {item.id: item for item in recipe.models}
        assert set(selections) == {"primary", "background-removal"}
        bria_selection = selections["background-removal"]
        assert bria_selection.model.content_sha256 == model_digest("bria-rmbg-1-4")
        assert bria_selection.model.content_sha256 == next(
            dependency.content_sha256
            for dependency in triposg.dependencies
            if dependency.slug == bria.identity.slug
        )
        by_id = {item.id: item for item in bria.files}
        selected_paths = {by_id[item.file_id].path for item in bria_selection.files}
        assert selected_paths == {"config.json", "model.safetensors"}
        assert all(
            item.mount.target == "/models/rmbg" and item.roles == ["entrypoint"]
            for item in bria_selection.files
        )
        assert not bria.requires_token


if __name__ == "__main__":
    unittest.main()

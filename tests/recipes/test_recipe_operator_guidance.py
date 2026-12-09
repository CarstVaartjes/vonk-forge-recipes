from __future__ import annotations

import unittest
from typing import Any

from documents import recipe_display

from recipe_tooling.qualification.documents import recipe_document


def _recipe(slug: str) -> dict[str, Any]:
    return recipe_document(slug)


def _slot(recipe: dict[str, Any], direction: str, slot_id: str) -> dict[str, Any]:
    interface = recipe["interfaces"][0]
    return next(slot for slot in interface[direction]["slots"] if slot["id"] == slot_id)


class RecipeOperatorGuidanceTests(unittest.TestCase):
    def test_step1x_geometry_links_only_the_bounded_texture_stage(self) -> None:
        texture = _recipe("step1x-3d-texture-pytorch-single")
        texture_mesh = _slot(texture, "input", "mesh")
        assert texture_mesh["max_file_bytes"] == 240 * 1024 * 1024
        assert (
            "accepts-step1x-geometry"
            in recipe_display(texture["identity"]["slug"]).tags
        )

        for slug in (
            "step1x-3d-geometry-pytorch-single",
            "step1x-3d-label-geometry-pytorch-single",
        ):
            with self.subTest(slug=slug):
                geometry = _recipe(slug)
                geometry_mesh = _slot(geometry, "output", "mesh")
                assert geometry_mesh["media_types"] == texture_mesh["media_types"]
                assert geometry_mesh["extensions"] == texture_mesh["extensions"]
                assert (
                    "next-step-texture"
                    in recipe_display(geometry["identity"]["slug"]).tags
                )


if __name__ == "__main__":
    unittest.main()

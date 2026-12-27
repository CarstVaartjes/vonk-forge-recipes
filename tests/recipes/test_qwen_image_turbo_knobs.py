"""Contract assertions for Qwen Image 2.1 Turbo size and seed knobs."""

from __future__ import annotations

from recipe_tooling.qualification.documents import recipe as load_recipe
from recipe_tooling.qualification.documents import recipe_api as load_recipe_api
from vonk_forge_contracts import ImageGenerationApi
from vonk_forge_contracts.api import ApiJobSizeWidthHeight
from vonk_forge_contracts.recipe import RecipeJobSettings


def test_qwen_image_turbo_binds_width_height_seed_and_api_facts() -> None:
    recipe = load_recipe("qwen-image-2-1-turbo-diffusers-single")
    api = load_recipe_api("qwen-image-2-1-turbo-diffusers-single")
    assert api is not None
    assert isinstance(recipe.settings, RecipeJobSettings)
    assert recipe.settings.knobs["width"].value == 1024
    assert recipe.settings.knobs["height"].value == 1024
    assert recipe.settings.knobs["seed"].value == 0
    assert recipe.settings.knobs["width"].step == 32
    assert recipe.settings.knobs["height"].step == 32
    args = {arg.name: arg.setting for arg in recipe.runtime.arguments}
    assert args["width"] == "width"
    assert args["height"] == "height"
    assert args["seed"] == "seed"
    assert isinstance(api.api, ImageGenerationApi)
    assert api.api.seed_knob == "seed"
    assert api.api.image_slot is None
    assert isinstance(api.api.size, ApiJobSizeWidthHeight)
    assert api.api.size.width_knob == "width"
    assert api.api.size.height_knob == "height"

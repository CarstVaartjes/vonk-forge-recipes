"""A change may not leave a recipe passing a Model revision it does not bind."""

from __future__ import annotations

from recipe_tooling.checks import model_revision_env
from recipe_tooling.qualification.documents import recipe
from vonk_forge_contracts import RecipeDefinition

SHIPPED = "deepseek-v4-1-flash-1214-mia-tensorfold-single"


def document(
    value: str, model: str, name: str = "VONK_MODEL_REVISION"
) -> RecipeDefinition:
    definition = recipe(SHIPPED).model_copy(deep=True)
    (variable,) = [
        v for v in definition.runtime.environment if v.name == "VONK_MODEL_REVISION"
    ]
    variable.name, variable.value = name, value
    definition.models[0].model.slug = model
    return definition


def test_only_a_mismatch_the_change_introduces_fails() -> None:
    bound = {"b" * 40}
    old = document("a" * 40, "model-old")
    stale = document("a" * 40, "model-new")
    assert model_revision_env.problem(None, stale, bound)  # an added recipe
    assert model_revision_env.problem(old, stale, bound)  # its Model moved
    as_it_was = document("a" * 40, "model-new")
    assert model_revision_env.problem(as_it_was, stale, bound) is None
    overlay = document("a" * 40, "model-new", "VONK_OVERLAY_REVISION")
    assert model_revision_env.problem(None, overlay, bound)
    moved = document("b" * 40, "model-new")
    assert model_revision_env.problem(old, moved, bound) is None

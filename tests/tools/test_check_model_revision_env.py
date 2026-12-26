"""A change may not leave a recipe passing a Model revision it does not bind."""

from __future__ import annotations

from typing import Any

from recipe_tooling.checks import model_revision_env


def document(value: str, model: str) -> dict[str, Any]:
    return {
        "models": [{"model": {"slug": model}}],
        "runtime": {"environment": [{"name": "VONK_MODEL_REVISION", "value": value}]},
    }


def test_only_a_mismatch_the_change_introduces_fails() -> None:
    bound = {"b" * 40}
    old = document("a" * 40, "model-old")
    stale = document("a" * 40, "model-new")
    assert model_revision_env.problem(None, stale, bound)  # an added recipe
    assert model_revision_env.problem(old, stale, bound)  # its Model moved
    assert model_revision_env.problem(stale, dict(stale), bound) is None  # as it was
    moved = document("b" * 40, "model-new")
    assert model_revision_env.problem(old, moved, bound) is None

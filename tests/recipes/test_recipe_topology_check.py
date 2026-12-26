"""An existing recipe may not change its Spark count; that needs a new recipe id."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from recipe_tooling.checks import recipe_topology as topology


def _recipe(slug: str, nodes: int) -> str:
    return json.dumps(
        {
            "identity": {"publisher": "vonk-forge", "slug": slug},
            "topology": {"name": "t", "node_count": nodes},
        }
    )


BASE = {("vonk-forge", "glm-single"): 1}


@pytest.fixture
def recipes(tmp_path: Path) -> Path:
    directory = tmp_path / "recipes"
    directory.mkdir()
    return directory


# The file name plays no part: a renamed file still holds the same recipe.
@pytest.mark.parametrize("name", ["glm-single.json", "glm-renamed.json"])
def test_rejects_a_changed_spark_count(recipes: Path, name: str) -> None:
    (recipes / name).write_text(_recipe("glm-single", 2))
    (problem,) = topology.violations(recipes.parent, BASE)
    assert problem.startswith(f"recipes/{name}:")


def test_accepts_the_same_count_and_a_new_recipe_with_another(recipes: Path) -> None:
    (recipes / "glm-single.json").write_text(_recipe("glm-single", 1))
    (recipes / "glm-dual.json").write_text(_recipe("glm-dual", 2))
    assert topology.violations(recipes.parent, BASE) == []


def test_an_unreadable_base_fails_closed(
    recipes: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def unreadable(root: Path, base: str) -> dict[tuple[str, str], int]:
        raise topology.TopologyCheckError(base)

    monkeypatch.setattr(topology, "base_recipes", unreadable)
    assert topology.main(["--root", str(recipes.parent)]) == 2

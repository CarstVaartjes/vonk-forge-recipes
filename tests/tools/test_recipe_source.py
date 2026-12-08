"""A ``file_selection`` rule expands to exactly the explicit list it replaces."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from recipe_tooling.qualification.recipe_source import (
    authored_recipe,
    expand_recipe,
    published_unchanged,
)

MODEL: dict[str, Any] = {
    "identity": {"publisher": "acme", "slug": "m"},
    "files": [{"id": "config-a"}, {"id": "weights-" + "a" * 60}, {"id": "config-b"}],
}


def model_of(slug: str) -> dict[str, Any]:
    assert slug == "m"
    return MODEL


def selection(**fields: object) -> dict[str, Any]:
    return {
        "id": "primary",
        "model": {"publisher": "acme", "slug": "m", "content_sha256": "0" * 64},
        **fields,
    }


RULE = {
    "include": "*",
    "id_prefix": "primary-",
    "mount": {"target": "/models"},
    "roles": ["entrypoint"],
}


def test_a_rule_selects_every_model_file_in_order_with_cut_ids() -> None:
    published = expand_recipe({"models": [selection(file_selection=RULE)]}, model_of)

    files = published["models"][0]["files"]
    assert [f["file_id"] for f in files] == [f["id"] for f in MODEL["files"]]
    assert files[0] == {
        "file_id": "config-a",
        "id": "primary-config-a",
        "mount": {"target": "/models"},
        "roles": ["entrypoint"],
    }
    assert files[1]["id"] == ("primary-weights-" + "a" * 60)[:64]
    assert "file_selection" not in published["models"][0]


def test_authoring_round_trips_and_keeps_lists_no_rule_reproduces() -> None:
    ruled = expand_recipe({"models": [selection(file_selection=RULE)]}, model_of)
    subset = selection(files=ruled["models"][0]["files"][:2])
    published = {"models": [ruled["models"][0], subset]}

    authored = authored_recipe(published, model_of)

    assert authored["models"][0]["file_selection"] == RULE
    assert authored["models"][1] == subset
    assert expand_recipe(authored, model_of) == published


@pytest.mark.parametrize(
    "fields",
    [
        {"file_selection": RULE, "files": []},
        {"file_selection": {**RULE, "id_prefix": "x" * 57}},  # config-a/-b cut alike
        {"file_selection": {**RULE, "include": "*.json"}},
    ],
)
def test_an_ambiguous_or_unknown_rule_is_refused(fields: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        expand_recipe({"models": [selection(**fields)]}, model_of)


def test_an_authoring_only_rewrite_publishes_what_the_list_published(
    tmp_path: Path,
) -> None:
    (tmp_path / "models").mkdir()
    (tmp_path / "models/m.json").write_text(json.dumps(MODEL))
    (tmp_path / "recipes").mkdir()
    path = tmp_path / "recipes/r.json"
    path.write_text(json.dumps({"models": [selection(file_selection=RULE)]}))
    listed = expand_recipe({"models": [selection(file_selection=RULE)]}, model_of)

    assert published_unchanged(path, json.dumps(listed))
    listed["models"][0]["files"].pop()
    assert not published_unchanged(path, json.dumps(listed))

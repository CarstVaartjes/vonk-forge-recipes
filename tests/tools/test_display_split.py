"""Display text lives in its own files, so a document digest covers execution only."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import pytest
from documents import model, model_display, recipe, recipe_display
from repo_root import ROOT

from recipe_tooling import catalog_index
from recipe_tooling.library_checks import (
    validate_library,
)
from vonk_forge_contracts import (
    CapabilityName,
    ModelDefinition,
    ModelDisplay,
    RecipeDefinition,
    RecipeDisplay,
    document_sha256,
    published_json,
)
from vonk_forge_contracts.resolver import (
    ContractResolutionError,
)

TOOL = vars(catalog_index)
PROVEN = json.loads((ROOT / "tests/fixtures/proven-recipe-bytes.json").read_text())


def _library() -> tuple[
    list[RecipeDefinition],
    list[ModelDefinition],
    dict[str, RecipeDisplay],
    dict[str, ModelDisplay],
]:
    recipes = sorted((ROOT / "recipes").glob("*.json"))
    models = sorted((ROOT / "models").glob("*.json"))
    return (
        [recipe(path.stem) for path in recipes],
        [model(path.stem) for path in models],
        {path.stem: recipe_display(path.stem) for path in recipes},
        {path.stem: model_display(path.stem) for path in models},
    )


def test_a_document_refuses_a_display_field_written_back_into_it() -> None:
    recipe_document: dict[str, Any] = published_json(recipe("d3-flash-vllm-single"))
    model_document: dict[str, Any] = published_json(
        model("deepseek-v4-1-flash-dba1be0a")
    )
    with pytest.raises(ValueError, match="Extra inputs are not permitted"):
        RecipeDefinition.model_validate({**recipe_document, "metadata": {"title": "x"}})
    with pytest.raises(ValueError, match="Extra inputs are not permitted"):
        ModelDefinition.model_validate({**model_document, "metadata": {"tags": []}})
    family = {"publisher": "deepseek-ai", "slug": "deepseek"}
    identity = {**model_document["identity"], "family": family}
    with pytest.raises(ValueError, match="Extra inputs are not permitted"):
        ModelDefinition.model_validate({**model_document, "identity": identity})


def test_the_library_has_exactly_one_display_per_document() -> None:
    validate_library(*_library())


def test_a_missing_display_is_refused() -> None:
    recipes, models, recipe_displays, model_displays = _library()
    victim = recipes[0].identity.slug
    del recipe_displays[victim]
    with pytest.raises(
        ContractResolutionError, match=f"recipe has no display.*{victim}"
    ):
        validate_library(recipes, models, recipe_displays, model_displays)
    recipes, models, recipe_displays, model_displays = _library()
    victim = models[0].identity.slug
    del model_displays[victim]
    with pytest.raises(
        ContractResolutionError, match=f"model has no display.*{victim}"
    ):
        validate_library(recipes, models, recipe_displays, model_displays)


def test_an_orphan_display_is_refused() -> None:
    recipes, models, recipe_displays, model_displays = _library()
    orphan = recipe_displays[recipes[0].identity.slug]
    gone = [r for r in recipes if r.identity.slug != orphan.identity.slug]
    with pytest.raises(ContractResolutionError, match="recipe display has no document"):
        validate_library(gone, models, recipe_displays, model_displays)


def test_a_duplicate_display_is_refused() -> None:
    recipes, models, recipe_displays, model_displays = _library()
    first, second = recipes[0].identity.slug, recipes[1].identity.slug
    recipe_displays[second] = recipe_displays[first]
    with pytest.raises(ContractResolutionError):
        validate_library(recipes, models, recipe_displays, model_displays)


def test_a_display_must_name_its_own_document() -> None:
    recipes, models, recipe_displays, model_displays = _library()
    first, second = recipes[0].identity.slug, recipes[1].identity.slug
    recipe_displays[first], recipe_displays[second] = (
        recipe_displays[second],
        recipe_displays[first],
    )
    with pytest.raises(ContractResolutionError, match="differs from its document"):
        validate_library(recipes, models, recipe_displays, model_displays)


def test_editing_a_proven_recipes_displays_changes_no_identity_or_status(
    tmp_path: Path,
    built_catalog: tuple[dict[str, Any], Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A proven recipe's display and its Model's licence and capabilities
    are display: correcting them re-runs nothing.

    One build of a library that holds only that recipe (with every Model), whose
    only difference is those two display files; its row must equal the session
    build's row of the same recipe.
    """

    key = next(iter(sorted(PROVEN)))
    slug = key.split("/", 1)[1]
    model_slug = recipe(slug).models[0].model.slug
    tree = tmp_path / "tree"
    tree.mkdir()
    one_recipe = {"recipes", "display", "api"}
    for entry in ROOT.iterdir():
        if entry.name not in {".git", *one_recipe}:
            (tree / entry.name).symlink_to(entry)
    shutil.copytree(ROOT / "display", tree / "display")
    for directory in ("recipes", "display/recipes", "api/recipes"):
        (tree / directory).mkdir(parents=True, exist_ok=True)
        for path in (tree / directory).glob("*.json"):
            path.unlink()
        source = ROOT / directory / f"{slug}.json"
        if source.is_file():
            shutil.copyfile(source, tree / directory / f"{slug}.json")
    edited_display = recipe_display(slug).model_copy(
        update={
            "title": "A completely different title",
            "description": "A completely different description.",
            "tags": ["edited"],
        }
    )
    (tree / "display/recipes" / f"{slug}.json").write_text(
        json.dumps(published_json(edited_display), indent=2, sort_keys=True) + "\n"
    )
    facts = model_display(model_slug)
    edited_facts = facts.model_copy(
        update={
            "capabilities": [
                *facts.capabilities,
                next(c for c in CapabilityName if c not in facts.capabilities),
            ],
            "license": facts.license.model_copy(update={"spdx": "LicenseRef-edited"}),
        }
    )
    (tree / "display/models" / f"{model_slug}.json").write_text(
        json.dumps(published_json(edited_facts), indent=2, sort_keys=True) + "\n"
    )
    monkeypatch.setitem(TOOL["build"].__globals__, "ROOT", tree)
    # The build runs the memory gate on every recipe; it raises when it is not silent.
    edited = TOOL["build"](
        package_dir=tmp_path / "packages",
        source_commit="b" * 40,
        source_date_epoch=1788260440,
    )
    original, _ = built_catalog
    # The supplied provenance is recorded as given, and reaches no package below.
    assert (edited["source_commit"], edited["updated_at"]) == (
        "b" * 40,
        "2026-09-01T11:00:40Z",
    )

    def projection(catalog: dict[str, Any]) -> list[tuple[object, ...]]:
        return [
            (
                row["source_path"],
                row["content_sha256"],
                row["source_bundle_sha256"],
                row["document"],
                row["package"],
                row["qualification"],
            )
            for row in catalog["recipes"]
            if row["document"]["identity"]["slug"] == slug
        ] + [
            (row["source_path"], row["content_sha256"], row["document"])
            for row in catalog["catalog_entities"]
        ]

    assert len(edited["recipes"]) == 1
    assert projection(edited) == projection(original)
    shown = {
        row["document"]["identity"]["slug"]: row["display"] for row in edited["recipes"]
    }
    assert shown[slug]["title"] == "A completely different title"
    assert (
        shown[slug]
        != {
            row["document"]["identity"]["slug"]: row["display"]
            for row in original["recipes"]
        }[slug]
    )
    assert document_sha256(published_json(recipe(slug))) == next(
        row["content_sha256"]
        for row in edited["recipes"]
        if row["document"]["identity"]["slug"] == slug
    )
    shown_models = {
        e["document"]["identity"]["slug"]: e["display"]
        for e in edited["catalog_entities"]
    }
    assert shown_models[model_slug]["license"]["spdx"] == "LicenseRef-edited"

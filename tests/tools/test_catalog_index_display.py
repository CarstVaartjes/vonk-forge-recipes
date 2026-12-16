"""The catalog index carries each document's display, read from its display file."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from documents import model_document, recipe_document
from generated_catalog import generated_root

from vonk_forge_contracts import (
    ModelDefinition,
    ModelDisplay,
    RecipeDefinition,
    RecipeDisplay,
    document_sha256,
    require_display_of,
)


def _index() -> dict[str, Any]:
    return json.loads(
        (generated_root() / "catalog-index.json").read_text(encoding="utf-8")
    )


def test_every_recipe_entry_carries_its_display() -> None:
    entries = _index()["recipes"]
    assert entries
    for entry in entries:
        require_display_of(
            RecipeDisplay.model_validate(entry["display"]),
            RecipeDefinition.model_validate(entry["document"]).identity,
        )


def test_every_catalog_entity_carries_its_display() -> None:
    entries = _index()["catalog_entities"]
    assert entries
    for entry in entries:
        require_display_of(
            ModelDisplay.model_validate(entry["display"]),
            ModelDefinition.model_validate(entry["document"]).identity,
        )


def test_every_entry_embeds_its_document_as_authored() -> None:
    """The index carries each document as published (a recipe's rules expanded), hashed so."""

    entries = _index()["recipes"] + _index()["catalog_entities"]
    assert entries
    for entry in entries:
        source = Path(entry["source_path"])
        original = (
            recipe_document(source.stem)
            if source.parent.name == "recipes"
            else model_document(source.stem)
        )
        assert entry["document"] == original, entry["source_path"]
        assert entry["content_sha256"] == document_sha256(original), entry[
            "source_path"
        ]

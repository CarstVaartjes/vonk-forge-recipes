"""Tests get documents, displays and API facts through the repository accessor."""

from __future__ import annotations

import copy
import json
from functools import cache
from pathlib import Path
from typing import Any

from repo_root import ROOT

from recipe_tooling.qualification.documents import (
    has_recipe_api,
    model,
    model_display,
    recipe,
    recipe_api,
    recipe_display,
    recipe_document,
)
from vonk_forge_contracts import RecipeDefinition

__all__ = [
    "has_recipe_api",
    "json_document",
    "model",
    "model_display",
    "model_document",
    "recipe",
    "recipe_api",
    "recipe_display",
    "recipe_document",
    "repository_bytes",
    "shipped_recipes",
    "tensorfold_document",
]


def json_document(raw: str | bytes) -> Any:
    """A document (or a JSON-valued argument) parsed from text a tool produced."""
    return json.loads(raw)


def model_document(slug: str, root: Path = ROOT) -> dict[str, Any]:
    """The authored Model document as written, like ``recipe_document``."""
    return json.loads((root / "models" / f"{slug}.json").read_text(encoding="utf-8"))


def tensorfold_document(nodes: int, *, slug: str, context: str) -> dict[str, Any]:
    """A real TensorFold recipe on ``nodes`` (1 or 2) Sparks as ``slug``, built from ``context``."""
    size = {1: "single", 2: "dual"}[nodes]
    document = copy.deepcopy(
        recipe_document(f"deepseek-v4-1-flash-1214-mia-tensorfold-{size}")
    )
    document["identity"]["slug"] = slug
    document["execution"]["build"]["context"]["path"] = context
    return document


def repository_bytes(path: str | Path, root: Path = ROOT) -> bytes:
    """The bytes of one repository file, for comparing with what a package carries."""
    return (root / path).read_bytes()


@cache
def shipped_recipes() -> dict[str, RecipeDefinition]:
    """Every recipe in the repository by slug, parsed once per test process."""
    return {
        path.stem: recipe(path.stem)
        for path in sorted((ROOT / "recipes").glob("*.json"))
    }

"""The one place tools and tests get a Recipe, a Model and their display.

Documents are execution data (``recipes/<slug>.json``, ``models/<slug>.json``); a
Recipe is always returned published, its ``file_selection`` rules expanded
(``recipe_tooling.qualification.recipe_source``).
Display is what a person reads about them (``display/recipes/<slug>.json``,
``display/models/<slug>.json``, the catalog hierarchy in
``display/families/<slug>.json``, and what each engine and creator is in
``display/engines/<engine>.json`` / ``display/creators/<slug>.json``); a display
edit never changes a document digest.
Callers never read display fields off a document. A recipe's API facts
(``api/recipes/<slug>.json``) are a third optional sibling, read the same way.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from recipe_tooling.paths import REPO_ROOT
from recipe_tooling.qualification.recipe_source import read_recipe_document
from vonk_forge_contracts import (
    CreatorDisplay,
    EngineDisplay,
    FamilyDisplay,
    ModelDefinition,
    ModelDisplay,
    RecipeApi,
    RecipeDefinition,
    RecipeDisplay,
    document_sha256,
)

ROOT = REPO_ROOT


def recipe(slug: str, root: Path = ROOT) -> RecipeDefinition:
    return RecipeDefinition.model_validate(recipe_document(slug, root))


def recipe_digest(slug: str, root: Path = ROOT) -> str:
    """The digest of the published document, as qualification evidence records it."""
    return document_sha256(recipe_document(slug, root))


def recipe_document(slug: str, root: Path = ROOT) -> dict[str, Any]:
    """The published recipe document (``file_selection`` rules expanded), for callers
    that bind a digest to it."""
    return read_recipe_document(root / "recipes" / f"{slug}.json")


def recipe_key_digest(slug: str, root: Path = ROOT) -> tuple[str, str]:
    """The authored recipe's ``publisher/slug`` and document digest, from one read.

    Not validated: the sweep only compares this digest with the one the catalog
    serves, and the library publish validated the same document.
    """
    document = recipe_document(slug, root)
    identity = document["identity"]
    return f"{identity['publisher']}/{identity['slug']}", document_sha256(document)


def model(slug: str, root: Path = ROOT) -> ModelDefinition:
    path = root / "models" / f"{slug}.json"
    return ModelDefinition.model_validate(json.loads(path.read_text(encoding="utf-8")))


def recipe_display(slug: str, root: Path = ROOT) -> RecipeDisplay:
    path = root / "display" / "recipes" / f"{slug}.json"
    display = RecipeDisplay.model_validate(json.loads(path.read_text(encoding="utf-8")))
    if display.identity.slug != slug:
        raise ValueError(f"{path.name} describes {display.identity.slug}")
    return display


def model_display(slug: str, root: Path = ROOT) -> ModelDisplay:
    path = root / "display" / "models" / f"{slug}.json"
    display = ModelDisplay.model_validate(json.loads(path.read_text(encoding="utf-8")))
    if display.identity.slug != slug:
        raise ValueError(f"{path.name} describes {display.identity.slug}")
    return display


def families(root: Path = ROOT) -> dict[str, FamilyDisplay]:
    """Every Family display, keyed by its file name stem (its slug)."""

    return _displays(root, "families", FamilyDisplay)


def engines(root: Path = ROOT) -> dict[str, EngineDisplay]:
    """Every engine display, keyed by its slug (the ``runtime.engine`` word)."""

    return _displays(root, "engines", EngineDisplay)


def creators(root: Path = ROOT) -> dict[str, CreatorDisplay]:
    """Every creator display, keyed by its slug."""

    return _displays(root, "creators", CreatorDisplay)


def _displays[D: (FamilyDisplay, EngineDisplay, CreatorDisplay)](
    root: Path, directory: str, contract: type[D]
) -> dict[str, D]:
    found: dict[str, D] = {}
    for path in sorted((root / "display" / directory).glob("*.json")):
        display = contract.model_validate(json.loads(path.read_text(encoding="utf-8")))
        if display.slug != path.stem:
            raise ValueError(
                f"display/{directory}/{path.name} describes {display.slug}"
            )
        found[path.stem] = display
    return found


def has_recipe_api(slug: str, root: Path = ROOT) -> bool:
    return (root / "api" / "recipes" / f"{slug}.json").is_file()


def recipe_api(slug: str, root: Path = ROOT) -> RecipeApi:
    path = root / "api" / "recipes" / f"{slug}.json"
    api = RecipeApi.model_validate(json.loads(path.read_text(encoding="utf-8")))
    if api.identity.slug != slug:
        raise ValueError(f"{path.name} describes {api.identity.slug}")
    return api

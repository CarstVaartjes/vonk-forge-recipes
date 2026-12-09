"""Keep a recipe off a Model revision it cannot run.

``policy/model-revision-holds.json`` names recipes that must not move their Model to one
specific revision (it does not run on the recipe's Sparks), with the reason and an
upstream link::

    {"<recipe id>": {"model": {"repository": "<owner>/<name>"},
                     "declined": "<40 hex>", "reason": "why", "upstream": "https://..."}}

The recipe must use a Model from that Hugging Face repository, at any revision but the
declined one. ``tools/recipes-cli refresh-upstream`` does not propose the declined revision; a newer
one is assessed as usual (and may move the recipe), so a hold never outlives the
upstream state it was written for. Moving to the declined revision means removing the
hold in the same change.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, RootModel, ValidationError

from recipe_tooling.paths import REPO_ROOT
from recipe_tooling.qualification.recipe_source import read_recipe_document

ROOT = REPO_ROOT
HOLDS = "policy/model-revision-holds.json"
HUB = "https://huggingface.co/"


class HeldModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    repository: str = Field(pattern=r"^[^/\s]+/[^/\s]+$")


class ModelRevisionHold(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    model: HeldModel
    declined: str = Field(pattern=r"^[0-9a-f]{40}$")
    reason: str = Field(min_length=1)
    upstream: str = Field(pattern=r"^https://\S+$")


class ModelRevisionHolds(RootModel[dict[str, ModelRevisionHold]]):
    pass


def holds(root: Path) -> dict[str, ModelRevisionHold]:
    """The declared holds by recipe id; none when the file is absent."""
    path = root / HOLDS
    if not path.is_file():
        return {}
    return ModelRevisionHolds.model_validate_json(path.read_bytes()).root


def declines(hold: ModelRevisionHold | None, repository: str, revision: str) -> bool:
    """Whether this hold declines moving ``repository`` to ``revision``."""
    return (
        hold is not None
        and hold.model.repository.lower() == repository.lower()
        and hold.declined == revision
    )


def describe(hold: ModelRevisionHold) -> str:
    return (
        f"{hold.model.repository} `{hold.declined[:12]}` is declined: {hold.reason} "
        f"({hold.upstream})"
    )


def problems(root: Path) -> list[str]:
    try:
        declared = holds(root)
    except ValidationError as error:
        return [f"{HOLDS}: {error}"]
    found: list[str] = []
    for recipe_id, hold in declared.items():
        where = f"{HOLDS} {recipe_id}"
        path = root / "recipes" / f"{recipe_id}.json"
        if not path.is_file():
            found.append(f"{where}: no recipe {path.name}; remove the hold")
            continue
        recipe = read_recipe_document(path)
        pinned: list[str] = []
        for reference in recipe["models"]:
            model_path = root / "models" / f"{reference['model']['slug']}.json"
            source = json.loads(model_path.read_text(encoding="utf-8"))["source"]
            if source["repository"].lower() == (HUB + hold.model.repository).lower():
                pinned.append(source["revision"])
        if not pinned:
            found.append(
                f"{where}: the recipe uses no Model from {hold.model.repository}; "
                "remove the hold"
            )
        elif hold.declined in pinned:
            found.append(
                f"{where}: the recipe's Model is at the declined revision, but "
                f"{describe(hold)}. Keep another revision, or remove the hold in the "
                "same change."
            )
    return found


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    arguments = parser.parse_args(argv)
    found = problems(arguments.root)
    for problem in found:
        print(problem, file=sys.stderr)
    if found:
        return 1
    print("No recipe uses a Model revision its hold declines.")
    return 0

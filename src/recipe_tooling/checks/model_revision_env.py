"""Fail when a change makes a recipe pass a Model revision it does not bind.

A launcher takes a ``*_REVISION`` environment variable (``VONK_MODEL_REVISION``, an
overlay's) as the identity of weights it loads (it names caches and converted packs
after it), so each value must be the ``source.revision`` of one of the Models the recipe
selects.

Judged against ``--base``: a new recipe, a changed value, or a changed Model selection.
A recipe that already passed another revision stays as it is until one of those change,
because correcting the value moves its digest and a proven recipe is never changed
pre-emptively. ``tools/recipes-cli refresh-upstream`` moves such a value with its Model.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from recipe_tooling.added_lines import merge_base
from recipe_tooling.checks.concurrency_binding import (
    base_recipe,
    changed_recipes,
)
from recipe_tooling.paths import REPO_ROOT
from recipe_tooling.qualification.documents import model, recipe
from vonk_forge_contracts import RecipeDefinition

ROOT = REPO_ROOT
#: Every environment variable so named passes the revision of a selected Model.
REVISION_SUFFIX = "_REVISION"


def declared(definition: RecipeDefinition) -> tuple[dict[str, str], frozenset[str]]:
    """The revisions a recipe passes, by variable name, and the Models it selects."""
    values = {
        variable.name: str(variable.value)
        for variable in definition.runtime.environment
        if variable.name.endswith(REVISION_SUFFIX)
    }
    return values, frozenset(entry.model.slug for entry in definition.models)


def problem(
    before: RecipeDefinition | None, after: RecipeDefinition, revisions: set[str]
) -> str | None:
    """Why the change leaves the recipe passing a revision it does not bind."""
    values, models = declared(after)
    old_values, old_models = ({}, None) if before is None else declared(before)
    wrong = [
        f"{name} is {value}"
        for name, value in sorted(values.items())
        if value not in revisions
        and (models != old_models or old_values.get(name) != value)
    ]
    if not wrong:
        return None
    return (
        f"{', '.join(wrong)}, but the recipe's Models are at "
        f"{', '.join(sorted(revisions))}"
    )


def problems(root: Path, base: str) -> list[str]:
    commit = merge_base(root, base)
    found: list[str] = []
    for old, slug in changed_recipes(root, base):
        # None for an added recipe, and for one whose Models are gone at the head.
        before = None if old is None else base_recipe(root, commit, old)
        after = recipe(slug, root)
        # A release-asset source has no revision.
        revisions = {
            revision
            for entry in after.models
            if (
                revision := getattr(
                    model(entry.model.slug, root).source, "revision", None
                )
            )
        }
        if why := problem(before, after, revisions):
            found.append(f"recipes/{slug}.json: {why}")
    return found


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--base", default="origin/main")
    arguments = parser.parse_args(argv)
    found = problems(ROOT, arguments.base)
    for line in found:
        print(line, file=sys.stderr)
    return 1 if found else 0

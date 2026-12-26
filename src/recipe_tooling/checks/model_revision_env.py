"""Fail when a change makes a recipe pass a Model revision it does not bind.

A launcher takes ``VONK_MODEL_REVISION`` as the identity of the weights it loads (it
names caches after it), so the value must be the ``source.revision`` of one of the
Models the recipe selects.

Judged against ``--base``: a new recipe, a changed value, or a changed Model selection.
A recipe that already passed another revision stays as it is until one of those change,
because correcting the value moves its digest and a proven recipe is never changed
pre-emptively. ``tools/recipes-cli refresh-upstream`` moves the value with its Model.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from recipe_tooling.checks.concurrency_binding import (
    _git,
    base_recipe,
    changed_recipes,
)
from recipe_tooling.paths import REPO_ROOT
from recipe_tooling.qualification.documents import model, recipe
from vonk_forge_contracts import RecipeDefinition

ROOT = REPO_ROOT
MODEL_REVISION_ENV = "VONK_MODEL_REVISION"


def declared(definition: RecipeDefinition) -> tuple[str | None, frozenset[str]]:
    """The revision a recipe passes and the Models it selects."""
    value = next(
        (
            str(variable.value)
            for variable in definition.runtime.environment
            if variable.name == MODEL_REVISION_ENV
        ),
        None,
    )
    return value, frozenset(entry.model.slug for entry in definition.models)


def problem(
    before: RecipeDefinition | None, after: RecipeDefinition, revisions: set[str]
) -> str | None:
    """Why the change leaves the recipe passing a revision it does not bind."""
    value, _ = declared(after)
    if value is None or value in revisions:
        return None
    if before is not None and declared(before) == declared(after):
        return None
    return (
        f"{MODEL_REVISION_ENV} is {value}, but the recipe's Models are at "
        f"{', '.join(sorted(revisions))}"
    )


def problems(root: Path, base: str) -> list[str]:
    merge_base = _git(root, "merge-base", base, "HEAD").strip()
    found: list[str] = []
    for old, slug in changed_recipes(root, base):
        # None for an added recipe, and for one whose Models are gone at the head.
        before = None if old is None else base_recipe(root, merge_base, old)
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

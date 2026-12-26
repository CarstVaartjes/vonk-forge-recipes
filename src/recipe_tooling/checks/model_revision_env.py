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
import json
import sys
from pathlib import Path
from typing import Any

from recipe_tooling.checks.concurrency_binding import _git, changed_recipes
from recipe_tooling.paths import REPO_ROOT
from recipe_tooling.qualification.documents import model

ROOT = REPO_ROOT
MODEL_REVISION_ENV = "VONK_MODEL_REVISION"


def declared(document: dict[str, Any]) -> tuple[str | None, frozenset[str]]:
    """The revision an authored recipe passes and the Models it selects."""
    value = next(
        (
            str(variable["value"])
            for variable in document["runtime"].get("environment", [])
            if variable["name"] == MODEL_REVISION_ENV
        ),
        None,
    )
    return value, frozenset(entry["model"]["slug"] for entry in document["models"])


def problem(
    before: dict[str, Any] | None, after: dict[str, Any], revisions: set[str]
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
        before = (
            None
            if old is None
            else json.loads(_git(root, "show", f"{merge_base}:{old}"))
        )
        after = json.loads((root / "recipes" / f"{slug}.json").read_bytes())
        # A release-asset source has no revision.
        revisions = {
            revision
            for name in declared(after)[1]
            if (revision := getattr(model(name, root).source, "revision", None))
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

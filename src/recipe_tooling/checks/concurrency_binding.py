"""Fail when a change leaves a recipe's concurrency argument newly unbound.

A literal ``--max-num-seqs 64`` beside a declared ``concurrency`` of 6 is two owners of
one fact, and they drift: the engine serves one number while resource planning and the
sweep's soak load read the other. The argument an engine takes
(``api_checks.CONCURRENCY_ARGUMENTS``) is bound to the ``concurrency`` setting, in the
base launch and in every option choice. The context window has the same rule for every
recipe (``check_recipe_api``).

Regression only (the change against the merge base): a recipe the change adds is judged whole; a modified
or renamed one only on the launch variants whose argument the change makes unbound
(bound or absent at the base). An unchanged literal is not judged: binding it moves the
recipe's digest, and a proven recipe is never changed pre-emptively. A base that no
longer reads (its Models moved) is not compared. There is no waiver and no count.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from recipe_tooling.added_lines import change_range
from recipe_tooling.paths import REPO_ROOT
from recipe_tooling.qualification.api_checks import (
    BASE_VARIANT,
    CONCURRENCY_ARGUMENTS,
    unbound_concurrency,
)
from recipe_tooling.qualification.documents import recipe
from recipe_tooling.qualification.recipe_source import expand_recipe, models_in
from vonk_forge_contracts import RecipeDefinition

ROOT = REPO_ROOT


def _unbound(recipe: RecipeDefinition | None) -> list[tuple[str, tuple[bool, str]]]:
    """Each unbound variant's label with the argument's identity: whether an option
    choice carries it, and its name (not the option's label, so renaming an option or
    retuning a literal is not a new one)."""
    if recipe is None:
        return []
    name = CONCURRENCY_ARGUMENTS.get(recipe.runtime.engine, "")
    return [
        (label, (label != BASE_VARIANT, name)) for label in unbound_concurrency(recipe)
    ]


def regressions(base: RecipeDefinition | None, head: RecipeDefinition) -> list[str]:
    """The head's unbound concurrency arguments that the base did not already have."""
    before = {identity for _, identity in _unbound(base)}
    return [
        f"{label}: --{name} must be bound to the concurrency setting"
        for label, (choice, name) in _unbound(head)
        if (choice, name) not in before
    ]


def _git(root: Path, *arguments: str) -> str:
    completed = subprocess.run(
        ["git", "-C", str(root), *arguments],
        capture_output=True,
        text=True,
        check=False,
    )
    if completed.returncode != 0:
        sys.exit(f"git {' '.join(arguments)}: {completed.stderr.strip()}")
    return completed.stdout


def changed_recipes(root: Path, base: str) -> list[tuple[str | None, str]]:
    """``(path at the merge base or None, slug)`` for each recipe file the change adds,
    modifies or renames."""
    status = _git(
        root,
        "diff",
        "--name-status",
        "-M",
        "--diff-filter=AMR",
        *change_range(base),
        "--",
        "recipes/*.json",
    )
    found: list[tuple[str | None, str]] = []
    for line in status.splitlines():
        kind, *paths = line.split("\t")
        found.append((None if kind == "A" else paths[0], Path(paths[-1]).stem))
    return found


def base_recipe(root: Path, merge_base: str, path: str) -> RecipeDefinition | None:
    """The recipe at ``merge_base``, or None when it no longer reads."""
    document = json.loads(_git(root, "show", f"{merge_base}:{path}"))
    try:
        return RecipeDefinition.model_validate(
            expand_recipe(document, models_in(root / "models"))
        )
    except ValueError:  # a ValidationError too
        return None


def problems(root: Path, base: str) -> list[str]:
    """One line for each launch variant the change leaves newly unbound."""
    merge_base = _git(root, "merge-base", base, "HEAD").strip()
    found: list[str] = []
    for old, slug in changed_recipes(root, base):
        before = None if old is None else base_recipe(root, merge_base, old)
        if old is not None and before is None:
            continue  # nothing to compare against
        found += [
            f"recipes/{slug}.json: {problem}"
            for problem in regressions(before, recipe(slug, root))
        ]
    return found


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="origin/main")
    arguments = parser.parse_args(argv)
    found = problems(ROOT, arguments.base)
    for problem in found:
        print(problem, file=sys.stderr)
    return 1 if found else 0

"""Fail when a recipe a change adds names its engine's concurrency argument unbound.

A literal ``--max-num-seqs 64`` beside a declared ``concurrency`` of 6 is two owners of
one fact, and they drift: the engine serves one number while resource planning and the
sweep's soak load read the other. An added recipe binds the argument its engine takes
(``api_checks.CONCURRENCY_ARGUMENTS``) to the ``concurrency`` setting, with the
creator's value. The context window has the same rule for every recipe
(``check_recipe_api``).

Only recipe files the change adds are judged (``base...HEAD``, taken at this edge). An
existing recipe is not: binding moves its digest, and a proven recipe is never changed
pre-emptively. There is no waiver and no count.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from recipe_tooling.paths import REPO_ROOT
from recipe_tooling.qualification.api_checks import unbound_concurrency
from recipe_tooling.qualification.documents import recipe

ROOT = REPO_ROOT


def problems(root: Path, slugs: list[str]) -> list[str]:
    """One line for each named recipe's unbound concurrency argument."""
    return [
        f"recipes/{slug}.json: {problem}"
        for slug in slugs
        for problem in unbound_concurrency(recipe(slug, root))
    ]


def added_recipes(root: Path, base: str) -> list[str]:
    """The recipe slugs whose file this change adds (``base...HEAD``)."""
    completed = subprocess.run(
        [
            "git",
            "-C",
            str(root),
            "diff",
            "--name-only",
            "--diff-filter=A",
            f"{base}...HEAD",
            "--",
            "recipes/*.json",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    return [Path(name).stem for name in completed.stdout.split()]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="origin/main")
    arguments = parser.parse_args(argv)
    found = problems(ROOT, added_recipes(ROOT, arguments.base))
    for problem in found:
        print(problem, file=sys.stderr)
    return 1 if found else 0

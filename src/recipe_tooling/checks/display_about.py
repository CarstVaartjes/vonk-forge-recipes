"""Fail when a recipe's engine or creator, or a Family, has no explanation to read.

People choose between models, engines and creators; the site, the Controller and
vonkctl show what each is from one display per choice: ``display/engines/<engine>.json``
for every ``runtime.engine`` word, ``display/creators/<slug>.json`` claiming the source
account (``owners``) of every recipe's ``provenance.source_reference``, and ``about`` on
every ``display/families/<slug>.json`` (``library_checks.about_problems``). A source
account claimed by two creators fails too. Display only: nothing here touches a digest.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from recipe_tooling.library_checks import about_problems
from recipe_tooling.paths import REPO_ROOT
from recipe_tooling.qualification.documents import creators, engines, families, recipe

ROOT = REPO_ROOT


def check(root: Path) -> list[str]:
    recipes = [
        recipe(path.stem, root) for path in sorted((root / "recipes").glob("*.json"))
    ]
    return about_problems(recipes, engines(root), creators(root), families(root))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args(argv)
    problems = check(args.root)
    for problem in problems:
        print(problem, file=sys.stderr)
    if problems:
        print(f"check-display-about: {len(problems)} problem(s)", file=sys.stderr)
        return 1
    print("check-display-about: every engine, creator and Family is explained")
    return 0

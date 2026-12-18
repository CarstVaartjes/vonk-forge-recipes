"""Fail when a changed recipe's engine or creator, or a changed Family, has no explanation.

People choose between models, engines and creators; the site, the Controller and
vonkctl show what each is from one display per choice: ``display/engines/<engine>.json``
for every ``runtime.engine`` word, ``display/creators/<slug>.json`` claiming the account
(``owners``) of the repository every recipe came from (its display's ``origin``, else its
``provenance.source_reference``), and ``about`` on every ``display/families/<slug>.json``
(``library_checks.about_problems``). A source account claimed by two creators fails too.
Display only: nothing here touches a digest.

Only the recipes (their recipe or display file) and Family files the change adds or
changes are judged (``--paths-from``); ``--all`` judges the whole library.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Iterable
from pathlib import Path, PurePosixPath

from recipe_tooling.library_checks import about_problems
from recipe_tooling.paths import REPO_ROOT
from recipe_tooling.qualification.documents import (
    creators,
    engines,
    families,
    recipe,
    recipe_display,
)

ROOT = REPO_ROOT


def _stems(paths: Iterable[str], folder: str) -> list[str]:
    return sorted(
        PurePosixPath(path).stem
        for path in paths
        if PurePosixPath(path).parent == PurePosixPath(folder)
        and path.endswith(".json")
    )


def check(root: Path, paths: Iterable[str] | None = None) -> list[str]:
    """Judge the changed ``paths``, or the whole library when ``paths`` is None."""

    if paths is None:
        paths = [
            path.relative_to(root).as_posix()
            for folder in ("recipes", "display/families")
            for path in (root / folder).glob("*.json")
        ]
    paths = list(paths)
    slugs = sorted(
        set(_stems(paths, "recipes")) | set(_stems(paths, "display/recipes"))
    )
    recipes = [(recipe(slug, root), recipe_display(slug, root)) for slug in slugs]
    changed = set(_stems(paths, "display/families"))
    judged = {slug: f for slug, f in families(root).items() if slug in changed}
    return about_problems(recipes, engines(root), creators(root), judged)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--root", type=Path, default=ROOT)
    scope = parser.add_mutually_exclusive_group(required=True)
    scope.add_argument(
        "--paths-from", metavar="FILE|-", help="one changed path per line"
    )
    scope.add_argument("--all", action="store_true", help="judge the whole library")
    args = parser.parse_args(argv)
    paths: list[str] | None = None
    if args.paths_from:
        text = (
            sys.stdin.read()
            if args.paths_from == "-"
            else Path(args.paths_from).read_text(encoding="utf-8")
        )
        paths = [line for line in text.splitlines() if line]
    problems = check(args.root, paths)
    for problem in problems:
        print(problem, file=sys.stderr)
    if problems:
        print(f"check-display-about: {len(problems)} problem(s)", file=sys.stderr)
        return 1
    print("check-display-about: every judged engine, creator and Family is explained")
    return 0

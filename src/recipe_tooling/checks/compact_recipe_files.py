"""Write every rule-shaped Model file list of ``recipes/*.json`` as a ``file_selection``.

A selection whose ``files`` mount every file of its Model, in the Model's order, the
same way (one mount, one roles list, ids ``id_prefix`` + file id) is authored as a
rule (``recipe_tooling.qualification.recipe_source``). The published document, and so the content
identity, is unchanged: a rewrite whose expansion differs is refused.
``--check`` writes nothing and fails on a recipe that is not in its authored form.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from recipe_tooling.paths import REPO_ROOT
from recipe_tooling.qualification.recipe_source import authored_text

ROOT = REPO_ROOT


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument(
        "--check", action="store_true", help="write nothing; fail on drift"
    )
    arguments = parser.parse_args(argv)
    stale: list[str] = []
    for path in sorted((arguments.root / "recipes").glob("*.json")):
        try:
            text, authored = authored_text(path)
        except ValueError as error:
            raise SystemExit(str(error)) from error
        if authored != text:
            stale.append(path.name)
            if not arguments.check:
                path.write_text(authored, encoding="utf-8")
    if arguments.check:
        for name in stale:
            print(
                f"{name}: a Model file list is rule-shaped; run tools/recipes-cli compact-recipe-files",
                file=sys.stderr,
            )
        return 1 if stale else 0
    print(f"rewrote {len(stale)} recipe(s)")
    return 0

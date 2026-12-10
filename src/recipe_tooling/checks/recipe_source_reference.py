"""Refuse a changed recipe whose ``provenance.source_reference`` the drift watcher cannot pin.

The upstream drift watcher (``recipe_tooling.upstream_drift``) reads the reference to
learn which repository and commit a recipe was authored from. It accepts a Hugging Face
``<owner>/<repo>/tree/<sha>`` or ``resolve/<sha>`` and a GitHub ``tree``/``commit``/``blob``
``<sha>`` or ``<repo>@<sha>`` link; a ``/blob/<sha>/README.md`` model-card link or a docs
page carries no commit it can follow. The rule has one owner,
``upstream_drift.inventory.recipe_source_pin``; this check runs it on the recipes a change
touches, so the failure shows before the batch's CI does.

Judged: the recipes named by ``--paths-from FILE`` (or every recipe with ``--all``) that
carry a ``provenance.source_reference``. A recipe without one is not watched.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from recipe_tooling.added_lines import changed_recipes
from recipe_tooling.paths import REPO_ROOT
from recipe_tooling.upstream_drift.inventory import recipe_source_pin
from recipe_tooling.upstream_drift.model import DriftInputError

ADVICE = (
    "link the recipe's repository at its commit: huggingface.co/<owner>/<repo>/tree/<sha> "
    "(or resolve/<sha>), github.com/<owner>/<repo>/tree/<sha> (or commit/<sha>)"
)


def problems(paths: list[Path], root: Path) -> list[str]:
    found: list[str] = []
    for path in paths:
        provenance = json.loads(path.read_text(encoding="utf-8")).get("provenance")
        reference = (
            provenance.get("source_reference") if isinstance(provenance, dict) else None
        )
        if not isinstance(reference, str):
            continue
        try:
            recipe_source_pin(reference, path.relative_to(root))
        except DriftInputError as error:
            found.append(f"{path.relative_to(root)}: {error}; {ADVICE}")
    return found


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--paths-from", type=Path, help="changed paths, one per line")
    source.add_argument("--all", action="store_true", help="judge every recipe")
    parser.add_argument("--root", type=Path, default=REPO_ROOT)
    arguments = parser.parse_args(argv)
    root = arguments.root
    if arguments.all:
        names = "\n".join(
            f"recipes/{p.name}" for p in (root / "recipes").glob("*.json")
        )
    else:
        names = arguments.paths_from.read_text(encoding="utf-8")
    found = problems(changed_recipes(names, root), root)
    print("\n".join(found))
    return 1 if found else 0

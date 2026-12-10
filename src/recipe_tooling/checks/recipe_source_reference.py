"""Refuse a changed recipe whose ``provenance.source_reference`` the drift watcher cannot pin.

The upstream drift watcher (``recipe_tooling.upstream_drift``) reads the reference to
learn which repository and commit a recipe was authored from. It accepts a Hugging Face
``<owner>/<repo>/tree/<sha>`` or ``resolve/<sha>`` and a GitHub ``tree``/``commit``/``blob``
``<sha>`` or ``<repo>@<sha>`` link; a ``/blob/<sha>/README.md`` model-card link or a docs
page carries no commit it can follow. The rule has one owner,
``upstream_drift.inventory.recipe_source_pin``; this check runs it on the recipes named by
``--paths-from FILE`` (the change's paths), so the failure shows before the batch's CI does.
A recipe without a ``source_reference`` is not watched.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from recipe_tooling.paths import REPO_ROOT
from recipe_tooling.qualification.documents import recipe
from recipe_tooling.upstream_drift.inventory import recipe_source_pin
from recipe_tooling.upstream_drift.model import DriftInputError

ADVICE = (
    "link the recipe's repository at its commit: huggingface.co/<owner>/<repo>/tree/<sha> "
    "(or resolve/<sha>), github.com/<owner>/<repo>/tree/<sha> (or commit/<sha>)"
)


def problems(names: list[str], root: Path) -> list[str]:
    found: list[str] = []
    for name in sorted(names):
        path = root / name
        if not (
            name.startswith("recipes/") and name.endswith(".json") and path.is_file()
        ):
            continue
        reference = recipe(path.stem, root).provenance.source_reference
        if reference is None:
            continue
        try:
            recipe_source_pin(reference, path.relative_to(root))
        except DriftInputError as error:
            found.append(f"{name}: {error}; {ADVICE}")
    return found


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--paths-from", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=REPO_ROOT)
    arguments = parser.parse_args(argv)
    names = arguments.paths_from.read_text(encoding="utf-8").splitlines()
    found = problems(names, arguments.root)
    print("\n".join(found))
    return 1 if found else 0

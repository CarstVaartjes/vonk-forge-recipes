"""A new recipe, or one whose image input or smoke list changes, must smoke-test an image.

``qualification.capabilities.generic_case_problems`` refuses an image case on a recipe
that is not multimodal; this is the other direction. Judged against ``--base``: a recipe
whose ``recipes/`` file is added, and a recipe whose ``api/recipes`` document (its
declared image input) or ``qualification/recipes`` entry (its smoke list) is changed.
If any option variant of its API declares ``image`` input, its ``smoke_cases`` must hold
a case whose request sends an image (``image_cases``). A plain pin or digest refresh of
an existing recipe is not judged, so the check never blocks a refresh.
"""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

from recipe_tooling.paths import REPO_ROOT
from recipe_tooling.qualification.api_checks import accepted_modalities, api_variants
from recipe_tooling.qualification.capabilities import image_smoke_problems
from recipe_tooling.qualification.definitions_loader import load_definitions
from recipe_tooling.qualification.documents import has_recipe_api, recipe, recipe_api

DECLARED = ("api/recipes/", "qualification/recipes/")


def judged_slugs(names: list[str], added: list[str]) -> list[str]:
    """Slugs of added recipes and of changed api documents or smoke lists."""
    declared = [name for name in names if name.startswith(DECLARED)]
    new = [name for name in added if name.startswith("recipes/")]
    return sorted(
        {Path(name).stem for name in [*declared, *new] if name.endswith(".json")}
    )


def _git_names(root: Path, base: str, *arguments: str) -> list[str]:
    return subprocess.run(
        ["git", "-C", str(root), "diff", "--name-only", *arguments, f"{base}...HEAD"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.splitlines()


def problems(slugs: list[str], root: Path) -> list[str]:
    definitions = load_definitions(root / "qualification")
    service = definitions["service_recipes"]
    found: list[str] = []
    for slug in slugs:
        if not has_recipe_api(slug, root):
            continue
        try:
            document = recipe(slug, root)
        except FileNotFoundError:
            continue
        entry = service.get(f"{document.identity.publisher}/{slug}")
        if entry is None:
            continue
        api = recipe_api(slug, root)
        declares_image = any(
            accepted_modalities(block).image
            for _, _, block in api_variants(document, api)
        )
        found += image_smoke_problems(
            slug,
            entry["smoke_cases"],
            definitions["service_case_templates"],
            declares_image=declares_image,
        )
    return found


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--base", required=True)
    parser.add_argument("--root", type=Path, default=REPO_ROOT)
    arguments = parser.parse_args(argv)
    names = _git_names(arguments.root, arguments.base, "--diff-filter=AMR")
    added = _git_names(arguments.root, arguments.base, "--diff-filter=A")
    found = problems(judged_slugs(names, added), arguments.root)
    print("\n".join(found))
    return 1 if found else 0

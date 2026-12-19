"""An added recipe whose default launch takes image input must smoke-test an image.

``qualification.capabilities.generic_case_problems`` refuses an image case on a recipe
that is not multimodal; this is the other direction. Judged against ``--base``: only a
recipe whose ``recipes/`` file is added. If the base route of its API (the first
``api_variants`` item, the launch the smoke runs) declares ``image`` input, its
``smoke_cases`` must hold a case whose request sends an image (``image_cases``). Image
input only in an opt-in option is not judged. An edit or refresh of an existing recipe
is never judged, so the check cannot block one.
"""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

from recipe_tooling.added_lines import change_range
from recipe_tooling.paths import REPO_ROOT
from recipe_tooling.qualification.api_checks import accepted_modalities, api_variants
from recipe_tooling.qualification.capabilities import image_smoke_problems
from recipe_tooling.qualification.definitions_loader import load_definitions
from recipe_tooling.qualification.documents import has_recipe_api, recipe, recipe_api
from vonk_forge_contracts import RecipeApi, RecipeDefinition


def added_slugs(names: list[str]) -> list[str]:
    """Slugs of the added ``recipes/`` files."""
    return sorted(
        Path(name).stem
        for name in names
        if name.startswith("recipes/") and name.endswith(".json")
    )


def _added_files(root: Path, base: str) -> list[str]:
    return subprocess.run(
        [
            "git",
            "-C",
            str(root),
            "diff",
            "--name-only",
            "--diff-filter=A",
            *change_range(base),
        ],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.splitlines()


def base_route_takes_image(document: RecipeDefinition, api: RecipeApi) -> bool:
    """The default launch, the one the smoke runs, takes image input."""
    _, _, block = next(iter(api_variants(document, api)))
    return accepted_modalities(block).image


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
        found += image_smoke_problems(
            slug,
            entry["smoke_cases"],
            definitions["service_case_templates"],
            declares_image=base_route_takes_image(document, api),
        )
    return found


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--base", required=True)
    parser.add_argument("--root", type=Path, default=REPO_ROOT)
    arguments = parser.parse_args(argv)
    found = problems(
        added_slugs(_added_files(arguments.root, arguments.base)), arguments.root
    )
    if found:
        print("\n".join(found))
    return 1 if found else 0

"""A changed recipe whose API takes image input must smoke-test an image.

``qualification.capabilities.generic_case_problems`` refuses an image case on a recipe
that is not multimodal; this is the other direction. A recipe, its ``api/recipes``
document or its ``qualification/recipes`` entry named by ``--paths-from FILE`` (the
change's paths) is judged: if any option variant of its API declares ``image`` input,
its ``smoke_cases`` must hold a case whose request sends an image (``image_cases``). Recipes the change does not
touch are not judged.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from recipe_tooling.paths import REPO_ROOT
from recipe_tooling.qualification.api_checks import accepted_modalities, api_variants
from recipe_tooling.qualification.capabilities import image_smoke_problems
from recipe_tooling.qualification.definitions_loader import load_definitions
from recipe_tooling.qualification.documents import has_recipe_api, recipe, recipe_api

FOLDERS = ("recipes/", "api/recipes/", "qualification/recipes/")


def changed_slugs(names: list[str]) -> list[str]:
    return sorted(
        {
            Path(name).stem
            for name in names
            if name.endswith(".json") and name.startswith(FOLDERS)
        }
    )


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
    parser.add_argument("--paths-from", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=REPO_ROOT)
    arguments = parser.parse_args(argv)
    names = arguments.paths_from.read_text(encoding="utf-8").splitlines()
    found = problems(changed_slugs(names), arguments.root)
    print("\n".join(found))
    return 1 if found else 0

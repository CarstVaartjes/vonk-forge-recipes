"""A recipe whose default launch takes image input must smoke-test an image.

``qualification.capabilities.generic_case_problems`` refuses an image case on a recipe
that is not multimodal; this is the other direction. Judged against ``--base``: a
recipe whose ``recipes/`` file is added, and a recipe whose API document changes so
that its default launch takes image input where the base did not (or had no API). If
the base route of its API (the first
``api_variants`` item, the launch the smoke runs) declares ``image`` input, its
``smoke_cases`` must hold a case whose request sends an image (``image_cases``). Image
input only in an opt-in option is not judged. Any other edit or refresh of an existing
recipe is never judged.
"""

from __future__ import annotations

import argparse
import json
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


def _names(root: Path, base: str, filter_: str) -> list[str]:
    return subprocess.run(
        [
            "git",
            "-C",
            str(root),
            "diff",
            "--name-only",
            f"--diff-filter={filter_}",
            *change_range(base),
        ],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.splitlines()


def _earlier_apis(root: Path, base: str) -> dict[str, RecipeApi | None]:
    """The base API document (None: it had none) of each slug whose API changed."""
    merge_base = subprocess.run(
        ["git", "-C", str(root), "merge-base", base, "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    earlier: dict[str, RecipeApi | None] = {}
    for name in _names(root, base, "AM"):
        if not (name.startswith("api/recipes/") and name.endswith(".json")):
            continue
        shown = subprocess.run(
            ["git", "-C", str(root), "show", f"{merge_base}:{name}"],
            capture_output=True,
            text=True,
            check=False,
        )
        earlier[Path(name).stem] = (
            RecipeApi.model_validate(json.loads(shown.stdout))
            if shown.returncode == 0
            else None
        )
    return earlier


def base_route_takes_image(document: RecipeDefinition, api: RecipeApi) -> bool:
    """The default launch, the one the smoke runs, takes image input."""
    _, _, block = next(iter(api_variants(document, api)))
    return accepted_modalities(block).image


def turns_image_on(
    document: RecipeDefinition, api: RecipeApi, earlier: RecipeApi | None
) -> bool:
    """The default launch takes image input now and did not at the base."""
    return base_route_takes_image(document, api) and not (
        earlier is not None and base_route_takes_image(document, earlier)
    )


def problems(
    slugs: list[str],
    root: Path,
    earlier: dict[str, RecipeApi | None] | None = None,
) -> list[str]:
    """Image smoke problems of the added ``slugs`` and of the ``earlier`` slugs (changed
    API, base document or None) whose API turns image input on."""
    earlier = earlier or {}
    definitions = load_definitions(root / "qualification")
    service = definitions["service_recipes"]
    found: list[str] = []
    for slug in sorted({*slugs, *earlier}):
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
        if slug not in slugs and not turns_image_on(document, api, earlier[slug]):
            continue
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
        added_slugs(_names(arguments.root, arguments.base, "A")),
        arguments.root,
        _earlier_apis(arguments.root, arguments.base),
    )
    if found:
        print("\n".join(found))
    return 1 if found else 0

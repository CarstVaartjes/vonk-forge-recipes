"""Assemble the qualification definitions from their source files.

``qualification/shared.json`` holds the shared parts (schema version, fixtures,
special fixtures, service case templates). Each recipe owns one file,
``qualification/recipes/<slug>.json``, where ``<slug>`` is the recipe id without
its publisher prefix::

    {"id": "<publisher>/<slug>", "recipes": {...}, "service_recipes": {...}}

Either section may be omitted. ``load_definitions`` is the only reader; it
returns the same document the single file used to hold, with both maps sorted
by recipe id. It fails loudly on a recipe id defined twice, on a duplicate JSON
key, and on a file name that does not match its id.
"""

from __future__ import annotations

import json
from collections.abc import Collection, Mapping
from copy import deepcopy
from pathlib import Path
from typing import Any

from pydantic import TypeAdapter

from recipe_tooling.paths import QUALIFICATION_DIR
from recipe_tooling.qualification.media_types import CanonicalMediaTypes
from recipe_tooling.qualification.native_dimensions import resolve_native_dimensions
from vonk_forge_contracts.recipe import MAX_JOB_TIMEOUT_SECONDS

QUALIFICATION_ROOT = QUALIFICATION_DIR
PER_RECIPE_SECTIONS = ("recipes", "service_recipes")
#: The sweep qualifies recipes on one or two Sparks.
MAX_NODES = 2
_MEDIA_TYPES = TypeAdapter(CanonicalMediaTypes)


def _read(path: Path) -> dict[str, Any]:
    def no_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        keys = [key for key, _ in pairs]
        duplicates = sorted({key for key in keys if keys.count(key) > 1})
        if duplicates:
            raise ValueError(f"{path}: duplicate keys {duplicates}")
        return dict(pairs)

    document = json.loads(
        path.read_text(encoding="utf-8"), object_pairs_hook=no_duplicate_keys
    )
    if not isinstance(document, dict):
        raise TypeError(f"{path}: expected a JSON object")
    return document


def recipe_file_name(recipe_id: str) -> str:
    """The file name that owns ``recipe_id`` (``publisher/slug`` -> ``slug.json``)."""
    publisher, separator, slug = recipe_id.partition("/")
    if not separator or not publisher or not slug or "/" in slug:
        raise ValueError(f"recipe id must be <publisher>/<slug>: {recipe_id!r}")
    return f"{slug}.json"


def require_definitions_per_topology(
    definitions: Mapping[str, Any],
    node_counts: Mapping[str, int],
    recipe_files: Collection[str],
) -> None:
    """Each recipe of ``node_counts`` (id -> Sparks) on at most ``MAX_NODES`` Sparks has
    definitions, a larger one has none, and no definition outlives its recipe file."""
    defined = {key for section in PER_RECIPE_SECTIONS for key in definitions[section]}
    problems = [
        f"{key}: qualification/recipes/{recipe_file_name(key)} "
        + ("is missing" if key not in defined else f"is refused on {count} Sparks")
        for key, count in sorted(node_counts.items())
        if (key in defined) != (count <= MAX_NODES)
    ]
    problems += [
        f"{key}: has qualification definitions but no recipe"
        for key in sorted(defined)
        if recipe_file_name(key) not in recipe_files
    ]
    if problems:
        raise ValueError("\n".join(problems))


def load_definitions(root: Path = QUALIFICATION_ROOT) -> dict[str, Any]:
    document = _read(root / "shared.json")
    for section in PER_RECIPE_SECTIONS:
        if section in document:
            raise ValueError(f"shared.json must not hold {section!r}")
        document[section] = {}
    for path in sorted((root / "recipes").glob("*.json")):
        entry = _read(path)
        recipe_id = entry.get("id")
        if not isinstance(recipe_id, str) or recipe_file_name(recipe_id) != path.name:
            raise ValueError(f"{path}: 'id' must be <publisher>/{path.stem}")
        unknown = set(entry) - {"id", *PER_RECIPE_SECTIONS}
        if unknown:
            raise ValueError(f"{path}: unknown keys {sorted(unknown)}")
        for section in PER_RECIPE_SECTIONS:
            if section in entry:
                if recipe_id in document[section]:
                    raise ValueError(f"{recipe_id} is defined twice in {section}")
                if section == "recipes":
                    spec = entry[section]
                    # Resolve inherited assertions against each case's own
                    # inputs before replacing the base's native-size marker.
                    for case in spec.get("cases", []):
                        if "assertions" not in case and any(
                            "native_dimensions" in a for a in spec.get("assertions", [])
                        ):
                            case["assertions"] = deepcopy(spec["assertions"])
                        resolve_native_dimensions(
                            {**spec, **case}, document.get("fixtures", {}), root
                        )
                    resolve_native_dimensions(spec, document.get("fixtures", {}), root)
                    for case in [spec, *spec.get("cases", [])]:
                        timeout = case.get("timeout_seconds")
                        if timeout is not None and not (
                            isinstance(timeout, int)
                            and 1 <= timeout <= MAX_JOB_TIMEOUT_SECONDS
                        ):
                            raise ValueError(
                                f"{path}: timeout_seconds {timeout!r} is outside "
                                f"1..{MAX_JOB_TIMEOUT_SECONDS}, the Controller's job maximum"
                            )
                        if "output_limits" in case:
                            try:
                                _MEDIA_TYPES.validate_python(
                                    case["output_limits"].get("allowed_media_types")
                                )
                            except ValueError as error:
                                raise ValueError(
                                    f"{path}: output_limits.allowed_media_types: {error}"
                                ) from error
                document[section][recipe_id] = entry[section]
    for section in PER_RECIPE_SECTIONS:
        document[section] = dict(sorted(document[section].items()))
    return document

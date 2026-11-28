"""A gr8 recipe lists every width file the exlr8 manifests it mounts read."""

import re

import pytest
from documents import model, recipe
from pydantic import TypeAdapter
from repo_root import FIXTURES, ROOT

# manifest sha256 -> {width: [[first_layer, last_layer], ...]}, one row per manifest a recipe mounts in part
# (tools/derive-gr8-manifest-widths prints it from the published manifest; the shared expert counts, at its own width).
ROWS = TypeAdapter(dict[str, dict[str, list[tuple[int, int]]]]).validate_json(
    (FIXTURES / "gr8-manifest-widths.json").read_bytes()
)
SLUGS = sorted(p.stem for p in (ROOT / "recipes").glob("*exlr8*gr8*.json"))
MANIFEST = "manifests/exlr8-manifest-"
EXPERTS = re.compile(r"^experts/exlr8-layer-\d+\.")


@pytest.mark.parametrize("slug", SLUGS)
def test_recipe_lists_every_width_file_its_manifests_read(slug):
    for selection in recipe(slug).models:
        definition = model(selection.model.slug)
        by_id = {f.id: f for f in definition.files}
        mounted = {by_id[f.file_id].path for f in selection.files}
        if {f.path for f in definition.files if EXPERTS.match(f.path)} <= mounted:
            continue  # every expert file of the Model is mounted: nothing can be missing
        for file_id in (f.file_id for f in selection.files):
            entry = by_id[file_id]
            if not entry.path.startswith(MANIFEST):
                continue
            row = ROWS.get(entry.sha256)
            assert row is not None, (
                f"{slug}: {entry.path} ({entry.sha256}) has no row in tests/fixtures/gr8-manifest-widths.json; "
                "derive it with tools/derive-gr8-manifest-widths"
            )
            needed = {
                f"experts/exlr8-layer-{layer:03d}.k{width}.safetensors"
                for width, spans in row.items()
                for first, last in spans
                for layer in range(first, last + 1)
            }
            missing = sorted(needed - mounted)
            assert not missing, (
                f"{slug}: {entry.path} reads files the recipe omits: {missing[:3]}"
            )

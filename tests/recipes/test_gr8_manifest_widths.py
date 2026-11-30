"""A gr8 recipe lists every width file and index slice the exlr8 manifests it mounts read, and skips gr8's load-time checksum."""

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


@pytest.mark.parametrize("slug", SLUGS)
def test_recipe_lists_the_index_slice_of_every_width_its_manifests_read(slug):
    # gr8's trellis planner (loader-rs v2plan Slices) finds each expert half of width K in
    # index-slices/tp<TP>/k<K>/rank<r>.safetensors and refuses a layer whose width has no slice.
    document = recipe(slug)
    tp = document.topology.parallelism.tensor
    for selection in document.models:
        definition = model(selection.model.slug)
        if not any(
            f.path.startswith(f"index-slices/tp{tp}/") for f in definition.files
        ):
            continue  # the Model ships no slices at this TP
        by_id = {f.id: f for f in definition.files}
        mounted = {by_id[f.file_id].path for f in selection.files}
        for entry in (by_id[f.file_id] for f in selection.files):
            row = ROWS.get(entry.sha256) if entry.path.startswith(MANIFEST) else None
            if row is None:
                continue  # no offline widths; the width-file test demands a row where experts are partial
            needed = {
                f"index-slices/tp{tp}/k{width}/rank{rank}.safetensors"
                for width in row
                for rank in range(tp)
            }
            missing = sorted(needed - mounted)
            assert not missing, (
                f"{slug}: {entry.path} reads index slices the recipe omits: {missing[:3]}"
            )


def test_every_gr8_recipe_turns_the_load_time_checksum_off():
    # gr8 re-hashes every weight tensor at each load unless NOHASH=1 (knobs/launch.yaml); the platform
    # verifies a model's digests once, at ingress, so no gr8 recipe hashes them again.
    documents = (recipe(p.stem) for p in sorted((ROOT / "recipes").glob("*.json")))
    gr8 = [d for d in documents if d.runtime.engine == "gr8"]
    assert gr8
    hashing = [
        d.identity.slug
        for d in gr8
        if {e.name: e.value for e in d.runtime.environment}.get("NOHASH") != "1"
    ]
    assert not hashing, hashing

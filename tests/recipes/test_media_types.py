"""Reject bad catalog lists before publication; canonicalize outbound bindings."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import TypeAdapter, ValidationError
from repo_root import ROOT

from recipe_tooling import catalog_index
from recipe_tooling.qualification.definitions_loader import load_definitions
from recipe_tooling.qualification.media_types import (
    CanonicalMediaTypes,
    canonical_media_types,
    require_canonical_recipe_media,
)
from recipe_tooling.qualification.recipe_source import read_recipe_document
from spark_sweep.definitions import Definitions
from spark_sweep.smoke_job import _binding
from tests.documents import recipe
from vonk_forge_contracts import RecipeDefinition
from vonk_forge_contracts.recipe import RecipeJobInterface

MOSS = "vonk-forge/moss-vl-realtime-11b-pytorch-single"
MOSS_MEDIA = ["application/x-ndjson", "video/mp4"]


@pytest.mark.parametrize("media", ["Video/MP4", "video/mp4; codecs=h264", "video/*"])
def test_shared_producer_rejects_unsupported_media_spellings(media: str) -> None:
    with pytest.raises(ValueError, match="lowercase and parameter-free"):
        canonical_media_types([media])


def test_moss_binding_canonicalizes_the_actual_failed_list(tmp_path: Path) -> None:
    definitions = Definitions.load()
    spec = definitions.artifact(MOSS)
    assert spec is not None
    # Inject the original definition, including a duplicate from merged slots.
    limits = {
        **spec["output_limits"],
        "allowed_media_types": [*reversed(MOSS_MEDIA), "video/mp4"],
    }
    binding = _binding({**spec, "output_limits": limits}, definitions, tmp_path)
    emitted = json.loads(binding.read_text())["create"]["output_limits"][
        "allowed_media_types"
    ]
    assert emitted == MOSS_MEDIA
    assert limits["allowed_media_types"] == [*reversed(MOSS_MEDIA), "video/mp4"]


@pytest.mark.parametrize(
    "media",
    [
        list(reversed(MOSS_MEDIA)),
        ["video/mp4", "video/mp4"],
        ["Video/MP4"],
        ["video/mp4; codecs=h264"],
        ["video/*"],
        [],
    ],
)
@pytest.mark.parametrize("case_override", [False, True])
def test_catalog_build_rejects_noncanonical_qualification_lists(
    tmp_path: Path, media: list[str], case_override: bool
) -> None:
    (tmp_path / "recipes").mkdir()
    (tmp_path / "shared.json").write_text("{}")
    path = ROOT / "qualification/recipes/moss-vl-realtime-11b-pytorch-single.json"
    entry = json.loads(path.read_text())
    spec = entry["recipes"]
    target = spec["cases"][0] if case_override else spec
    target["output_limits"] = {**spec["output_limits"], "allowed_media_types": media}
    (tmp_path / "recipes" / path.name).write_text(json.dumps(entry))
    with pytest.raises(ValueError, match="output_limits.allowed_media_types"):
        load_definitions(tmp_path)


@pytest.mark.parametrize(
    "media",
    [
        list(reversed(MOSS_MEDIA)),
        ["video/mp4", "video/mp4"],
        ["Video/MP4"],
        ["video/mp4; codecs=h264"],
    ],
)
def test_catalog_packaging_rejects_noncanonical_slot_lists(media: list[str]) -> None:
    document = read_recipe_document(
        ROOT / "recipes/moss-vl-realtime-11b-pytorch-single.json"
    )
    document["interfaces"][0]["output"]["slots"][0]["media_types"] = media
    with pytest.raises(ValidationError):
        vars(catalog_index)["recipe_package"](document)


def test_all_catalog_recipes_and_qualification_cases_use_canonical_media() -> None:
    for path in (ROOT / "recipes").glob("*.json"):
        require_canonical_recipe_media(
            RecipeDefinition.model_validate(read_recipe_document(path))
        )
    definitions = load_definitions()
    adapter = TypeAdapter(CanonicalMediaTypes)
    for spec in definitions["recipes"].values():
        for case in [spec, *spec.get("cases", [])]:
            if "output_limits" in case:
                media = case["output_limits"]["allowed_media_types"]
                assert adapter.validate_python(media) == canonical_media_types(media)
    assert (
        definitions["recipes"][MOSS]["output_limits"]["allowed_media_types"]
        == MOSS_MEDIA
    )


def test_a_job_timeout_above_the_controllers_maximum_is_refused_at_load(
    tmp_path: Path,
) -> None:
    (tmp_path / "recipes").mkdir()
    (tmp_path / "shared.json").write_text(
        (ROOT / "qualification/shared.json").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    (tmp_path / "recipes/x.json").write_text(
        json.dumps({"id": "pub/x", "recipes": {"timeout_seconds": 7200}}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="timeout_seconds 7200"):
        load_definitions(tmp_path)


# A job input slot that accepts JSON carries a payload, never options (options are
# typed knobs). Each entry is `<recipe slug>/<slot id>`: the reason it is a payload.
JSON_PAYLOAD_SLOTS = {
    "motionbricks-g1-pytorch-single/command": "motion script",
    "moss-vl-realtime-11b-pytorch-single/session": "event schedule",
    "hunyuan3d-omni-pytorch-single/control": "pose joint array",
}


def test_json_input_slots_are_payloads() -> None:
    found = set()
    for path in (ROOT / "recipes").glob("*.json"):
        for interface in recipe(path.stem).interfaces:
            if not isinstance(interface, RecipeJobInterface) or not interface.input:
                continue
            accepted = interface.input
            if accepted.slots is None and "application/json" in accepted.media_types:
                found.add(f"{path.stem}/input")
            for slot in accepted.slots or []:
                if "application/json" in slot.media_types:
                    found.add(f"{path.stem}/{slot.id}")
    assert found == set(JSON_PAYLOAD_SLOTS)

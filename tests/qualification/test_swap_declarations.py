"""Split peaks: a load that overshoots the steady peak names the swap it needs."""

import hashlib
import json
from typing import Any

import pytest
from pydantic import ValidationError
from repo_root import ROOT
from warning_asserts import assert_not_warns, assert_warns

from recipe_tooling.qualification.memory_need.constants import (
    SWAP_DEFAULT_BYTES,
    SWAP_MAXIMUM_BYTES,
)
from recipe_tooling.qualification.memory_need.swap import (
    admissible_declaration_warnings,
    swap_needed_bytes,
    swap_warnings,
    usable_swap_bytes,
)
from recipe_tooling.qualification.memory_need.warnings import memory_warnings
from recipe_tooling.qualification.recipe_source import read_recipe_document
from vonk_forge_contracts import RecipeDefinition
from vonk_forge_contracts.recipe import RecipeMemoryResources

SLUG = "agents-a1-nvfp4-r0b0tlab-vllm-single"
GIB = 1024**3
USABLE_MAX = usable_swap_bytes(SWAP_MAXIMUM_BYTES)


PEAK = 100_000_000_000


def document() -> dict[str, Any]:
    return read_recipe_document(ROOT / "recipes" / f"{SLUG}.json")


def recipe_with(**memory: int) -> RecipeDefinition:
    value = document()
    for role in value["topology"]["roles"]:
        role["resources"]["memory"]["peak_bytes"] = PEAK
        role["resources"]["memory"].pop("load_peak_bytes", None)
        role["resources"]["memory"].pop("minimum_swap_bytes", None)
        role["resources"]["memory"].update(memory)
    return RecipeDefinition.model_validate(value)


def peak() -> int:
    return PEAK


def declared(overshoot: int, swap: int) -> RecipeDefinition:
    return recipe_with(load_peak_bytes=peak() + overshoot, minimum_swap_bytes=swap)


# Vendored verbatim from vonk-forge (the one owner: SwapPolicy, asserted against
# this vector by its own tests).
VECTOR_PATH = ROOT / "tests/fixtures/swap-v1.json"
VECTOR_SOURCE = (
    "https://github.com/CarstVaartjes/vonk-forge/blob/5e936568924d06ff35e9c3ced0d203512f33ca9e/"
    "agent_protocol/src/vonk_agent_protocol/vectors/swap-v1.json"
)
VECTOR_SHA256 = "f2dd970bd0f4e3e41e99d3781b2fb2553b0779bf7cb6b51d06b3a356ef50bf2e"
VECTOR = json.loads(VECTOR_PATH.read_text())


def test_vendored_vector_is_the_published_bytes() -> None:
    assert hashlib.sha256(VECTOR_PATH.read_bytes()).hexdigest() == VECTOR_SHA256, (
        f"re-vendor from {VECTOR_SOURCE} and update the sha"
    )


def test_swap_maximum_is_the_largest_valid_size() -> None:
    valid = [row["size_gib"] for row in VECTOR["valid"]]
    invalid = [row["size_gib"] for row in VECTOR["invalid"]]
    assert max(valid) * GIB == SWAP_MAXIMUM_BYTES
    assert SWAP_MAXIMUM_BYTES // GIB + 1 in invalid
    assert SWAP_DEFAULT_BYTES // GIB in valid


def test_huge_load_peak_warns_without_unbounded_work() -> None:
    recipe = recipe_with(load_peak_bytes=peak() + 10**21, minimum_swap_bytes=0)
    assert swap_warnings(recipe) == []


def test_swap_arithmetic_matches_the_shared_vectors() -> None:
    for pair in VECTOR["usable"]:
        assert usable_swap_bytes(pair["total_bytes"]) == pair["usable_bytes"], pair
    for pair in VECTOR["needed"]:
        assert swap_needed_bytes(pair["load_bytes"]) == pair["swap_bytes"], pair


def test_unset_fields_leave_documents_unchanged() -> None:
    raw = document()
    raw_memory = raw["topology"]["roles"][0]["resources"]["memory"]
    assert "load_peak_bytes" not in raw_memory
    assert "minimum_swap_bytes" not in raw_memory
    parsed = RecipeDefinition.model_validate(raw)
    memory = parsed.topology.roles[0].resources.memory
    assert memory.load_peak_bytes is None
    assert memory.minimum_swap_bytes == 0
    dumped = parsed.model_dump(mode="json")["topology"]["roles"][0]["resources"]
    assert dumped["memory"] == raw_memory


def test_equal_load_and_steady_peaks_are_refused() -> None:
    with pytest.raises(ValidationError, match="must exceed peak_bytes"):
        recipe_with(load_peak_bytes=peak())
    with pytest.raises(ValidationError, match="must exceed peak_bytes"):
        recipe_with(load_peak_bytes=peak() - 1)


def test_minimum_swap_without_a_load_peak_is_refused() -> None:
    with pytest.raises(ValidationError, match="requires load_peak_bytes"):
        recipe_with(minimum_swap_bytes=1)


def test_contract_fields_serialize_only_when_set() -> None:
    memory = RecipeMemoryResources(
        peak_bytes=1, reserve_bytes=0, load_peak_bytes=2, minimum_swap_bytes=3
    )
    assert memory.model_dump(mode="json")["load_peak_bytes"] == 2


def test_overshoot_at_the_usable_maximum_is_admitted_and_one_byte_past_never_fits() -> (
    None
):
    assert_not_warns(
        admissible_declaration_warnings(declared(USABLE_MAX, SWAP_MAXIMUM_BYTES)),
        "can never fit",
    )
    assert_warns(
        admissible_declaration_warnings(declared(USABLE_MAX + 1, SWAP_MAXIMUM_BYTES)),
        "can never fit",
    )


def test_minimum_swap_must_cover_the_overshoot_exactly() -> None:
    overshoot = 50 * GIB
    needed = swap_needed_bytes(overshoot)
    assert_not_warns(
        admissible_declaration_warnings(declared(overshoot, needed)), "is below"
    )
    assert_warns(
        admissible_declaration_warnings(declared(overshoot, needed - 1)),
        "is below",
    )


def test_a_load_peak_without_minimum_swap_is_refused() -> None:
    assert_warns(
        admissible_declaration_warnings(recipe_with(load_peak_bytes=peak() + GIB)),
        "is below",
    )


def test_minimum_swap_cannot_exceed_the_policy_maximum() -> None:
    assert_not_warns(
        admissible_declaration_warnings(declared(GIB, SWAP_MAXIMUM_BYTES)),
        "exceeds the .*swap maximum",
    )
    assert_warns(
        admissible_declaration_warnings(declared(GIB, SWAP_MAXIMUM_BYTES + 1)),
        "exceeds the .*swap maximum",
    )


def test_warning_only_when_needed_swap_passes_the_default() -> None:
    at_default = usable_swap_bytes(SWAP_DEFAULT_BYTES)
    assert not [
        w
        for w in memory_warnings(declared(at_default, SWAP_DEFAULT_BYTES), {}, None)  # type: ignore[arg-type]
        if "of swap" in w
    ]
    over = memory_warnings(
        declared(at_default + 1, swap_needed_bytes(at_default + 1)),
        {},
        None,  # type: ignore[arg-type]
    )
    assert any("of swap" in w for w in over)

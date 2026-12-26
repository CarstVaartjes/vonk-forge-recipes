from __future__ import annotations

import base64
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest
from generated_catalog import generated_root
from repo_root import ROOT

from recipe_tooling import qualification_authority
from recipe_tooling.qualification.definitions_loader import MAX_NODES, load_definitions
from recipe_tooling.qualification.recipe_source import read_recipe_document
from vonk_forge_contracts import RecipeDefinition, document_sha256

QUALIFICATION_ROOT = ROOT / "qualification"


AUTHORITY_TOOL = qualification_authority.__dict__


def _document(path: Path) -> dict[str, object]:
    value = json.loads(path.read_text(encoding="utf-8"))
    assert isinstance(value, dict)
    return value


def _bindings(document: dict[str, object]) -> dict[str, dict[str, object]]:
    result: dict[str, dict[str, object]] = {}
    for field in ("recipes", "service_recipes", "special_fixtures"):
        values = document[field]
        assert isinstance(values, dict)
        for key, value in values.items():
            assert key not in result
            assert isinstance(value, dict)
            result[key] = value
    return result


def test_recipe_digests_are_generated_locally_and_cover_supported_topologies() -> None:
    definitions = load_definitions(QUALIFICATION_ROOT)
    generated = _document(
        generated_root() / "qualification" / "qualification-index.json"
    )
    source_bindings = _bindings(definitions)
    generated_bindings = _bindings(generated)

    assert all("content_sha256" not in value for value in source_bindings.values())
    expected: dict[str, str] = {}
    for path in sorted((ROOT / "recipes").glob("*.json")):
        document = read_recipe_document(path)
        recipe = RecipeDefinition.model_validate(document)
        if recipe.topology.node_count <= MAX_NODES:
            key = f"{recipe.identity.publisher}/{recipe.identity.slug}"
            expected[key] = document_sha256(document)

    assert set(source_bindings) == set(generated_bindings) == set(expected)
    assert {
        key: value["content_sha256"] for key, value in generated_bindings.items()
    } == expected


def test_qualification_assets_are_owned_and_digest_checked_here() -> None:
    definitions = load_definitions(QUALIFICATION_ROOT)
    fixtures = definitions["fixtures"]
    assert isinstance(fixtures, dict)
    assert fixtures
    for fixture_id, value in fixtures.items():
        assert isinstance(value, dict), fixture_id
        path = (QUALIFICATION_ROOT / str(value["path"])).resolve()
        assert path.is_relative_to(QUALIFICATION_ROOT.resolve())
        content = path.read_bytes()
        if value["encoding"] == "base64":
            content = base64.b64decode(b"".join(content.split()), validate=True)
        assert len(content) == value["size_bytes"], fixture_id
        assert hashlib.sha256(content).hexdigest() == value["sha256"], fixture_id
        assert isinstance(value.get("provenance"), dict), fixture_id


def test_cube_fixture_generator_is_byte_identical(tmp_path: Path) -> None:
    output = tmp_path / "cube.glb"
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "tools/generate-qualification-cube-glb"),
            str(output),
        ],
        check=True,
    )
    definitions = load_definitions(QUALIFICATION_ROOT)
    fixtures = definitions["fixtures"]
    assert isinstance(fixtures, dict)
    fixture = fixtures["generic-mesh-glb"]
    assert isinstance(fixture, dict)
    fixture_path = fixture["path"]
    assert isinstance(fixture_path, str)
    encoded = (QUALIFICATION_ROOT / fixture_path).read_bytes()
    assert output.read_bytes() == base64.b64decode(
        b"".join(encoded.split()), validate=True
    )


def test_skintokens_derivation_pins_upstream_and_transform() -> None:
    source = (ROOT / "tools/derive-skintokens-rigged-figure").read_text(
        encoding="utf-8"
    )
    assert "d6be85417d3e256861ee733eea6916093a7af7c79c16366181fd8abcaeb38cf5" in source
    assert 'trimesh.__version__ != "5.0.0"' in source
    assert 'force="mesh", process=True' in source


def test_authority_requires_the_generated_catalog(tmp_path: Path) -> None:
    """Without a generated catalog there is nothing to bind: fail closed."""

    with pytest.raises(ValueError, match="run tools/build-catalog-index"):
        AUTHORITY_TOOL["build"](tmp_path)


def test_authority_is_derived_from_the_catalog_and_covers_every_recipe() -> None:
    """Adding a recipe needs no edit to any list, count or generated file."""

    outputs = AUTHORITY_TOOL["build"](generated_root())
    authority = json.loads(
        outputs[f"authorities/{AUTHORITY_TOOL['AUTHORITY_ID']}.json"]
    )
    scheduled = {
        assignment["recipe"]
        for batch in authority["batches"]
        for assignment in batch["assignments"]
    }
    in_scope = {row["key"] for row in authority["recipes"]}
    excluded = set(authority["scope"]["excluded_topology_recipe_keys"])
    on_disk = set()
    for path in (ROOT / "recipes").glob("*.json"):
        identity = read_recipe_document(path)["identity"]
        on_disk.add(f"{identity['publisher']}/{identity['slug']}")
    assert in_scope == scheduled
    assert not in_scope & excluded
    assert in_scope | excluded == on_disk
    assert authority["catalog"]["recipe_count"] == len(on_disk)

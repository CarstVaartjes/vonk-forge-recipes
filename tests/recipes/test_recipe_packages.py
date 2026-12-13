from __future__ import annotations

import copy
import hashlib
import io
import json
import tarfile
from pathlib import Path
from typing import Any

from repo_root import ROOT

from recipe_tooling import catalog_index
from vonk_forge_contracts import RecipeDefinition

TOOL = vars(catalog_index)


def test_full_catalog_packages_are_self_contained(
    built_catalog: tuple[dict[str, Any], Path],
) -> None:
    """Every recipe and Model is in the index, each package holds what its manifest lists,
    and the supplied provenance is recorded as given.

    Determinism is the catalog job's (validate.yml builds twice and diffs the bytes);
    provenance cannot reach a package: ``recipe_package`` takes no commit or time and
    archives with ``mtime=0``, so only the index envelope carries it.
    """

    catalog, package_dir = built_catalog
    assert catalog["kind"] == "recipe-library-index"
    assert catalog["schema_version"] == 2
    assert catalog["source_commit"] == "0" * 40
    assert catalog["updated_at"] == "1970-01-01T00:00:00Z"
    source_models = {
        (
            json.loads(path.read_text())["identity"]["publisher"],
            json.loads(path.read_text())["identity"]["slug"],
        )
        for path in ROOT.joinpath("models").glob("*.json")
    }
    source_recipes = {
        (
            json.loads(path.read_text())["identity"]["publisher"],
            json.loads(path.read_text())["identity"]["slug"],
        )
        for path in ROOT.joinpath("recipes").glob("*.json")
    }
    assert source_models
    assert source_recipes
    assert {
        (
            item["document"]["identity"]["publisher"],
            item["document"]["identity"]["slug"],
        )
        for item in catalog["catalog_entities"]
    } == source_models
    assert {
        (
            item["document"]["identity"]["publisher"],
            item["document"]["identity"]["slug"],
        )
        for item in catalog["recipes"]
    } == source_recipes
    # The output directory holds exactly the packages the index names.
    assert {path.name for path in package_dir.glob("*.tar.gz")} == {
        f"{slug}.tar.gz" for _, slug in source_recipes
    }
    for row in catalog["recipes"]:
        package = row["package"]
        assert row["source_bundle_sha256"] == package["source_bundle_sha256"]
        payload = (package_dir / Path(str(package["path"])).name).read_bytes()
        assert hashlib.sha256(payload).hexdigest() == package["sha256"]
        with tarfile.open(fileobj=io.BytesIO(payload), mode="r:gz") as archive:
            names = archive.getnames()
            assert len(names) == len(set(names))
            assert all(
                not name.startswith("/") and ".." not in name.split("/")
                for name in names
            )
            manifest = json.load(archive.extractfile("manifest.json"))  # pyright: ignore[reportArgumentType]
            assert manifest["schema_version"] == 2
            assert manifest["kind"] == "recipe-package"
            assert manifest["recipe_content_sha256"] == row["content_sha256"]
            assert manifest["package_type"] == "recipe"
            assert manifest["source_bundle_sha256"] == row["source_bundle_sha256"]
            for entry in manifest["files"]:
                member = archive.extractfile(entry["path"]).read()  # pyright: ignore[reportOptionalMemberAccess]
                assert len(member) == entry["size"]
                assert hashlib.sha256(member).hexdigest() == entry["sha256"]


def test_source_bundle_ignores_generated_python_cache_files(tmp_path: Path) -> None:
    context = tmp_path / "context"
    context.mkdir()
    (context / "Dockerfile").write_text("FROM scratch\n")
    cache = context / "__pycache__"
    cache.mkdir()
    (cache / "generated.cpython-313.pyc").write_bytes(b"generated")
    (context / "standalone.pyc").write_bytes(b"generated")
    _archive, files, _digest = TOOL["source_bundle"](context)
    assert [entry["path"] for entry in files] == ["Dockerfile"]


def test_editing_one_recipe_changes_only_that_package(
    built_catalog: tuple[dict[str, Any], Path],
) -> None:
    catalog, package_dir = built_catalog
    rows = catalog["recipes"]
    original = {
        Path(str(row["package"]["path"])).name: (
            package_dir / Path(str(row["package"]["path"])).name
        ).read_bytes()
        for row in rows[:2]
    }
    target = rows[0]
    edited = copy.deepcopy(target["document"])
    edited["provenance"]["attribution"] = [*edited["provenance"]["attribution"], "edit"]
    entities = TOOL["_catalog_entity_documents"]()
    package_bytes, package = TOOL["recipe_package"](
        edited,
        recipe_path=ROOT / str(target["source_path"]),
        entity_documents=entities,
    )
    assert package_bytes != original[Path(str(target["package"]["path"])).name]
    assert (
        package["media_type"] == "application/vnd.vonk-forge.recipe-package.v2+tar+gzip"
    )
    # `recipe_package` renders exactly the one document it is handed, so editing
    # a recipe cannot reach another one: re-rendering an untouched neighbour has
    # to reproduce the bytes `build()` wrote for it. Reading the built archive
    # back would only compare a file with itself. That every package reproduces
    # is the catalog job's double build (validate.yml).
    neighbour = rows[1]
    rebuilt, _metadata = TOOL["recipe_package"](
        neighbour["document"],
        recipe_path=ROOT / str(neighbour["source_path"]),
        entity_documents=entities,
    )
    assert rebuilt == original[Path(str(neighbour["package"]["path"])).name]


def test_every_authored_territorial_restriction_is_published(
    built_catalog: tuple[dict[str, Any], Path],
) -> None:
    actual = {}
    for path in ROOT.joinpath("display/models").glob("*.json"):
        document = json.loads(path.read_text())
        restriction = document["license"].get("territorial_restrictions")
        if restriction is not None:
            actual[document["identity"]["slug"]] = (
                restriction["denied_jurisdictions"],
                restriction["notice"],
            )
    assert actual
    catalog, _ = built_catalog
    published = {}
    for row in catalog["catalog_entities"]:
        document = row["display"]
        restriction = document["license"].get("territorial_restrictions")
        if restriction is not None:
            published[document["identity"]["slug"]] = (
                restriction["denied_jurisdictions"],
                restriction["notice"],
            )
    assert published == actual


def test_packages_contain_metadata_and_sources_but_no_model_or_oci_payloads(
    built_catalog: tuple[dict[str, Any], Path],
) -> None:
    """Model weights and image layers remain separately cached artifacts."""

    catalog, package_dir = built_catalog
    payload_suffixes = {
        ".safetensors",
        ".safetensors.index.json",
        ".bin",
        ".pt",
        ".pth",
        ".ckpt",
        ".onnx",
    }
    for row in catalog["recipes"]:
        package_path = package_dir / Path(str(row["package"]["path"])).name
        with tarfile.open(package_path, mode="r:gz") as archive:
            names = archive.getnames()
        build = row["document"]["execution"].get("build")
        source_context = build["context"]["path"] if build is not None else None
        assert all(
            not any(name.endswith(suffix) for suffix in payload_suffixes)
            for name in names
            if source_context is None or not name.startswith(f"{source_context}/")
        )
        assert all(
            not name.startswith(
                (
                    "image/",
                    "oci/",
                    "weights/",
                    "runtime-distributions/",
                    "patch-bundles/",
                    "execution-harnesses/",
                )
            )
            for name in names
        )


def test_adapter_only_change_is_published_as_new_source_identity(monkeypatch):
    # Guard the actual producer boundary: source repairs must be visible before
    # hydration even when recipe JSON and the set of base images stay identical.

    namespace = TOOL["recipe_package"].__globals__
    document = json.loads(
        (ROOT / "recipes/skintokens-pytorch-single.json").read_bytes()
    )
    original = namespace["_recipe_closure"]
    first_archive, first = TOOL["recipe_package"](document)
    fixtures = [
        name
        for check in RecipeDefinition.model_validate(document).validation.serving.checks
        for name in check.fixture_paths()
    ]
    closure = original(document, TOOL["_catalog_entity_documents"](), fixtures)
    adapter = document["execution"]["build"]["context"]["path"] + "/run.py"
    assert adapter in dict(closure)
    changed = [
        (name, data + b"\n# adapter repair\n" if name == adapter else data)
        for name, data in closure
    ]
    monkeypatch.setitem(namespace, "_recipe_closure", lambda *args: changed)
    second_archive, second = TOOL["recipe_package"](document)
    assert first_archive != second_archive
    assert first["recipe_content_sha256"] == second["recipe_content_sha256"]
    assert first["source_bundle_sha256"] != second["source_bundle_sha256"]

from __future__ import annotations

import copy
import json
import subprocess
import sys
from typing import Any, cast

import pytest
from jsonschema import Draft202012Validator
from pydantic import ValidationError
from repo_root import ROOT

from recipe_tooling.library_checks import (
    validate_library,
)
from vonk_forge_contracts import (
    GitHubLfsSource,
    GitHubReleaseSource,
    ModelDefinition,
    ModelDisplay,
    RecipeDefinition,
    RecipeDisplay,
    RecipeOptionError,
    document_sha256,
    model_display_json_schema,
    model_json_schema,
    read_model,
    read_model_display,
    read_recipe,
    recipe_display_json_schema,
    recipe_json_schema,
)
from vonk_forge_contracts.recipe import (
    MAX_RUNTIME_ARGV_TOKEN_BYTES,
    RecipeJobServingRequest,
    RecipeRuntime,
    RecipeRuntimeArgument,
    RecipeTopology,
    _runtime_argument_tokens,
)
from vonk_forge_contracts.resolver import (
    ContractResolutionError,
    validate_model_references,
    validate_recipe_models,
    validate_recipe_package_paths,
)


def load(name: str) -> dict[str, Any]:
    """Load an unvalidated JSON fixture for contract mutation tests."""

    return json.loads(
        (
            ROOT / "contracts" / "src" / "vonk_forge_contracts" / "examples" / name
        ).read_text()
    )


def test_github_release_source_binds_all_model_files_and_unique_assets() -> None:
    document = cast(Any, load("model-definition.json"))
    document["files"].append(
        {**document["files"][0], "id": "second-file", "path": "second.bin"}
    )
    document["source"] = {
        "provider": "github-release",
        "repository": "https://github.com/valeoai/NAF",
        "release_id": 264676230,
        "assets": [
            {"file_id": item["id"], "asset_id": index + 1}
            for index, item in enumerate(document["files"])
        ],
    }

    model = ModelDefinition.model_validate(document)
    assert isinstance(model.source, GitHubReleaseSource)
    assert model.source.provider == "github-release"
    assert model.source.release_id == 264676230
    baseline_digest = document_sha256(document)
    round_tripped = ModelDefinition.model_validate_json(model.model_dump_json())
    assert isinstance(round_tripped.source, GitHubReleaseSource)

    changed_release = copy.deepcopy(document)
    changed_release["source"]["release_id"] += 1
    assert document_sha256(changed_release) != baseline_digest

    changed_asset = copy.deepcopy(document)
    changed_asset["source"]["assets"][0]["asset_id"] += 100
    assert document_sha256(changed_asset) != baseline_digest

    for mutation in (
        lambda source: source["assets"].pop(),
        lambda source: source["assets"][1].update(
            asset_id=source["assets"][0]["asset_id"]
        ),
        lambda source: source["assets"][0].update(asset_id=0),
        lambda source: source["assets"][0].update(file_id="missing-file"),
        lambda source: source.update(repository="https://github.com/valeoai/NAF/"),
        lambda source: source.update(
            repository="https://github.com.evil.invalid/valeoai/NAF"
        ),
    ):
        invalid = copy.deepcopy(document)
        mutation(invalid["source"])
        with pytest.raises(ValidationError):
            ModelDefinition.model_validate(invalid)

    # The retired field is optional and ignored: a document with or without it
    # validates, so neither shape changes the other's bytes.
    for value in (True, False):
        with_field = copy.deepcopy(document)
        with_field["requires_token"] = value
        ModelDefinition.model_validate(with_field)
    without_field = copy.deepcopy(document)
    without_field.pop("requires_token", None)
    ModelDefinition.model_validate(without_field)


def test_github_lfs_source_example_binds_oid_size_path_and_commit() -> None:
    document = load("model-definition-github-lfs.json")
    model = ModelDefinition.model_validate(document)
    assert isinstance(model.source, GitHubLfsSource)
    assert model.source.provider == "github-lfs"
    assert model.source.revision == "45c03facbf848e0c743091b7d9c17952096ff908"
    assert model.files[0].path == "motionbricks/out/G1-clip.ckpt"
    assert model.files[0].size_bytes == 7761041
    Draft202012Validator(model_json_schema()).validate(document)
    round_tripped = ModelDefinition.model_validate_json(model.model_dump_json())
    assert isinstance(round_tripped.source, GitHubLfsSource)
    changed = copy.deepcopy(document)
    changed["source"]["revision"] = "0" * 40
    assert document_sha256(changed) != document_sha256(document)


def test_github_lfs_source_refuses_what_it_cannot_download() -> None:
    document = load("model-definition-github-lfs.json")
    repository = "source.repository must be a canonical GitHub repository URL"
    empty_sha256 = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    cases = (
        (
            lambda doc: doc["files"][0].update(
                parts=[
                    {"path": "a.part", "sha256": "a" * 64, "size_bytes": 7000000},
                    {"path": "b.part", "sha256": "b" * 64, "size_bytes": 761041},
                ]
            ),
            "file parts are not allowed",
        ),
        (
            lambda doc: doc["files"][0].update(size_bytes=0, sha256=empty_sha256),
            "Git LFS objects are never empty",
        ),
        (
            lambda doc: doc["source"].update(
                repository="https://github.com/NVlabs/GR00T-WholeBodyControl.git"
            ),
            repository,
        ),
        (
            lambda doc: doc["source"].update(
                repository="https://github.com/NVlabs/GR00T-WholeBodyControl/tree/main"
            ),
            repository,
        ),
        (
            lambda doc: doc["source"].update(
                repository="http://github.com/NVlabs/GR00T-WholeBodyControl"
            ),
            repository,
        ),
        (
            lambda doc: doc["source"].update(revision="45c03fac"),
            "should match pattern",
        ),
        (
            lambda doc: doc["source"].update(
                revision="45C03FACBF848E0C743091B7D9C17952096FF908"
            ),
            "should match pattern",
        ),
        (lambda doc: doc["source"].update(release_id=1), "Extra inputs"),
    )
    for mutation, message in cases:
        invalid = copy.deepcopy(document)
        mutation(invalid)
        with pytest.raises(ValidationError, match=message):
            ModelDefinition.model_validate(invalid)


def test_huggingface_source_still_parses_as_the_plain_model_source() -> None:
    model = ModelDefinition.model_validate(load("model-definition.json"))
    assert not isinstance(model.source, GitHubLfsSource | GitHubReleaseSource)


def test_examples_validate_against_the_two_roots_and_generated_schemas() -> None:
    model = load("model-definition.json")
    parsed_model = ModelDefinition.model_validate(model)
    models = {document_sha256(model): parsed_model}
    for name in ("recipe-source-build.json", "recipe-job.json", "recipe-dual.json"):
        recipe = load(name)
        validate_recipe_models(RecipeDefinition.model_validate(recipe), models)
        Draft202012Validator(recipe_json_schema()).validate(recipe)
    Draft202012Validator(model_json_schema()).validate(model)
    assert parsed_model.kind == "model"
    parsed_display = ModelDisplay.model_validate(load("model-display.json"))
    assert set(parsed_display.capabilities) == {"image-generation", "text-generation"}
    assert parsed_model.download_bytes == parsed_model.installed_bytes == 1024


def test_display_examples_validate_against_the_generated_display_schemas() -> None:
    examples = ROOT / "contracts/src/vonk_forge_contracts/examples"
    for path in sorted(examples.glob("recipe-display-*.json")):
        Draft202012Validator(recipe_display_json_schema()).validate(
            json.loads(path.read_text())
        )
    for path in sorted(examples.glob("model-display*.json")):
        Draft202012Validator(model_display_json_schema()).validate(
            json.loads(path.read_text())
        )


def test_every_invalid_display_vector_names_its_contract_and_error() -> None:
    invalid = ROOT / "contracts/src/vonk_forge_contracts/examples/invalid"
    vectors = sorted(
        path
        for path in invalid.glob("*.json")
        if not path.name.endswith(".expect.json")
    )
    assert vectors
    for path in vectors:
        expect = json.loads(path.with_suffix(".expect.json").read_text())
        assert (
            {"contract", "error_contains"}
            <= set(expect)
            <= {
                "contract",
                "error_contains",
                "producer_only",
            }
        ), path.name
        assert expect["error_contains"], path.name
    # The generated schemas also refuse what a display may never carry.
    runtime = json.loads((invalid / "recipe-display-with-runtime.json").read_text())
    with pytest.raises(Exception, match="runtime"):
        Draft202012Validator(recipe_display_json_schema()).validate(runtime)
    kind = json.loads((invalid / "recipe-display-kind-recipe.json").read_text())
    with pytest.raises(Exception, match="recipe-display"):
        Draft202012Validator(recipe_display_json_schema()).validate(kind)


def test_model_manifest_deduplicates_download_projection_and_rejects_conflicting_size() -> (
    None
):
    document = load("model-definition.json")
    document["files"] = [
        *document["files"],
        {
            **document["files"][0],
            "id": "config",
            "path": "config.json",
        },
    ]
    parsed = ModelDefinition.model_validate(document)
    assert parsed.installed_bytes == 2048
    assert parsed.download_bytes == 1024
    document["files"][1]["size_bytes"] = 2048
    with pytest.raises(ValidationError, match="same size"):
        ModelDefinition.model_validate(document)


def test_zero_byte_model_file_requires_the_empty_content_digest() -> None:
    document = load("model-definition.json")
    document["files"] = [
        {
            **document["files"][0],
            "size_bytes": 0,
            "sha256": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
        }
    ]
    ModelDefinition.model_validate(document)
    document["files"][0]["sha256"] = "0" * 64
    with pytest.raises(ValidationError, match="zero-byte"):
        ModelDefinition.model_validate(document)


def _split_document() -> dict[str, Any]:
    document = load("model-definition.json")
    whole = document["files"][0]
    whole["size_bytes"] = 30
    whole["parts"] = [
        {
            "path": f"{whole['path']}.part{index:02d}",
            "sha256": "a" * 64,
            "size_bytes": 10,
        }
        for index in range(3)
    ]
    return document


def test_model_file_parts_describe_one_whole_file_split_at_the_source() -> None:
    document = _split_document()
    parsed = ModelDefinition.model_validate(document)
    assert parsed.files[0].parts is not None
    assert [part.size_bytes for part in parsed.files[0].parts] == [10, 10, 10]
    assert (
        parsed.installed_bytes
        == parsed.download_bytes
        == 30 + sum(item.size_bytes for item in parsed.files[1:])
    )
    # Documents without parts are unchanged: the field is omitted, never null.
    plain = load("model-definition.json")
    assert "parts" not in plain["files"][0]
    assert (
        "parts"
        not in ModelDefinition.model_validate(plain).model_dump(
            mode="json", exclude_none=True
        )["files"][0]
    )


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda f: f.update(parts=f["parts"][:1]), "at least 2"),
        (lambda f: f["parts"][1].update(path=f["parts"][0]["path"]), "unique"),
        (lambda f: f["parts"][0].update(path=f["path"]), "differ from the file path"),
        (lambda f: f["parts"][0].update(path="../escape"), "traversal"),
        (lambda f: f["parts"][0].update(path="/abs"), "relative"),
        (lambda f: f["parts"][0].update(size_bytes=11), "add up"),
        (lambda f: f["parts"][0].update(size_bytes=0), "greater than or equal to 1"),
        (lambda f: f["parts"][0].update(sha256="xyz"), "pattern"),
        (lambda f: f["parts"][0].update(extra=1), "Extra inputs"),
    ],
)
def test_model_file_parts_reject_invalid_shapes(mutate, message) -> None:
    document = _split_document()
    mutate(document["files"][0])
    with pytest.raises(ValidationError, match=message):
        ModelDefinition.model_validate(document)


def test_github_release_sources_do_not_take_file_parts() -> None:
    document = load("model-definition.json")
    document["files"][0]["parts"] = [
        {"path": "a.part00", "sha256": "a" * 64, "size_bytes": 1},
        {
            "path": "a.part01",
            "sha256": "b" * 64,
            "size_bytes": document["files"][0]["size_bytes"] - 1,
        },
    ]
    document["source"] = {
        "provider": "github-release",
        "repository": "https://github.com/o/r",
        "release_id": 1,
        "assets": [{"file_id": document["files"][0]["id"], "asset_id": 2}],
    }
    document["requires_token"] = False
    with pytest.raises(ValidationError, match="publish whole assets"):
        ModelDefinition.model_validate(document)


def test_model_file_part_paths_must_not_collide_across_the_manifest() -> None:
    document = _split_document()
    other = {
        "id": "other",
        "path": "other.bin",
        "sha256": "c" * 64,
        "size_bytes": 5,
        "roles": ["weights"],
    }
    document["files"].append(other)
    document["files"][0]["parts"][0]["path"] = other["path"]
    with pytest.raises(ValidationError, match="differ from every file path"):
        ModelDefinition.model_validate(document)
    document = _split_document()
    second = {
        **document["files"][0],
        "id": "second",
        "path": "second.bin",
        "sha256": "b" * 64,
    }
    document["files"].append(second)
    with pytest.raises(ValidationError, match="unique across the manifest"):
        ModelDefinition.model_validate(document)


def test_model_selection_accepts_large_but_bounded_shard_manifests() -> None:
    recipe = load("recipe-source-build.json")
    recipe["models"][0]["files"] = [
        {
            **recipe["models"][0]["files"][0],
            "id": f"file-{index}",
            "file_id": f"file-{index}",
        }
        for index in range(4096)
    ]
    RecipeDefinition.model_validate(recipe)
    recipe["models"][0]["files"].append(
        {**recipe["models"][0]["files"][0], "id": "overflow", "file_id": "overflow"}
    )
    with pytest.raises(ValidationError, match="at most 4096"):
        RecipeDefinition.model_validate(recipe)


def test_capabilities_are_a_closed_set_of_unique_names() -> None:
    document = load("model-display.json")
    document["capabilities"].append("a-capability-from-a-newer-catalog")
    for read in (ModelDisplay.model_validate, read_model_display):
        with pytest.raises(ValidationError, match="a-capability-from-a-newer"):
            read(document)
    document["capabilities"][-1] = "ocr"
    ModelDisplay.model_validate(document)
    document["capabilities"].append("image-generation")
    with pytest.raises(ValidationError, match="unique"):
        ModelDisplay.model_validate(document)


def test_model_and_recipe_are_strict_and_reject_wrong_types_or_extra_fields() -> None:
    model = load("model-definition.json")
    model["requires_token"] = 0
    with pytest.raises(ValidationError):
        ModelDefinition.model_validate(model)
    recipe = load("recipe-source-build.json")
    for field in ("schema_version", "unexpected"):
        invalid = copy.deepcopy(recipe)
        invalid[field] = 2
        with pytest.raises(ValidationError):
            RecipeDefinition.model_validate(invalid)


def test_readers_ignore_fields_a_newer_minor_contract_added() -> None:
    model = load("model-definition.json")
    recipe = load("recipe-source-build.json")
    model["added_later"] = {"any": "shape"}
    recipe["topology"]["added_later"] = True
    assert read_model(model).identity.slug == "synthetic-tiny-fp16"
    assert read_recipe(recipe).identity.slug == "synthetic-tiny-build"
    with pytest.raises(ValidationError):
        RecipeDefinition.model_validate(recipe)


def test_document_digest_hashes_the_published_json_not_a_parse() -> None:
    document = load("model-definition.json")
    digest = document_sha256(document)
    reordered = dict(reversed(list(document.items())))
    assert document_sha256(reordered) == digest
    extended = {**document, "added_later": 1}
    assert read_model(extended) == read_model(document)
    assert document_sha256(extended) != digest
    with pytest.raises(TypeError):
        document_sha256(cast(Any, ModelDefinition.model_validate(document)))


def test_topology_derives_mode_fabric_and_stop_order() -> None:
    single = RecipeDefinition.model_validate(load("recipe-source-build.json"))
    dual = RecipeDefinition.model_validate(load("recipe-dual.json"))
    assert (single.topology.mode, single.topology.world_size) == ("single", 1)
    assert single.topology.fabric_connectivity == "none"
    assert single.topology.fabric_minimum_bandwidth_mbps == 0
    assert (dual.topology.mode, dual.topology.world_size) == ("distributed", 2)
    assert dual.topology.fabric_connectivity == "connected"
    assert dual.topology.fabric_minimum_bandwidth_mbps > 0
    assert dual.topology.start_order == ["worker", "entrypoint"]
    assert dual.topology.stop_order == ["entrypoint", "worker"]


def test_fabric_ring_defaults_off_round_trips_and_needs_four_nodes() -> None:
    four = json.loads(
        (
            ROOT
            / "recipes"
            / "deepseek-v4-1-flash-1017-exl3-4bpw-bertholomus-tensorfold-four.json"
        ).read_text()
    )["topology"]
    assert four["node_count"] == 4
    assert RecipeTopology.model_validate(four).fabric_ring is False
    ring = {**four, "fabric_ring": True}
    assert RecipeTopology.model_validate(ring).model_dump(mode="json") == ring
    triangle = {**four, "node_count": 3, "fabric_ring": True}
    with pytest.raises(ValidationError, match="fabric_ring"):
        RecipeTopology.model_validate(triangle)


def test_runtime_settings_are_checked_against_the_active_settings_variant() -> None:
    job = json.loads(
        (
            ROOT / "contracts/src/vonk_forge_contracts/examples/recipe-job.json"
        ).read_text()
    )
    job["runtime"]["arguments"] = [{"name": "context", "setting": "context_tokens"}]
    with pytest.raises(ValidationError, match="unknown setting"):
        RecipeDefinition.model_validate(job)


def test_runtime_arguments_preserve_unfamiliar_names_values_and_order() -> None:
    arguments = [
        {"name": "unknown-option", "value": "value with spaces; $HOME/Δ and {json}"},
        {"name": "unknown-option", "value": "second occurrence"},
        {
            "name": "structured_option",
            "value": {"enabled": True, "items": ["a", 3, 0.25]},
        },
        {"name": "another-option", "value": [False, {"nested": "unchanged"}]},
    ]
    parsed = [RecipeRuntimeArgument.model_validate(argument) for argument in arguments]
    assert [argument.name for argument in parsed] == [
        argument["name"] for argument in arguments
    ]
    assert [argument.model_dump(mode="json") for argument in parsed] == [
        {**argument, "setting": None} for argument in arguments
    ]


def test_runtime_arguments_reject_nul_nonfinite_and_unbounded_values() -> None:
    with pytest.raises(ValidationError, match="NUL"):
        RecipeRuntimeArgument.model_validate({"name": "--bad\x00name", "value": "ok"})
    for name in ("unknown option", "unknown.option", "--unknown"):
        with pytest.raises(ValidationError):
            RecipeRuntimeArgument.model_validate({"name": name, "value": "ok"})
    with pytest.raises(ValidationError, match="NUL"):
        RecipeRuntimeArgument.model_validate(
            {"name": "--bad", "value": {"key": "bad\x00value"}}
        )
    with pytest.raises(ValidationError, match="finite"):
        RecipeRuntimeArgument.model_validate({"name": "--bad", "value": float("inf")})
    with pytest.raises(ValidationError, match="maximum nesting"):
        RecipeRuntimeArgument.model_validate(
            {"name": "--bad", "value": [[[[[[[[["deep"]]]]]]]]]}
        )
    with pytest.raises(ValidationError, match="maximum UTF-8 size"):
        RecipeRuntimeArgument.model_validate(
            {"name": "--bad", "value": ["x" * 4096] * 20}
        )


def test_runtime_argument_null_placeholder_and_boolean_or_empty_rendering() -> None:
    with pytest.raises(ValidationError, match="exactly one"):
        RecipeRuntimeArgument.model_validate({"name": "literal-null", "value": None})
    setting = RecipeRuntimeArgument.model_validate(
        {"name": "context", "value": None, "setting": "context_tokens"}
    )
    assert _runtime_argument_tokens(setting) == ["--context"]
    assert _runtime_argument_tokens(
        RecipeRuntimeArgument.model_validate({"name": "enabled", "value": True})
    ) == ["--enabled"]
    assert (
        _runtime_argument_tokens(
            RecipeRuntimeArgument.model_validate({"name": "disabled", "value": False})
        )
        == []
    )
    assert _runtime_argument_tokens(
        RecipeRuntimeArgument.model_validate({"name": "empty", "value": ""})
    ) == ["--empty", ""]
    assert _runtime_argument_tokens(
        RecipeRuntimeArgument.model_validate(
            {"name": "json", "value": {"z": 1, "a": "x"}}
        )
    ) == ["--json", '{"a":"x","z":1}']


def test_runtime_argument_utf8_and_rendered_argv_boundaries() -> None:
    exact = "é" * (MAX_RUNTIME_ARGV_TOKEN_BYTES // len("é".encode()))
    assert len(exact.encode("utf-8")) == MAX_RUNTIME_ARGV_TOKEN_BYTES
    assert (
        RecipeRuntimeArgument.model_validate({"name": "utf8", "value": exact}).value
        == exact
    )
    with pytest.raises(ValidationError, match="maximum UTF-8 size"):
        RecipeRuntimeArgument.model_validate({"name": "utf8", "value": exact + "é"})

    arguments = [
        {"name": f"option-{index}", "value": "x" * MAX_RUNTIME_ARGV_TOKEN_BYTES}
        for index in range(15)
    ]
    runtime = RecipeRuntime.model_validate(
        {
            "engine": "engine",
            "entrypoint": ["launcher"],
            "arguments": arguments,
            "environment": [],
            "lifecycle": {"stop_timeout_seconds": 1},
        }
    )
    assert len(runtime.arguments) == 15
    with pytest.raises(ValidationError, match="maximum rendered size"):
        RecipeRuntime.model_validate(
            {
                "engine": "engine",
                "entrypoint": ["launcher"],
                "arguments": [
                    *arguments,
                    {"name": "last", "value": "x" * MAX_RUNTIME_ARGV_TOKEN_BYTES},
                ],
                "environment": [],
                "lifecycle": {"stop_timeout_seconds": 1},
            }
        )


def test_environment_has_no_count_cap_authored_or_merged() -> None:
    environment = [{"name": f"VAR_{i}", "value": "x"} for i in range(2000)]
    runtime = RecipeRuntime.model_validate(
        {
            "engine": "engine",
            "entrypoint": ["launcher"],
            "arguments": [],
            "environment": environment,
            "lifecycle": {"stop_timeout_seconds": 1},
        }
    )
    assert len(runtime.environment) == 2000
    document = _recipe_with_options()
    document["options"][0]["choices"][1]["env"] = {f"OPT_{i}": "1" for i in range(2000)}
    chosen = RecipeDefinition.model_validate(document).with_option_choices(
        {"verification": "adaptive"}
    )
    assert len(chosen.runtime.environment) >= 2000


def test_entrypoint_allows_shell_punctuation_and_rejects_nul() -> None:
    runtime = {
        "engine": "engine",
        "entrypoint": ["launcher", "value with spaces; $HOME/Δ", '{"json": true}'],
        "arguments": [],
        "environment": [],
        "lifecycle": {"stop_timeout_seconds": 1},
    }
    assert RecipeRuntime.model_validate(runtime).entrypoint[1] == (
        "value with spaces; $HOME/Δ"
    )
    runtime["entrypoint"] = ["launcher", "bad\x00value"]
    with pytest.raises(ValidationError, match="NUL"):
        RecipeRuntime.model_validate(runtime)


def test_output_cap_requires_a_positive_integer() -> None:
    recipe = load("recipe-source-build.json")
    recipe["validation"]["serving"]["checks"][0]["request"]["body"]["max_tokens"] = 0
    with pytest.raises(ValidationError, match="positive"):
        RecipeDefinition.model_validate(recipe)


def test_job_serving_request_is_filesystem_fixture_binding() -> None:
    request = RecipeJobServingRequest.model_validate(
        {"transport": "job", "fixture": "prompt", "output_slot": "image"}
    )
    assert request.input_slots == {}
    for invalid in (
        {"fixture": "../secret"},
        {"fixture": "prompt", "output_path": "/outputs"},
    ):
        with pytest.raises(ValidationError):
            RecipeJobServingRequest.model_validate(
                {"transport": "job", "output_slot": "image", **invalid}
            )


def test_job_serving_bindings_match_declared_interface_slots() -> None:
    job = load("recipe-job.json")
    request = job["validation"]["serving"]["checks"][0]["request"]
    request["output_slot"] = "missing"
    with pytest.raises(ValidationError, match="output_slot"):
        RecipeDefinition.model_validate(job)

    job = load("recipe-job.json")
    request = job["validation"]["serving"]["checks"][0]["request"]
    request.update(input_slots={"prompt": "prompt"})
    with pytest.raises(ValidationError, match="interface input"):
        RecipeDefinition.model_validate(job)

    job["interfaces"][0]["input"] = {
        "required": True,
        "media_types": ["text/plain"],
        "max_bytes": 1024,
        "slots": [
            {
                "id": "prompt",
                "label": "Prompt",
                "description": "Synthetic prompt",
                "media_types": ["text/plain"],
                "extensions": [".txt"],
                "min_files": 1,
                "max_files": 1,
                "max_file_bytes": 1024,
                "max_total_bytes": 1024,
            }
        ],
    }
    RecipeDefinition.model_validate(job)
    request["input_slots"] = {"unknown": "prompt"}
    with pytest.raises(ValidationError, match="input slot"):
        RecipeDefinition.model_validate(job)


def test_vision_checks_require_image_content_and_applicable_assertions() -> None:
    recipe = load("recipe-source-build.json")
    RecipeDefinition.model_validate(recipe)
    recipe["validation"]["serving"]["checks"][0]["request"]["body"]["messages"][0][
        "content"
    ] = "text only"
    with pytest.raises(ValidationError, match="image_url"):
        RecipeDefinition.model_validate(recipe)

    recipe = load("recipe-source-build.json")
    recipe["validation"]["serving"]["checks"][0]["assertions"].append(
        "completion.nonempty"
    )
    with pytest.raises(ValidationError, match="applicable"):
        RecipeDefinition.model_validate(recipe)


def test_build_network_hosts_are_unique_and_empty_means_offline() -> None:
    recipe = load("recipe-source-build.json")
    network = recipe["execution"]["build"]["network"]
    assert network["hosts"] == []
    network["hosts"] = ["registry.example"]
    RecipeDefinition.model_validate(recipe)
    network["hosts"] = ["registry.example", "registry.example"]
    with pytest.raises(ValidationError, match="unique"):
        RecipeDefinition.model_validate(recipe)
    network.update(hosts=[], mode="none")
    with pytest.raises(ValidationError):
        RecipeDefinition.model_validate(recipe)


def test_job_fixture_is_required_to_be_in_the_self_contained_package() -> None:
    recipe = RecipeDefinition.model_validate(
        json.loads(
            (
                ROOT / "contracts/src/vonk_forge_contracts/examples/recipe-job.json"
            ).read_text()
        )
    )
    validate_recipe_package_paths(recipe, ["blank", "context.tar", "Dockerfile"])
    with pytest.raises(ValueError, match="blank"):
        validate_recipe_package_paths(recipe, ["context.tar", "Dockerfile"])


def test_source_build_closure_requires_context_dockerfile_and_patches() -> None:
    recipe = RecipeDefinition.model_validate(
        json.loads(
            (
                ROOT
                / "contracts/src/vonk_forge_contracts/examples/recipe-source-build.json"
            ).read_text()
        )
    )
    validate_recipe_package_paths(recipe, ["context.tar", "Dockerfile"])
    with pytest.raises(ValueError, match="context.tar"):
        validate_recipe_package_paths(recipe, ["Dockerfile"])


def _validate_recipe_against(
    recipe_document: dict[str, Any], digest: str, model: ModelDefinition
) -> None:
    candidate = RecipeDefinition.model_validate(recipe_document)
    validate_recipe_models(candidate, {digest: model})


def test_pure_model_resolver_binds_identity_version_file_and_selector_digest() -> None:
    model_document = load("model-definition.json")
    model = ModelDefinition.model_validate(model_document)
    recipe_document = load("recipe-source-build.json")
    digest = document_sha256(model_document)
    recipe_document["models"][0]["model"]["content_sha256"] = digest
    recipe = RecipeDefinition.model_validate(recipe_document)
    validate_recipe_models(recipe, {digest: model})

    for mutation in (
        lambda value: value["models"][0]["model"].update(publisher="wrong-owner"),
        lambda value: value["models"][0]["model"].update(content_sha256="f" * 64),
        lambda value: value["models"][0]["files"][0].update(file_id="missing"),
    ):
        invalid = copy.deepcopy(recipe_document)
        mutation(invalid)
        with pytest.raises((ValidationError, ValueError)):
            _validate_recipe_against(invalid, digest, model)
    changed_model = copy.deepcopy(model_document)
    changed_model["files"][0]["sha256"] = "a" * 64
    changed = ModelDefinition.model_validate(changed_model)
    with pytest.raises(ValueError, match="digest does not match"):
        validate_recipe_models(recipe, {document_sha256(changed_model): changed})


def test_checked_in_schemas_are_generated_from_the_same_models() -> None:
    assert (
        json.loads(
            (
                ROOT
                / "contracts/src/vonk_forge_contracts/schema/model-definition-v5.schema.json"
            ).read_text()
        )
        == model_json_schema()
    )
    assert (
        json.loads(
            (
                ROOT
                / "contracts/src/vonk_forge_contracts/schema/recipe-definition-v5.schema.json"
            ).read_text()
        )
        == recipe_json_schema()
    )
    result = subprocess.run(
        [sys.executable, "tools/generate-contract-schemas", "--check"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_model_references_resolve_and_reject_swapped_digest() -> None:
    target_document = load("model-definition.json")
    target_document["identity"]["slug"] = "synthetic-target"
    target_document["identity"]["model"]["slug"] = "synthetic-target"
    target_digest = document_sha256(target_document)
    target = ModelDefinition.model_validate(target_document)
    source_document = load("model-definition.json")
    source_document["dependencies"] = [
        {
            "kind": "model",
            "publisher": target.identity.publisher,
            "slug": target.identity.slug,
            "content_sha256": target_digest,
        }
    ]

    def models() -> dict[str, ModelDefinition]:
        source = ModelDefinition.model_validate(source_document)
        return {document_sha256(source_document): source, target_digest: target}

    validate_model_references(models())
    source_document["dependencies"][0]["content_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="digest does not match"):
        validate_model_references(models())


def test_model_license_accepts_typed_territorial_restrictions() -> None:
    document = load("model-display.json")
    document["license"]["territorial_restrictions"] = {
        "denied_jurisdictions": ["EU", "GB", "KR"],
        "notice": "This license does not apply in the listed jurisdictions.",
    }
    parsed = ModelDisplay.model_validate(document)
    assert parsed.license.territorial_restrictions is not None
    assert parsed.license.territorial_restrictions.denied_jurisdictions == [
        "EU",
        "GB",
        "KR",
    ]


def test_model_license_rejects_duplicate_territories() -> None:
    document = load("model-display.json")
    document["license"]["territorial_restrictions"] = {
        "denied_jurisdictions": ["EU", "EU"],
        "notice": "Duplicate jurisdictions are invalid.",
    }
    with pytest.raises(ValidationError, match="unique jurisdictions"):
        ModelDisplay.model_validate(document)


@pytest.mark.parametrize(
    ("restrictions", "message"),
    [
        (
            {"denied_jurisdictions": ["e1"], "notice": "Invalid code."},
            "string_pattern_mismatch",
        ),
        (
            {"denied_jurisdictions": ["EU"], "notice": ""},
            "String should have at least 1 character",
        ),
    ],
)
def test_model_license_rejects_invalid_territorial_restrictions(
    restrictions: dict[str, object], message: str
) -> None:
    document = load("model-display.json")
    document["license"]["territorial_restrictions"] = restrictions
    with pytest.raises(ValidationError, match=message):
        ModelDisplay.model_validate(document)


def _recipe_with_options() -> dict[str, Any]:
    document = cast(Any, load("recipe-dual.json"))
    document["options"] = [
        {
            "name": "verification",
            "label": "Verification",
            "help": "How many drafted tokens are verified per step.",
            "choices": [
                {
                    "value": "standard",
                    "label": "Standard",
                    "help": "Verify every drafted token.",
                    "default": True,
                },
                {
                    "value": "adaptive",
                    "label": "Adaptive",
                    "help": "Verify a per-step prefix.",
                    "args": [{"name": "speculative-length", "value": 4}],
                    "env": {"ADAPTIVE": "1"},
                },
            ],
        }
    ]
    return document


def test_recipe_options_are_optional_and_older_readers_ignore_them() -> None:
    document = _recipe_with_options()
    recipe = RecipeDefinition.model_validate(document)
    assert recipe.resolve_options() == {"verification": "standard"}
    plain = cast(Any, load("recipe-dual.json"))
    assert RecipeDefinition.model_validate(plain).options == []
    assert read_recipe({**plain, "future_field": 1}).options == []


@pytest.mark.parametrize(
    "mutate",
    [
        lambda o: o["choices"][1].update(default=True),
        lambda o: o["choices"][0].update(default=False),
        lambda o: o["choices"][1].update(value="standard"),
        lambda o: o["choices"][1]["args"][0].update(value=None, setting="missing"),
        lambda o: o["choices"][1]["args"][0].update(name="bad name"),
        lambda o: o["choices"][1]["env"].update({"BAD\x00": "1"}),
        lambda o: o.update(choices=o["choices"][:1]),
    ],
)
def test_recipe_option_definitions_are_validated(mutate: Any) -> None:
    document = _recipe_with_options()
    mutate(document["options"][0])
    with pytest.raises(ValidationError):
        RecipeDefinition.model_validate(document)


def test_option_names_are_unique_and_do_not_share_runtime_changes() -> None:
    document = _recipe_with_options()
    duplicate = copy.deepcopy(document["options"][0])
    document["options"].append(duplicate)
    with pytest.raises(ValidationError):
        RecipeDefinition.model_validate(document)
    other = copy.deepcopy(_recipe_with_options()["options"][0])
    other["name"] = "second"
    document["options"] = [_recipe_with_options()["options"][0], other]
    with pytest.raises(ValidationError):
        RecipeDefinition.model_validate(document)


def test_option_choices_replace_or_append_and_defaults_fill_in() -> None:

    document = _recipe_with_options()
    base = RecipeDefinition.model_validate(document)
    base_names = [a.name for a in base.runtime.arguments]
    default = base.with_option_choices({})
    assert default.runtime.arguments == base.runtime.arguments
    chosen = base.with_option_choices({"verification": "adaptive"})
    assert chosen.runtime.arguments[-1].name == "speculative-length"
    assert [a.name for a in chosen.runtime.arguments][: len(base_names)] == base_names
    assert ("ADAPTIVE", "1") in {(e.name, e.value) for e in chosen.runtime.environment}
    # An argument the recipe already sets is replaced in place, not repeated.
    document["options"][0]["choices"][1]["args"] = [
        {"name": base_names[0], "value": "replacement"}
    ]
    replaced = RecipeDefinition.model_validate(document).with_option_choices(
        {"verification": "adaptive"}
    )
    assert [a.name for a in replaced.runtime.arguments] == base_names
    assert replaced.runtime.arguments[0].value == "replacement"
    with pytest.raises(RecipeOptionError):
        base.resolve_options({"verification": "nope"})
    with pytest.raises(RecipeOptionError):
        base.resolve_options({"unknown": "standard"})


def test_a_choice_runs_its_roles_on_the_memory_it_declares() -> None:
    document = load("recipe-option-memory.json")
    recipe = RecipeDefinition.model_validate(document)
    [option] = recipe.options
    [own] = recipe.topology.roles
    images = option.choices[1]
    assert recipe.chosen_role_memory() == {}
    assert recipe.chosen_role_memory({option.name: images.value}) == images.memory
    chosen = recipe.with_option_choices({option.name: images.value})
    assert chosen.topology.roles[0].resources.memory == images.memory[own.name]
    assert chosen.topology.roles[0].resources.disk == own.resources.disk
    default = recipe.with_option_choices({})
    assert default.topology == recipe.topology
    # Two options may not both give one role its memory.
    second = copy.deepcopy(document["options"][0])
    second["name"] = "second"
    for choice in second["choices"]:
        choice.pop("args", None)
    document["options"].append(second)
    RecipeDefinition.model_validate({**document, "options": document["options"][1:]})
    with pytest.raises(ValidationError):
        RecipeDefinition.model_validate(document)


def test_a_document_without_choice_memory_dumps_as_before() -> None:
    document = load("recipe-options.json")
    dumped = RecipeDefinition.model_validate(document).model_dump(
        mode="json", by_alias=True
    )
    assert all(
        "memory" not in choice
        for option in dumped["options"]
        for choice in option["choices"]
    )


def _job_with_knob(knob: dict[str, Any]) -> dict[str, Any]:
    job = load("recipe-job.json")
    job["settings"]["knobs"] = {"num-frames": knob}
    job["runtime"]["arguments"] = [
        a for a in job["runtime"]["arguments"] if a.get("setting") != "style"
    ]
    return job


@pytest.mark.parametrize(
    "knob",
    [
        {"value": 130, "minimum": 13, "maximum": 345, "step": 8},  # off the grid
        {"value": 5, "minimum": 13},  # below minimum
        {"value": 400, "maximum": 345},  # above maximum
        {"value": 13, "step": 8},  # step without minimum
        {"value": 1.5, "minimum": 0, "step": 1},  # step on a float
        {"value": 5, "minimum": 0.5},  # float bound on an integer knob
        {"value": "a", "minimum": 0},  # range on a string
        {"value": True, "minimum": 0},  # a boolean is not numeric
        {"value": 4, "allowed_values": [1, 2]},  # default not allowed
        {"value": 1, "allowed_values": [1, True]},  # True is not an int
        {"value": 1, "allowed_values": [1, 1.0]},  # mixed types
        {"value": 1, "allowed_values": [1]},  # not an enum
        {"value": 1, "allowed_values": [1, 1]},  # not unique
        {"value": 1, "allowed_values": [1, 2], "minimum": 1},  # two owners
    ],
)
def test_job_knob_refuses_inconsistent_declarations(knob: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        RecipeDefinition.model_validate(
            _job_with_knob({"change_effect": "none", **knob})
        )


def test_job_knob_accepts_typed_limits_and_old_plain_knobs() -> None:
    for knob in (
        {"value": 141, "minimum": 13, "maximum": 345, "step": 8},
        {"value": 12.0, "minimum": 1, "maximum": 20.5},
        {"value": "a", "allowed_values": ["a", "b"]},
        {"value": 2, "allowed_values": [2, 4]},
        {"value": True},
    ):
        recipe = RecipeDefinition.model_validate(
            _job_with_knob({"change_effect": "none", **knob})
        )
        assert type(recipe.settings.knobs["num-frames"].value) is type(knob["value"])


def test_library_ingress_refuses_unbound_knobs_and_unknown_display_knobs() -> None:

    job = load("recipe-job.json")
    display = load("recipe-display-job.json")
    ok = RecipeDefinition.model_validate(job)
    validate_library(
        [ok], [], {ok.identity.slug: RecipeDisplay.model_validate(display)}, {}
    )

    def refuse(job: dict[str, Any], display: dict[str, Any], message: str) -> None:
        recipe = RecipeDefinition.model_validate(job)
        with pytest.raises(ContractResolutionError, match=message):
            validate_library(
                [recipe],
                [],
                {recipe.identity.slug: RecipeDisplay.model_validate(display)},
                {},
            )

    unbound = copy.deepcopy(job)
    unbound["runtime"]["arguments"].pop()
    refuse(unbound, display, "exactly one runtime argument")
    twice = copy.deepcopy(job)
    twice["runtime"]["arguments"].append(twice["runtime"]["arguments"][-1])
    refuse(twice, display, "exactly one runtime argument")
    restart = copy.deepcopy(job)
    restart["settings"]["knobs"]["style"]["change_effect"] = "restart"
    refuse(restart, display, "change_effect none")
    serving_display = copy.deepcopy(display)
    serving = load("recipe-source-build.json")
    serving_display["identity"]["slug"] = serving["identity"]["slug"]
    recipe = RecipeDefinition.model_validate(serving)
    with pytest.raises(ContractResolutionError, match="unknown knob num-frames"):
        validate_library(
            [recipe],
            [],
            {recipe.identity.slug: RecipeDisplay.model_validate(serving_display)},
            {},
        )
    stray = copy.deepcopy(display)
    stray["knobs"]["flavour"] = {"label": "Flavour"}
    refuse(job, stray, "unknown knob flavour")


def test_library_ingress_refuses_unknown_or_only_component_bindings() -> None:
    recipe = RecipeDefinition.model_validate(load("recipe-job.json"))

    def check(component_bindings: list[str]) -> None:
        display = load("recipe-display-job.json")
        display["component_bindings"] = component_bindings
        validate_library(
            [recipe],
            [],
            {recipe.identity.slug: RecipeDisplay.model_validate(display)},
            {},
        )

    check([])
    with pytest.raises(ContractResolutionError, match="unknown binding drafter"):
        check(["drafter"])
    with pytest.raises(ContractResolutionError, match="every binding"):
        check(["primary"])

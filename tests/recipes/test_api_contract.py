"""Recipe API facts are their own contract: files, shared vectors, checks, guard."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import pytest
from documents import model_display, recipe, recipe_api, recipe_display
from generated_catalog import generated_root
from jsonschema import Draft202012Validator
from pydantic import ValidationError
from repo_root import ROOT

from recipe_tooling.checks import recipe_api as recipe_api_guard
from recipe_tooling.library_checks import (
    validate_recipe_apis,
)
from recipe_tooling.qualification.api_checks import (
    CONTEXT_ARGUMENTS,
    INPUT_MODALITY_CAPABILITIES,
    RecipeApiError,
    accepted_modalities,
    check_api_models,
    check_recipe_api,
    endpoint_capabilities,
    served_capabilities,
)
from recipe_tooling.qualification.recipe_source import read_recipe_document
from vonk_forge_contracts import (
    CapabilityName,
    RecipeApi,
    RecipeDefinition,
    UnrecognisedApiBlock,
    document_sha256,
    published_json,
    read_recipe_api,
    recipe_api_json_schema,
)
from vonk_forge_contracts.api import (
    ApiTokenArgument,
    AudioTranscriptionApi,
    ChatApi,
    DecisionApi,
)
from vonk_forge_contracts.resolver import (
    ContractResolutionError,
)
from vonk_forge_contracts.unrecognised import read_context

EXAMPLES = ROOT / "contracts/src/vonk_forge_contracts/examples"
INVALID = EXAMPLES / "invalid"
APIS = sorted((ROOT / "api/recipes").glob("*.json"))
GUARD = vars(recipe_api_guard)


def _json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def test_the_backfill_proves_each_shape() -> None:
    assert {path.stem for path in APIS} >= {
        "glm-5-3-flash-exl3-dflash2-tensorfold-mia-dual",
        "deepseek-v4-1-flash-1214-mia-tensorfold-dual",
        "qwen3-8-27b-exl3-dflash2-mia-single",
        "llama-3-1-8b-instruct-fp8-nvidia-trtllm-single",
    }


def test_every_api_document_is_canonical_and_matches_the_schema() -> None:
    """Each file is its contract's published form; its agreement with the recipe is
    ``check-recipe-api``'s, which judges the whole library on every change."""
    schema = Draft202012Validator(recipe_api_json_schema())
    for path in APIS:
        api = recipe_api(path.stem)
        assert published_json(api) == _json(path), path.stem
        assert read_recipe_api(published_json(api)) == api, path.stem
        schema.validate(_json(path))


def test_the_api_document_leaves_the_recipe_untouched() -> None:
    """The recipe has no API field; its digest cannot depend on the sibling."""

    assert "api" not in RecipeDefinition.model_fields


def test_an_orphan_api_document_is_refused() -> None:
    slug = "qwen3-8-27b-exl3-dflash2-mia-single"
    api = recipe_api(slug)
    with pytest.raises(ContractResolutionError):
        validate_recipe_apis(
            [recipe("llama-3-1-8b-instruct-fp8-nvidia-trtllm-single")], {slug: api}
        )
    validate_recipe_apis([recipe(slug)], {slug: api})
    validate_recipe_apis([recipe(slug)], {})


def test_option_vectors_resolve_the_block_in_force() -> None:
    vectors = _json(EXAMPLES / "api-vectors/option-choices.json")
    options = RecipeDefinition.model_validate(_json(EXAMPLES / vectors["recipe"]))
    api = RecipeApi.model_validate(_json(EXAMPLES / vectors["api"]))
    assert vectors["vectors"]
    for vector in vectors["vectors"]:
        applied = api.for_choices(options, vector["choices"])
        assert applied.model_dump(mode="json") == vector["api"], vector["choices"]


def test_an_option_choice_replaces_the_whole_block() -> None:
    document = recipe("glm-5-3-flash-exl3-dflash2-tensorfold-mia-dual")
    api = recipe_api(document.identity.slug)
    default = api.for_choices(document, {})
    text_only = api.for_choices(document, {"images_video": "text-only"})
    seen = accepted_modalities(default)
    assert seen.image
    assert not seen.video
    assert not accepted_modalities(text_only).image
    assert api.for_choices(document, {"drafter": "mtp"}) == default


def _refuse(contract: str, document: dict[str, Any]) -> None:
    if contract == "RecipeApi":
        RecipeApi.model_validate(document)
    elif contract == "check_recipe_api":
        api = RecipeApi.model_validate(document["api"])
        check_recipe_api(RecipeDefinition.model_validate(document["recipe"]), api)
    else:
        raise AssertionError(f"unknown contract {contract!r}")


API_VECTORS = sorted(
    path
    for path in INVALID.glob("recipe-api-*.json")
    if not path.name.endswith(".expect.json")
)


def test_there_are_invalid_vectors_for_each_named_failure() -> None:
    assert {path.stem for path in API_VECTORS} == {
        "recipe-api-context-argument-missing",
        "recipe-api-context-unbound",
        "recipe-api-default-output-names-missing-argument",
        "recipe-api-detection-image-size-above-max",
        "recipe-api-effort-default-not-a-level",
        "recipe-api-embedding-matryoshka-above-native",
        "recipe-api-identity-mismatch",
        "recipe-api-image-with-language-model-only",
        "recipe-api-missing-field",
        "recipe-api-realtime-transcription-with-tools",
        "recipe-api-realtime-voices-without-audio-output",
        "recipe-api-speech-no-voices",
        "recipe-api-transcription-duplicate-format",
        "recipe-api-transcription-file-limit-differs",
        "recipe-api-two-options-carry-blocks",
        "recipe-api-video-duplicate-slots",
        "recipe-api-video-exclude-without-references",
    }


@pytest.mark.parametrize("path", API_VECTORS, ids=lambda path: path.stem)
def test_every_invalid_api_vector_is_refused_with_its_named_error(path: Path) -> None:
    expect = _json(path.with_suffix(".expect.json"))
    with pytest.raises((ValidationError, RecipeApiError, ValueError)) as caught:
        _refuse(expect["contract"], _json(path))
    assert expect["error_contains"] in str(caught.value)


def test_a_block_with_an_unknown_mode_or_extra_field_is_refused() -> None:
    document = _json(EXAMPLES / "recipe-api-source-build.json")
    with pytest.raises(ValidationError):
        RecipeApi.model_validate(
            {**document, "api": {**document["api"], "mode": "rerank"}}
        )
    with pytest.raises(ValidationError):
        RecipeApi.model_validate({**document, "api": {**document["api"], "extra": 1}})
    read_recipe_api({**document, "extra": 1})


def _library(tmp_path: Path, *slugs: str) -> Path:
    for folder in ("recipes", "api/recipes", "models", "display/models"):
        (tmp_path / folder).mkdir(parents=True, exist_ok=True)
    for folder in ("models", "display/models"):
        for path in (ROOT / folder).glob("*.json"):
            shutil.copy(path, tmp_path / folder)
    for slug in slugs:
        shutil.copy(ROOT / f"recipes/{slug}.json", tmp_path / "recipes")
        shutil.copy(ROOT / f"api/recipes/{slug}.json", tmp_path / "api/recipes")
        (tmp_path / "display/recipes").mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / f"display/recipes/{slug}.json", tmp_path / "display/recipes")
        # The launch scripts of the recipe's adapter are where an image's own
        # parser flags live (serving_capabilities reads them).
        execution = read_recipe_document(ROOT / f"recipes/{slug}.json")["execution"]
        context = execution.get("build", {}).get("context", {}).get("path")
        if context and (ROOT / context).is_dir():
            shutil.copytree(ROOT / context, tmp_path / context, dirs_exist_ok=True)
    return tmp_path


def test_the_guard_requires_a_document_on_a_touched_openai_recipe(
    tmp_path: Path,
) -> None:
    slug = "qwen3-8-27b-exl3-dflash2-mia-single"
    root = _library(tmp_path, slug)
    (root / f"api/recipes/{slug}.json").unlink()
    assert GUARD["problems"](root, [slug]) == [f"{slug}: needs api/recipes/{slug}.json"]


def test_the_guard_refuses_a_modality_no_model_declares(tmp_path: Path) -> None:
    slug = "qwen3-8-27b-exl3-dflash2-mia-single"
    root = _library(tmp_path, slug)
    assert GUARD["problems"](root, [slug]) == []
    path = root / f"api/recipes/{slug}.json"
    document = _json(path)
    document["api"]["input_modalities"]["audio"] = True
    path.write_text(json.dumps(document), encoding="utf-8")
    found = GUARD["problems"](root, [slug])
    assert len(found) == 1


def test_the_guard_refuses_an_image_the_model_does_not_declare(tmp_path: Path) -> None:
    slug = "llama-3-1-8b-instruct-fp8-nvidia-trtllm-single"
    root = _library(tmp_path, slug)
    assert GUARD["problems"](root, [slug]) == []
    path = root / f"api/recipes/{slug}.json"
    document = _json(path)
    document["api"]["input_modalities"]["image"] = True
    path.write_text(json.dumps(document), encoding="utf-8")
    found = GUARD["problems"](root, [slug])
    assert len(found) == 1


def test_the_guard_checks_an_option_choice_against_its_own_runtime(
    tmp_path: Path,
) -> None:
    slug = "glm-5-3-flash-exl3-dflash2-tensorfold-mia-dual"
    root = _library(tmp_path, slug)
    assert GUARD["problems"](root, [slug]) == []
    path = root / f"api/recipes/{slug}.json"
    document = _json(path)
    document["option_choices"][0]["api"]["max_input_tokens"] = 2**30
    path.write_text(json.dumps(document), encoding="utf-8")
    found = GUARD["problems"](root, [slug])
    assert len(found) == 1


@pytest.mark.parametrize(
    ("slug", "field", "value"),
    [
        (
            "inkling-2-small-exl3-2-55bpw-mia-tensorfold-dual",
            ("reasoning", "effort", "levels"),
            ["none", "low", "high"],
        ),
        (
            "gemma-4-e2b-it-q8-0-ggml-org-llamacpp-single",
            ("tools", "tool_choice"),
            ["auto", "none", "required"],
        ),
        (
            "glm-5-3-flash-fp4-local-atakann-tensorfold-dual",
            ("default_output_tokens",),
            {"remaining": "context"},
        ),
        (
            "qwen3-8-flash-next-nvfp4-vllm-single",
            ("reasoning", "effort", "levels"),
            ["xhigh", "medium", "low", "deepest"],
        ),
        (
            "glm-5-3-flash-mlx-taussoe-tensorfold-dual",
            ("input_modalities", "image"),
            False,
        ),
    ],
)
def test_the_guard_refuses_a_fact_the_launch_contradicts(
    tmp_path: Path, slug: str, field: tuple[str, ...], value: object
) -> None:
    root = _library(tmp_path, slug)
    assert GUARD["problems"](root, [slug]) == []
    path = root / f"api/recipes/{slug}.json"
    document = _json(path)
    block = document["api"]
    for name in field[:-1]:
        block = block[name]
    block[field[-1]] = value
    path.write_text(json.dumps(document), encoding="utf-8")
    assert GUARD["problems"](root, [slug])


@pytest.mark.parametrize(
    ("slug", "argument"),
    [
        # --parallel 4 gives each slot a share unless --kv-unified pools them.
        ("qwen4-35b-a3b-ud-q6-k-xl-unsloth-llamacpp-single", "kv-unified"),
        # Images reach the model only through the projector.
        ("gemma-4-31b-it-q4-0-ggml-org-llamacpp-single", "mmproj"),
    ],
)
def test_the_guard_refuses_a_llama_cpp_launch_without_an_argument_its_facts_need(
    tmp_path: Path, slug: str, argument: str
) -> None:
    root = _library(tmp_path, slug)
    assert GUARD["problems"](root, [slug]) == []
    path = root / f"recipes/{slug}.json"
    document = _json(path)
    document["runtime"]["arguments"] = [
        entry for entry in document["runtime"]["arguments"] if entry["name"] != argument
    ]
    path.write_text(json.dumps(document), encoding="utf-8")
    assert len(GUARD["problems"](root, [slug])) == 1


def test_the_catalog_index_carries_each_recipes_api_or_null() -> None:

    entries = _json(generated_root() / "catalog-index.json")["recipes"]
    with_api = {
        entry["document"]["identity"]["slug"]: entry["api"]
        for entry in entries
        if entry["api"] is not None
    }
    assert set(with_api) == {path.stem for path in APIS}
    for entry in entries:
        assert "api" in entry
        if entry["api"] is not None:
            assert entry["api"] == _json(
                ROOT / "api/recipes" / f"{entry['document']['identity']['slug']}.json"
            )
            assert entry["content_sha256"] == _json_digest(entry["source_path"])


def _json_digest(source_path: str) -> str:

    return document_sha256(read_recipe_document(ROOT / source_path))


def _chat_api(slug: str, **changes: Any) -> RecipeApi:
    """A complete chat document for ``slug`` with tools and reasoning declared."""

    document = _json(EXAMPLES / "recipe-api-source-build.json")
    context = recipe(slug).settings.model_dump()["context_tokens"]["value"]
    block = {
        **document["api"],
        "max_input_tokens": context,
        "tools": {"kind": "supported", "tool_choice": ["auto"], "parallel_calls": True},
        "reasoning": {"kind": "always-on", "effort": None},
        **changes,
    }
    identity = {"publisher": "vonk-forge", "slug": slug}
    return RecipeApi.model_validate(
        {**document, "identity": identity, "api": block, "option_choices": []}
    )


def _with_effort(effort: dict[str, Any]) -> dict[str, Any]:
    document = _json(EXAMPLES / "recipe-api-source-build.json")
    reasoning = {"kind": "always-on", "effort": effort}
    return {**document, "api": {**document["api"], "reasoning": reasoning}}


def test_a_text_effort_takes_any_string_with_or_without_a_default() -> None:
    for default in ("high", None):
        effort = {
            "kind": "text",
            "via": "chat_template_kwargs",
            "key": "reasoning_strength",
            "default": default,
        }
        document = _with_effort(effort)
        Draft202012Validator(recipe_api_json_schema()).validate(document)
        assert published_json(RecipeApi.model_validate(document)) == document


def test_an_effort_states_its_kind_and_only_that_kind_s_fields() -> None:
    levels = {
        "via": "top_level",
        "key": "reasoning_effort",
        "levels": ["low", "high"],
        "default": "high",
    }
    RecipeApi.model_validate(_with_effort({**levels, "kind": "levels"}))
    for effort in (
        levels,
        {**levels, "kind": "text"},
        {"kind": "text", "via": "top_level", "key": "reasoning_effort"},
        {"kind": "levels", "via": "top_level", "key": "x", "default": "high"},
    ):
        with pytest.raises(ValidationError):
            RecipeApi.model_validate(_with_effort(effort))


def test_the_guard_refuses_tools_and_reasoning_a_trtllm_launch_does_not_enable() -> (
    None
):
    slug = "llama-3-1-8b-instruct-fp8-nvidia-trtllm-single"
    none = {"kind": "none"}
    for changes, refused in (
        ({}, True),
        ({"reasoning": none}, True),
        ({"tools": none}, True),
        ({"tools": none, "reasoning": none}, False),
    ):
        api = _chat_api(slug, **changes)
        assert bool(GUARD["parser_problems"](ROOT, slug, recipe(slug), api)) == refused


@pytest.mark.parametrize(
    "slug",
    [
        "ling-3-0-flash-dspark-sglang-single",
        "qwen3-8-27b-nvfp4-dspark-sglang-single",
        "mimo-v2-6-flash-rl-sglang-mia-dual",
        "deepseek-v4-flash-0731-mia-sparkinfer-single",
        "qwen3-8-flash-next-nvfp4-r0b0tlab-sglang-single",
    ],
)
def test_parsers_set_by_wrappers_and_kit_flags_count_as_served(slug: str) -> None:
    """The guard asks ``serving_capabilities``, which reads adapters and kit flags."""

    assert GUARD["parser_problems"](ROOT, slug, recipe(slug), _chat_api(slug)) == []


def test_a_missing_context_argument_needs_an_explicit_input_limit() -> None:
    slug = "qwen3-8-flash-next-nvfp4-r0b0tlab-sglang-single"
    declared = _chat_api(slug)
    check_recipe_api(recipe(slug), declared)
    bare = recipe(slug).model_copy(
        update={
            "runtime": recipe(slug).runtime.model_copy(
                update={
                    "arguments": [
                        a
                        for a in recipe(slug).runtime.arguments
                        if a.name != "context-length"
                    ]
                }
            )
        }
    )
    check_recipe_api(bare, declared)
    undeclared = _chat_api(slug, max_input_tokens=None)
    with pytest.raises(RecipeApiError):
        check_recipe_api(bare, undeclared)


def _with_choice_limits(api: RecipeApi, value: str, **limits: Any) -> RecipeApi:
    document = api.model_dump(mode="json")
    for entry in document["option_choices"]:
        if entry["value"] == value:
            entry["api"].update(limits)
    return RecipeApi.model_validate(document)


def test_a_choice_that_sets_its_own_window_is_checked_against_it() -> None:
    """tier=bf16-262k launches --max-model-len 262144 over a 1048576 base."""

    slug = "ling-3-2-flash-nvfp4-mtp-tonyd2wild-vllm-four"
    document, api = recipe(slug), recipe_api(slug)
    check_recipe_api(
        document, _with_choice_limits(api, "bf16-262k", max_input_tokens=262144)
    )
    with pytest.raises(RecipeApiError):
        check_recipe_api(
            document, _with_choice_limits(api, "bf16-262k", max_input_tokens=262145)
        )
    with pytest.raises(RecipeApiError):
        check_recipe_api(
            document, _with_choice_limits(api, "bf16-262k", max_input_tokens=None)
        )


def test_default_output_tokens_names_a_runtime_argument() -> None:
    slug = "glm-5-3-flash-exl3-dflash2-tensorfold-mia-dual"
    document = recipe(slug)
    api = recipe_api(slug)
    assert api.api.default_output_tokens.model_dump() == {"argument": "max-tokens"}  # type: ignore[union-attr]
    check_recipe_api(document, api)
    assert isinstance(api.api, ChatApi)
    other = api.model_copy(
        update={
            "api": api.api.model_copy(
                update={"default_output_tokens": ApiTokenArgument(argument="nope")}
            )
        }
    )
    with pytest.raises(RecipeApiError):
        check_recipe_api(document, other)
    # A setting-bound argument resolves through the recipe's settings.
    assert isinstance(api.api, ChatApi)
    bound = api.api.model_copy(
        update={"default_output_tokens": ApiTokenArgument(argument="context")}
    )
    check_recipe_api(document, api.model_copy(update={"api": bound}))


def test_the_synthetic_decision_example_is_checked_like_any_recipe() -> None:
    document = RecipeDefinition.model_validate(_json(EXAMPLES / "recipe-decision.json"))
    api = RecipeApi.model_validate(_json(EXAMPLES / "recipe-api-decision.json"))
    assert api.api.mode == "decision"
    check_recipe_api(document, api)


def test_a_declared_layout_needs_a_serving_check_that_sends_it() -> None:
    document = _json(EXAMPLES / "recipe-decision.json")
    api = RecipeApi.model_validate(_json(EXAMPLES / "recipe-api-decision.json"))
    checks = document["validation"]["serving"]["checks"]
    document["validation"]["serving"]["checks"] = [
        check
        for check in checks
        if "read_kwargs" not in check["request"].get("body", {})
    ]
    with pytest.raises(RecipeApiError):
        check_recipe_api(RecipeDefinition.model_validate(document), api)


def test_refused_request_parameters_are_optional_unique_and_ascii() -> None:
    document = _json(EXAMPLES / "recipe-api-source-build.json")
    default = RecipeApi.model_validate(document)
    assert isinstance(default.api, ChatApi)
    assert default.api.refused_request_parameters == []
    default_api = published_json(default)["api"]
    assert isinstance(default_api, dict)
    assert "refused_request_parameters" not in default_api

    listed = [
        "max_completion_tokens",
        "max_tokens",
        "parallel_tool_calls",
        "temperature",
        "top_p",
        "chat_template_kwargs",
    ]
    accepted_document = {
        **document,
        "api": {**document["api"], "refused_request_parameters": listed},
    }
    accepted = RecipeApi.model_validate(accepted_document)
    assert isinstance(accepted.api, ChatApi)
    assert accepted.api.refused_request_parameters == listed
    Draft202012Validator(recipe_api_json_schema()).validate(published_json(accepted))

    duplicate = {
        **document,
        "api": {
            **document["api"],
            "refused_request_parameters": ["temperature", "temperature"],
        },
    }
    with pytest.raises(
        ValidationError, match="refused_request_parameters must be unique"
    ):
        RecipeApi.model_validate(duplicate)

    for invalid in (
        "",
        " temperature",
        "temperature ",
        "tem perature",
        "temperature\n",
        "temp\u00e9rature",
        "temperature;",
        "-temperature",
        "9temperature",
    ):
        invalid_document = {
            **document,
            "api": {**document["api"], "refused_request_parameters": [invalid]},
        }
        with pytest.raises(ValidationError):
            RecipeApi.model_validate(invalid_document)


def test_the_default_layout_is_never_listed() -> None:
    api = _json(EXAMPLES / "recipe-api-decision.json")
    api["api"]["decision_attention_layouts"] = ["state_sees_own_question"]
    with pytest.raises(ValidationError):
        RecipeApi.model_validate(api)
    del api["api"]["decision_attention_layouts"]
    block = RecipeApi.model_validate(api).api
    assert isinstance(block, DecisionApi)
    assert block.decision_attention_layouts == []


def _audio_example(name: str) -> tuple[RecipeDefinition, RecipeApi]:
    return (
        RecipeDefinition.model_validate(_json(EXAMPLES / f"recipe-{name}.json")),
        RecipeApi.model_validate(_json(EXAMPLES / f"recipe-api-{name}.json")),
    )


@pytest.mark.parametrize("name", ["transcription", "speech"])
def test_the_synthetic_audio_examples_are_checked_like_any_recipe(name: str) -> None:
    document, api = _audio_example(name)
    assert api.api.mode == f"audio_{'speech' if name == 'speech' else 'transcription'}"
    check_recipe_api(document, api)
    assert read_recipe_api(published_json(api)) == api
    Draft202012Validator(recipe_api_json_schema()).validate(published_json(api))


def _silent_model() -> Any:
    slug = recipe("qwen3-8-27b-mia-tensorfold-single").models[0].model.slug
    return model_display(slug).model_copy(
        update={"modalities": ["text"], "capabilities": []}
    )


def test_an_audio_mode_fixes_its_accepted_modality() -> None:
    heard_block = _audio_example("transcription")[1].api
    spoken_block = _audio_example("speech")[1].api
    assert not isinstance(heard_block, UnrecognisedApiBlock)
    assert not isinstance(spoken_block, UnrecognisedApiBlock)
    heard = accepted_modalities(heard_block)
    spoken = accepted_modalities(spoken_block)
    assert (heard.audio, heard.text) == (True, False)
    assert (spoken.audio, spoken.text) == (False, True)


def test_an_audio_block_has_no_endpoints_or_token_fields() -> None:
    for name in ("transcription", "speech"):
        raw = _json(EXAMPLES / f"recipe-api-{name}.json")
        for extra in ("endpoints", "max_input_tokens"):
            with pytest.raises(ValidationError):
                RecipeApi.model_validate({**raw, "api": {**raw["api"], extra: 1}})


def test_a_transcription_route_needs_a_hearing_model() -> None:
    document, api = _audio_example("transcription")
    silent = _silent_model()
    with pytest.raises(RecipeApiError):
        check_api_models(document, api, [silent])
    hearing = silent.model_copy(
        update={"modalities": ["audio"], "capabilities": ["audio-understanding"]}
    )
    check_api_models(document, api, [hearing])


def test_a_speech_route_needs_a_model_that_produces_audio() -> None:
    document, api = _audio_example("speech")
    silent = _silent_model()
    with pytest.raises(RecipeApiError):
        check_api_models(document, api, [silent])
    listed_only = silent.model_copy(
        update={"modalities": ["audio"], "capabilities": ["chat"]}
    )
    with pytest.raises(RecipeApiError):
        check_api_models(document, api, [listed_only])
    speaking = silent.model_copy(
        update={"modalities": ["audio"], "capabilities": ["audio-generation"]}
    )
    check_api_models(document, api, [speaking])


def test_vllm_audio_limits_are_checked_only_where_the_recipe_sets_them() -> None:
    document, api = _audio_example("transcription")
    assert isinstance(api.api, AudioTranscriptionApi)
    longer = api.model_copy(
        update={"api": api.api.model_copy(update={"max_audio_seconds": 3600})}
    )
    with pytest.raises(RecipeApiError):
        check_recipe_api(document, longer)
    unset = document.model_copy(
        update={"runtime": document.runtime.model_copy(update={"environment": []})}
    )
    check_recipe_api(unset, longer)


def test_an_engine_upload_limit_above_the_edge_bound_states_the_edge_bound() -> None:
    document, api = _audio_example("transcription")
    assert isinstance(api.api, AudioTranscriptionApi)
    larger = document.model_copy(
        update={
            "runtime": document.runtime.model_copy(
                update={
                    "environment": [
                        item.model_copy(update={"value": "700"})
                        if item.name == "VLLM_MAX_AUDIO_CLIP_FILESIZE_MB"
                        else item
                        for item in document.runtime.environment
                    ]
                }
            )
        }
    )
    edge = api.model_copy(
        update={"api": api.api.model_copy(update={"max_file_bytes": 268_435_456})}
    )
    check_recipe_api(larger, edge)
    with pytest.raises(RecipeApiError):
        check_recipe_api(larger, api)


def test_a_decision_recipe_cannot_serve_an_audio_block() -> None:
    decision = RecipeDefinition.model_validate(_json(EXAMPLES / "recipe-decision.json"))
    for name in ("transcription", "speech"):
        raw = _json(EXAMPLES / f"recipe-api-{name}.json")
        raw["identity"] = decision.identity.model_dump()
        with pytest.raises(RecipeApiError):
            check_recipe_api(decision, RecipeApi.model_validate(raw))


def _embedding_example() -> tuple[RecipeDefinition, RecipeApi]:
    return (
        RecipeDefinition.model_validate(_json(EXAMPLES / "recipe-embedding.json")),
        RecipeApi.model_validate(_json(EXAMPLES / "recipe-api-embedding.json")),
    )


def test_the_synthetic_embedding_example_is_checked_like_any_recipe() -> None:
    document, api = _embedding_example()
    assert api.api.mode == "embedding"
    check_recipe_api(document, api)
    assert read_recipe_api(published_json(api)) == api
    Draft202012Validator(recipe_api_json_schema()).validate(published_json(api))


def test_an_embedding_block_takes_text_and_has_no_endpoints() -> None:
    raw = _json(EXAMPLES / "recipe-api-embedding.json")
    modalities = {**raw["api"]["input_modalities"], "text": False}
    with pytest.raises(ValidationError):
        RecipeApi.model_validate(
            {**raw, "api": {**raw["api"], "input_modalities": modalities}}
        )
    with pytest.raises(ValidationError):
        RecipeApi.model_validate({**raw, "api": {**raw["api"], "endpoints": ["x"]}})
    with pytest.raises(ValidationError):
        RecipeApi.model_validate(
            {**raw, "api": {**raw["api"], "encoding_formats": ["float", "float"]}}
        )


def test_a_recipe_kind_serves_only_its_modes() -> None:
    embedding, _ = _embedding_example()
    chat = RecipeDefinition.model_validate(_json(EXAMPLES / "recipe-source-build.json"))
    raw = _json(EXAMPLES / "recipe-api-embedding.json")
    raw["identity"] = chat.identity.model_dump()
    with pytest.raises(RecipeApiError):
        check_recipe_api(chat, RecipeApi.model_validate(raw))
    chat_api = RecipeApi.model_validate(
        _json(EXAMPLES / "recipe-api-source-build.json")
    )
    chat_api = chat_api.model_copy(update={"identity": embedding.identity})
    with pytest.raises(RecipeApiError):
        check_recipe_api(embedding, chat_api)


def test_an_embedding_route_needs_an_embedding_model() -> None:
    document, api = _embedding_example()
    silent = _silent_model()
    with pytest.raises(RecipeApiError):
        check_api_models(document, api, [silent])
    embedding = silent.model_copy(
        update={"modalities": ["text", "embeddings"], "capabilities": ["embedding"]}
    )
    check_api_models(document, api, [embedding])


def _detection_example() -> tuple[RecipeDefinition, dict[str, Any]]:
    return (
        RecipeDefinition.model_validate(_json(EXAMPLES / "recipe-detection.json")),
        _json(EXAMPLES / "recipe-api-detection.json"),
    )


def test_a_detection_route_needs_a_model_with_its_task_capability() -> None:
    document, raw = _detection_example()
    pose = RecipeApi.model_validate(raw)
    silent = _silent_model()

    def shown(capability: str) -> Any:
        return silent.model_copy(
            update={"modalities": ["image"], "capabilities": [capability]}
        )

    with pytest.raises(RecipeApiError):
        check_api_models(document, pose, [shown("object-detection")])
    check_api_models(document, pose, [shown("pose-estimation")])
    detect = RecipeApi.model_validate({**raw, "api": {**raw["api"], "task": "detect"}})
    check_api_models(document, detect, [shown("object-detection")])


def test_a_detection_route_serves_detection_not_image_understanding() -> None:
    _, raw = _detection_example()
    served = served_capabilities(
        [CapabilityName.POSE_ESTIMATION], RecipeApi.model_validate(raw)
    )
    assert served == (CapabilityName.POSE_ESTIMATION,)


def test_an_audio_file_limit_stays_within_the_edge_bound() -> None:
    raw = _json(EXAMPLES / "recipe-api-transcription.json")
    with pytest.raises(ValidationError):
        RecipeApi.model_validate(
            {**raw, "api": {**raw["api"], "max_file_bytes": 268_435_457}}
        )


def test_image_input_has_one_capability_name() -> None:
    assert INPUT_MODALITY_CAPABILITIES["image"] == "image-understanding"


@pytest.mark.parametrize(
    ("modality", "capability"), sorted(INPUT_MODALITY_CAPABILITIES.items())
)
def test_an_accepted_input_modality_needs_its_understanding_capability(
    modality: str, capability: str
) -> None:
    """A Model that lists the modality without the capability does not satisfy it."""

    slug = "qwen3-8-27b-mia-tensorfold-single"
    document = recipe(slug)
    raw = _json(ROOT / "api" / "recipes" / f"{slug}.json")
    raw["api"]["input_modalities"][modality] = True
    api = RecipeApi.model_validate(raw)
    shown = [model_display(s.model.slug) for s in document.models]
    complete = [
        d.model_copy(
            update={
                "modalities": sorted({*d.modalities, modality}),
                "capabilities": sorted({*d.capabilities, capability}),
            }
        )
        for d in shown
    ]
    check_api_models(document, api, complete)
    listed_only = [
        d.model_copy(
            update={
                "modalities": sorted({*d.modalities, modality}),
                "capabilities": [c for c in d.capabilities if c != capability],
            }
        )
        for d in shown
    ]
    with pytest.raises(RecipeApiError):
        check_api_models(document, api, listed_only)


def test_exllamav3_context_arguments_name_per_request_context_only() -> None:

    row = CONTEXT_ARGUMENTS["exllamav3"]
    # TabbyAPI's cache-size is the shared KV pool, not a request's context.
    assert "cache-size" not in row
    # The memory estimator reads row[0]; Mia's cache_size is its context.
    assert row[0] == "cache_size"


def _served_check(
    slug: str, environment: dict[str, str] | None = None, **inputs: bool
) -> None:
    document = recipe(slug)
    if environment:
        runtime = document.model_dump(mode="json")["runtime"]
        runtime["environment"] += [
            {"name": k, "value": v} for k, v in environment.items()
        ]
        document = RecipeDefinition.model_validate(
            {**document.model_dump(mode="json"), "runtime": runtime}
        )
    raw = _json(ROOT / "api" / "recipes" / f"{slug}.json")
    for block in [raw["api"], *(c["api"] for c in raw["option_choices"])]:
        block["input_modalities"].update(inputs)
    marked = recipe_display(slug)
    shown = [
        model_display(s.model.slug) for s in document.models if marked.is_endpoint(s.id)
    ]
    check_api_models(document, RecipeApi.model_validate(raw), shown)


def test_a_vllm_route_declares_every_input_its_launch_serves_for_the_model() -> None:
    """vLLM serves the Model's video unless the launch switches it off."""

    slug = "ornith-1-5-35b-a3b-nvfp4-vllm-single"
    with pytest.raises(RecipeApiError):
        _served_check(slug, video=False)
    _served_check(slug)


def test_the_mia_qwen36_route_declares_the_video_its_vllm_serves() -> None:
    slug = "qwen3-6-35b-a3b-unsloth-nvfp4-vllm-mia-single"
    with pytest.raises(RecipeApiError):
        _served_check(slug, video=False)
    _served_check(slug)


def test_a_wrapper_variable_does_not_switch_inputs_off_on_stock_vllm() -> None:
    """vLLM reads no LANGUAGE_MODEL_ONLY; only the named sfxnz wrapper does."""

    with pytest.raises(RecipeApiError):
        _served_check(
            "ornith-1-5-35b-a3b-nvfp4-vllm-single",
            environment={"LANGUAGE_MODEL_ONLY": "1"},
            video=False,
        )


@pytest.mark.parametrize(
    "slug",
    [
        "minimax-m3-1-flash-tonyd2wild-vllm-four",  # --limit-mm-per-prompt video: 0
        "nemotron-3-5-super-vl-lilicorr-sfxnz-vllm-single",  # video: 0
        "qwen3-6-27b-nvfp4-r0b0tlab-vllm-single",  # --language-model-only
        "deepseek-v4-1-flash-exl3-sfxnz-vllm-dual",  # LANGUAGE_MODEL_ONLY=1 choice
        "qwen3-8-27b-taussoe-tensorfold-single",  # not vLLM: case by case
    ],
)
def test_a_launch_that_switches_an_input_off_need_not_declare_it(slug: str) -> None:
    _served_check(slug)


_MODEL = {
    CapabilityName.CHAT,
    CapabilityName.IMAGE_UNDERSTANDING,
    CapabilityName.VIDEO_UNDERSTANDING,
    CapabilityName.REASONING,
    CapabilityName.TOOL_USE,
}
_SLUG = "glm-5-3-flash-exl3-dflash2-tensorfold-mia-dual"
_TEXT_ONLY = {
    "text": True,
    "image": False,
    "video": False,
    "audio": False,
    "pdf": False,
}


def _names(items: Any) -> list[str]:
    return [item.value for item in items]


def test_served_capabilities_without_an_api_keep_the_models() -> None:
    assert _names(served_capabilities(_MODEL, None)) == [
        "chat",
        "image-understanding",
        "reasoning",
        "tool-use",
        "video-understanding",
    ]


def test_served_capabilities_take_an_image_an_option_choice_accepts() -> None:
    api = _chat_api(_SLUG, input_modalities=_TEXT_ONLY)
    assert "image-understanding" not in _names(served_capabilities(_MODEL, api))
    block = {**api.api.model_dump(), "input_modalities": {**_TEXT_ONLY, "image": True}}
    with_choice = RecipeApi.model_validate(
        {
            **api.model_dump(),
            "option_choices": [{"option": "vision", "value": "on", "api": block}],
        }
    )
    served = _names(served_capabilities(_MODEL, with_choice))
    assert "image-understanding" in served
    assert "video-understanding" not in served


def test_served_capabilities_drop_tool_use_and_reasoning_when_none() -> None:
    api = _chat_api(_SLUG, tools={"kind": "none"}, reasoning={"kind": "none"})
    served = _names(served_capabilities(_MODEL, api))
    assert "tool-use" not in served
    assert "reasoning" not in served
    assert "chat" in served


def test_served_capabilities_keep_tool_use_when_any_chat_block_serves_it() -> None:
    api = _chat_api(_SLUG, tools={"kind": "none"})
    block = {
        **api.api.model_dump(),
        "tools": {"kind": "supported", "tool_choice": ["auto"], "parallel_calls": True},
    }
    with_choice = RecipeApi.model_validate(
        {
            **api.model_dump(),
            "option_choices": [{"option": "tools", "value": "on", "api": block}],
        }
    )
    assert "tool-use" in _names(served_capabilities(_MODEL, with_choice))


def test_a_component_bindings_capabilities_are_not_served() -> None:
    slug = "qwen-image-edit-2511-comfyui-single"
    document = recipe(slug)
    shown = {s.model.slug: model_display(s.model.slug) for s in document.models}
    marked = recipe_display(slug)
    unmarked = marked.model_copy(update={"component_bindings": []})
    assert _names(sorted(endpoint_capabilities(document, marked, shown))) == [
        "image-editing"
    ]
    assert _names(sorted(endpoint_capabilities(document, unmarked, shown))) == [
        "image-editing",
        "image-generation",
    ]


def test_every_catalog_entry_serves_a_capability() -> None:
    blank = [
        entry["document"]["identity"]["slug"]
        for entry in _json(generated_root() / "catalog-index.json")["recipes"]
        if not entry["served_capabilities"]
    ]
    assert blank == []


def test_the_catalog_index_entries_carry_served_capabilities() -> None:
    entries = {
        entry["document"]["identity"]["slug"]: entry
        for entry in _json(generated_root() / "catalog-index.json")["recipes"]
    }
    # The API is wired: no tools, no reasoning.
    assert entries["qwen3-14b-fp8-nvidia-vllm-single"]["served_capabilities"] == [
        "chat",
        "code-generation",
        "text-generation",
    ]
    # The Qwen Image encoder and VAE binding is a component: no image-generation.
    assert entries["qwen-image-edit-2511-comfyui-single"]["served_capabilities"] == [
        "image-editing"
    ]
    # The Model calls tools, but this launch has no tool parser: tool-use drops.
    assert entries["gpt-oss-120b-nvidia-vllm-single"]["served_capabilities"] == [
        "chat",
        "code-generation",
        "reasoning",
        "text-generation",
    ]


def _api_of_a_newer_mode() -> dict[str, Any]:
    raw = _json(EXAMPLES / "recipe-api-embedding.json")
    return {**raw, "api": {**raw["api"], "mode": "rerank"}}


def test_a_producer_refuses_a_mode_a_consumer_reader_keeps_as_a_marker() -> None:
    raw = _api_of_a_newer_mode()
    with pytest.raises(ValidationError):
        RecipeApi.model_validate(raw)
    api = RecipeApi.model_validate(raw, extra="ignore", context=read_context())
    assert isinstance(api.api, UnrecognisedApiBlock)
    assert api.api.mode == "rerank"


def test_an_option_choice_with_a_newer_mode_is_a_marker_too() -> None:
    raw = _json(EXAMPLES / "recipe-api-options.json")
    raw["api"] = {**raw["api"], "mode": "rerank"}
    raw["option_choices"][0]["api"] = {
        **raw["option_choices"][0]["api"],
        "mode": "rerank",
    }
    api = RecipeApi.model_validate(raw, extra="ignore", context=read_context())
    assert isinstance(api.api, UnrecognisedApiBlock)
    assert isinstance(api.option_choices[0].api, UnrecognisedApiBlock)


def test_a_marker_gives_no_facts_and_the_models_capabilities_stay() -> None:
    document, _ = _embedding_example()
    api = RecipeApi.model_validate(
        _api_of_a_newer_mode(), extra="ignore", context=read_context()
    )
    with pytest.raises(TypeError):
        api.for_choices(document)
    assert served_capabilities([CapabilityName.IMAGE_UNDERSTANDING], api) == (
        CapabilityName.IMAGE_UNDERSTANDING,
    )

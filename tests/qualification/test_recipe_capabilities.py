"""A recipe claims, and the sweep tests, only what its engine configuration serves.

vLLM, SGLang and TensorRT-LLM parse tool calls and reasoning only when the
launch asks them to. A recipe that follows a playbook or kit which passes no
parser must not tag ``tool-use`` or run tool smoke cases: vLLM answers HTTP 400
and the others return the raw ``<tool_call>`` text in ``content``. The same
holds for image cases and a recipe that is not multimodal.
"""

from __future__ import annotations

import json
from fnmatch import fnmatch
from pathlib import Path
from typing import Any

import pytest
from documents import model_display, recipe_api, recipe_display
from documents import recipe as load_recipe

from recipe_tooling.checks.image_smoke_case import (
    added_slugs,
    base_route_takes_image,
    turns_image_on,
)
from recipe_tooling.qualification.capabilities import (
    ROOT,
    UNPARSED_ARITHMETIC,
    Capabilities,
    generic_case_problems,
    image_smoke_problems,
    mode_case_problems,
    multimodal,
    serving_capabilities,
    tool_choice_problems,
)
from recipe_tooling.qualification.case_assertions import invalid_case_assertions
from recipe_tooling.qualification.definitions_loader import load_definitions
from recipe_tooling.qualification.recipe_source import read_recipe_document
from vonk_forge_contracts import (
    RecipeDefinition,
    RecipeDisplay,
    read_model,
    read_recipe,
)
from vonk_forge_contracts.api import ApiReasoningSwitch
from vonk_forge_contracts.recipe import RecipeIdentity

DEFINITIONS = load_definitions()
TEMPLATES = DEFINITIONS["service_case_templates"]
MODELS = {
    document["identity"]["slug"]: document
    for document in (
        json.loads(path.read_text(encoding="utf-8"))
        for path in sorted((ROOT / "models").glob("*.json"))
    )
}
MODEL_DISPLAYS = {
    path.stem: model_display(path.stem, ROOT)
    for path in sorted((ROOT / "display" / "models").glob("*.json"))
}


def _recipe(slug: str) -> dict[str, Any]:
    return read_recipe_document(ROOT / "recipes" / f"{slug}.json")


SERVICE_SLUGS = sorted(key.split("/", 1)[1] for key in DEFINITIONS["service_recipes"])


@pytest.mark.parametrize("slug", SERVICE_SLUGS)
def test_a_recipes_smoke_cases_and_tags_match_what_its_engine_serves(slug: str) -> None:
    recipe = _recipe(slug)
    display = recipe_display(slug)
    caps = serving_capabilities(recipe, slug, MODEL_DISPLAYS, display)
    cases = DEFINITIONS["service_recipes"][f"vonk-forge/{slug}"]["smoke_cases"]
    assert generic_case_problems(slug, recipe, cases, TEMPLATES, caps, display) == []


def _declared_tool_choices(slug: str) -> list[str] | None:
    tools = getattr(recipe_api(slug).api, "tools", None)
    return list(tools.tool_choice) if tools and tools.kind == "supported" else None


@pytest.mark.parametrize("slug", SERVICE_SLUGS)
def test_a_smoke_case_only_sends_a_tool_choice_the_route_lists(slug: str) -> None:
    cases = DEFINITIONS["service_recipes"][f"vonk-forge/{slug}"]["smoke_cases"]
    templates = DEFINITIONS["service_case_templates"]
    assert (
        tool_choice_problems(slug, _declared_tool_choices(slug), cases, templates) == []
    )


def test_a_named_tool_case_needs_named_in_the_api_block() -> None:
    templates = DEFINITIONS["service_case_templates"]
    assert not tool_choice_problems("x", ["auto", "named"], ["T_REPORT"], templates)
    assert tool_choice_problems("x", ["auto"], ["T_REPORT"], templates)
    assert not tool_choice_problems("x", ["auto"], ["T_PRODUCT", "M0"], templates)


def test_a_route_without_tools_has_no_tool_case() -> None:
    templates = DEFINITIONS["service_case_templates"]
    assert not tool_choice_problems("x", None, ["M0"], templates)
    assert tool_choice_problems("x", None, ["T_PRODUCT"], templates)


def test_every_non_chat_route_lists_a_smoke_case_on_its_endpoint() -> None:
    templates = DEFINITIONS["service_case_templates"]
    problems: list[str] = []
    for path in sorted((ROOT / "api" / "recipes").glob("*.json")):
        service = DEFINITIONS["service_recipes"].get(f"vonk-forge/{path.stem}")
        if service is None:
            continue
        mode = recipe_api(path.stem).api.mode
        problems += mode_case_problems(
            path.stem, mode, service["smoke_cases"], templates
        )
    assert problems == []


def test_an_embedding_recipe_with_only_the_models_case_is_flagged() -> None:
    templates = DEFINITIONS["service_case_templates"]
    assert mode_case_problems("x", "embedding", ["M0"], templates)
    assert not mode_case_problems("x", "chat", ["M0"], templates)


def test_a_realtime_case_without_the_websocket_does_not_count() -> None:
    case = DEFINITIONS["service_case_templates"]["RT_VOICE_JFK"]
    plain = {name: value for name, value in case.items() if name != "transport"}
    assert not mode_case_problems("x", "realtime", ["RT"], {"RT": case})
    assert mode_case_problems("x", "realtime", ["RT"], {"RT": plain})


def _tokenizer_mode(recipe: RecipeDefinition) -> str | None:
    """vLLM lowercases the mode; an explicit ``auto`` behaves like unset."""
    mode = None
    for argument in recipe.with_option_choices().runtime.arguments:
        if argument.name.lstrip("-").replace("_", "-") == "tokenizer-mode":
            mode = None if argument.value is None else str(argument.value)
    if mode is not None and mode.lower() != "auto":
        return mode.lower()
    return None


def _uses_mistral_tokenizer(recipe: RecipeDefinition) -> bool:
    """vLLM picks the Mistral tokenizer from the primary model's files."""
    if recipe.runtime.engine != "vllm":
        return False
    mode = _tokenizer_mode(recipe)
    if mode is not None:
        return mode == "mistral"
    primary = recipe.models[
        0
    ]  # the served model, as src/recipe_tooling/qualification/memory_need/
    mounted = {item.file_id for item in primary.files}
    paths = {
        item.path
        for item in read_model(MODELS[primary.model.slug]).files
        if item.id in mounted
    }
    return any(fnmatch(p, "consolidated*.safetensors") for p in paths) and any(
        p == "tekken.json" or fnmatch(p, "tokenizer.model.v*") for p in paths
    )


def mistral_template_problems(
    recipe: RecipeDefinition, cases: list[str], templates: dict[str, Any]
) -> list[str]:
    """vLLM v0.24.0 vllm/tokenizers/mistral.py rejects chat_template[_kwargs] with 400."""
    if not _uses_mistral_tokenizer(recipe):
        return []
    return [
        f"{case}: body sends {key}, which the Mistral tokenizer rejects; use MIS_*"
        for case in cases
        for key in ("chat_template", "chat_template_kwargs")
        if key in (templates[case]["body"] or {})
    ]


@pytest.mark.parametrize("slug", SERVICE_SLUGS)
def test_a_mistral_tokenizer_recipe_sends_no_chat_template_fields(slug: str) -> None:
    cases = DEFINITIONS["service_recipes"][f"vonk-forge/{slug}"]["smoke_cases"]
    templates = DEFINITIONS["service_case_templates"]
    assert mistral_template_problems(read_recipe(_recipe(slug)), cases, templates) == []


def test_the_mistral_guard_flags_the_generic_cases_on_a_mistral_recipe() -> None:
    recipe = read_recipe(_recipe("leanstral-1-5-119b-a6b-vllm-mia-dual"))
    templates = DEFINITIONS["service_case_templates"]
    assert _uses_mistral_tokenizer(recipe)
    assert mistral_template_problems(
        recipe, ["A391", "T_REPORT", "V_RED"], templates
    ) == [
        f"{case}: body sends chat_template_kwargs, which the Mistral tokenizer "
        "rejects; use MIS_*"
        for case in ("A391", "T_REPORT", "V_RED")
    ]


# rexl3-serve answers HTTP 400 to a chat_template_kwargs key it does not take;
# Flare's DeepSeek prompt encoder does the same (helios/src/frontend/deepseek.rs).
STRICT_KWARGS_ENGINES = frozenset({"rexl3"})


def _rejects_undeclared_kwargs(slug: str) -> bool:
    engine = _recipe(slug)["runtime"]["engine"]
    return engine in STRICT_KWARGS_ENGINES or (
        engine == "flare" and slug.startswith("deepseek-")
    )


def declared_kwargs_problems(
    slug: str, declared: set[str], cases: list[str], templates: dict[str, Any]
) -> list[str]:
    """A case may send only the chat_template_kwargs keys the API declares."""
    return [
        f"{slug}: {case} sends chat_template_kwargs {key}, not declared by the API"
        for case in cases
        for key in ((templates[case]["body"] or {}).get("chat_template_kwargs") or {})
        if key not in declared
    ]


def _declared_kwargs(slug: str) -> set[str]:
    reasoning = getattr(recipe_api(slug).api, "reasoning", None)
    return set(reasoning.keys) if isinstance(reasoning, ApiReasoningSwitch) else set()


@pytest.mark.parametrize("slug", SERVICE_SLUGS)
def test_a_strict_server_recipe_sends_only_the_kwargs_its_api_declares(
    slug: str,
) -> None:
    if not _rejects_undeclared_kwargs(slug):
        return
    cases = DEFINITIONS["service_recipes"][f"vonk-forge/{slug}"]["smoke_cases"]
    templates = DEFINITIONS["service_case_templates"]
    assert (
        declared_kwargs_problems(slug, _declared_kwargs(slug), cases, templates) == []
    )


def test_the_generic_cases_send_a_key_a_strict_server_refuses() -> None:
    templates = DEFINITIONS["service_case_templates"]
    for case in ("A391", "T_PRODUCT", "V_RED"):
        assert declared_kwargs_problems("x", {"enable_thinking"}, [case], templates)
    assert not declared_kwargs_problems(
        "x", {"enable_thinking"}, ["NEM_A391_OFF", "NEM_TOOL", "MIS_V_RED"], templates
    )


def test_every_smoke_case_names_a_reviewed_template() -> None:
    templates = DEFINITIONS["service_case_templates"]
    for key, service in DEFINITIONS["service_recipes"].items():
        assert set(service["smoke_cases"]) <= set(templates), key


def _caps(**changes: bool) -> Capabilities:
    values = {"tools": False, "reasoning_parser": False, "vision": False}
    values.update(changes)
    return Capabilities(flags_from="test", **values)


def _display(*tags: str) -> RecipeDisplay:
    return RecipeDisplay(
        identity=RecipeIdentity(publisher="vonk-forge", slug="x-test"),
        title="X",
        description="X",
        tags=list(tags),
    )


def _vllm(*arguments: tuple[str, Any]) -> dict[str, Any]:
    return {
        "models": [],
        "runtime": {
            "engine": "vllm",
            "arguments": [{"name": n, "value": v} for n, v in arguments],
        },
    }


def test_vllm_tools_need_both_the_parser_and_auto_tool_choice() -> None:
    both = _vllm(("tool-call-parser", "hermes"), ("enable-auto-tool-choice", True))
    parser_only = _vllm(("tool-call-parser", "hermes"))
    assert serving_capabilities(both, "x", {}, _display()).tools
    assert not serving_capabilities(parser_only, "x", {}, _display()).tools
    assert not serving_capabilities(_vllm(), "x", {}, _display()).tools


def test_a_vendored_start_script_does_not_complete_declared_tool_flags(
    tmp_path: Path,
) -> None:
    (tmp_path / "adapter").mkdir()
    (tmp_path / "adapter/start.sh").write_text(
        "vllm serve --enable-auto-tool-choice --tool-call-parser hermes\n"
    )
    build = {"execution": {"build": {"context": {"path": "adapter"}}}}
    declared = _vllm(("tool-call-parser", "hermes")) | build
    undeclared = _vllm(("max-model-len", 4096)) | build
    assert not serving_capabilities(declared, "x", {}, _display(), tmp_path).tools
    assert serving_capabilities(undeclared, "x", {}, _display(), tmp_path).tools


def test_sglang_and_trtllm_use_their_own_flag_spelling() -> None:
    sglang = _vllm(("tool-call-parser", "qwen"), ("reasoning-parser", "qwen3"))
    sglang["runtime"]["engine"] = "sglang"
    trtllm = _vllm(("tool_parser", "qwen3"), ("reasoning_parser", "qwen3"))
    trtllm["runtime"]["engine"] = "tensorrt-llm"
    for recipe in (sglang, trtllm):
        caps = serving_capabilities(recipe, "x", {}, _display())
        assert caps.tools
        assert caps.reasoning_parser


def test_a_tool_case_without_a_parser_is_reported() -> None:
    recipe = _vllm()
    display = _display()
    problems = generic_case_problems(
        "x",
        recipe,
        ["M0", "A323", "T_PRODUCT"],
        TEMPLATES,
        serving_capabilities(recipe, "x", {}, display),
        display,
    )
    assert any("tool cases" in problem for problem in problems)


def test_the_tool_use_tag_must_match_the_parser() -> None:
    recipe = _vllm()
    display = _display("tool-use")
    problems = generic_case_problems(
        "x",
        recipe,
        ["M0", "A323"],
        TEMPLATES,
        serving_capabilities(recipe, "x", {}, display),
        display,
    )
    assert any("tag tool-use" in problem for problem in problems)


def test_a_reasoning_model_without_a_parser_uses_the_unparsed_arithmetic_case() -> None:
    recipe = _vllm()
    display = _display("reasoning")
    caps = serving_capabilities(recipe, "x", {}, display)
    assert generic_case_problems("x", recipe, ["M0", "A323"], TEMPLATES, caps, display)
    assert not generic_case_problems(
        "x", recipe, ["M0", "A323_UNPARSED"], TEMPLATES, caps, display
    )
    parsed = _vllm(("reasoning-parser", "qwen3"))
    parsed_caps = serving_capabilities(parsed, "x", {}, display)
    assert not generic_case_problems(
        "x", parsed, ["M0", "A323"], TEMPLATES, parsed_caps, display
    )
    assert generic_case_problems(
        "x", parsed, ["M0", "A323_UNPARSED"], TEMPLATES, parsed_caps, display
    )


@pytest.mark.parametrize(
    ("engine", "parser"),
    [("vllm", "minimax_m2_append_think"), ("sglang", "minimax-append-think")],
)
def test_a_parser_that_keeps_thinking_in_content_does_not_parse_reasoning(
    engine: str, parser: str
) -> None:
    appended = _vllm(("reasoning-parser", parser))
    appended["runtime"]["engine"] = engine
    display = _display("reasoning")
    caps = serving_capabilities(appended, "x", {}, display)
    assert not caps.reasoning_parser
    assert generic_case_problems(
        "x", appended, ["M0", "A391"], TEMPLATES, caps, display
    )
    assert not generic_case_problems(
        "x", appended, ["M0", "A391_UNPARSED"], TEMPLATES, caps, display
    )
    split = _vllm(("reasoning-parser", "minimax_m2"))
    split_caps = serving_capabilities(split, "x", {}, display)
    assert split_caps.reasoning_parser
    assert not generic_case_problems(
        "x", split, ["M0", "A391"], TEMPLATES, split_caps, display
    )


def test_tensorrt_llm_append_think_still_splits_reasoning() -> None:
    recipe = _vllm(("reasoning_parser", "minimax_m2_append_think"))
    recipe["runtime"]["engine"] = "tensorrt-llm"
    assert serving_capabilities(recipe, "x", {}, _display("reasoning")).reasoning_parser


@pytest.mark.parametrize("case", ["V7", "LFM_OCR"])
def test_an_image_case_needs_a_multimodal_recipe(case: str) -> None:
    recipe = _vllm()
    display = _display()
    assert generic_case_problems(
        "x",
        recipe,
        ["M0", case],
        TEMPLATES,
        serving_capabilities(recipe, "x", {}, display),
        display,
    )
    assert not generic_case_problems(
        "x", recipe, ["M0", case], TEMPLATES, _caps(vision=True), display
    )


def test_a_component_models_image_modality_does_not_make_a_recipe_multimodal() -> None:
    recipe = _vllm()
    recipe["models"] = [
        {"id": "primary", "model": {"slug": "text-model"}},
        {"id": "encoder", "model": {"slug": "vision-encoder"}},
    ]
    seeing = next(iter(MODEL_DISPLAYS.values()))
    models = {
        "text-model": seeing.model_copy(update={"modalities": ["text"]}),
        "vision-encoder": seeing.model_copy(update={"modalities": ["image"]}),
    }
    marked = _display().model_copy(update={"component_bindings": ["encoder"]})
    assert multimodal(recipe, models, _display()) is True
    assert multimodal(recipe, models, marked) is False


def test_unparsed_reasoning_is_valid_content_not_a_functional_failure() -> None:
    templates = DEFINITIONS["service_case_templates"]
    for strict, relaxed in UNPARSED_ARITHMETIC.items():
        functional = json.dumps(templates[relaxed]["assertions"])
        assert "<think>" not in functional
        assert "</think>" not in functional
        assert "finish_reason" not in functional
        quality = json.dumps(templates[relaxed]["quality_assertions"])
        assert "<think>" in quality
        assert "<think>" in json.dumps(templates[strict]["assertions"])
    assert invalid_case_assertions(DEFINITIONS) == []


def test_every_kit_flag_entry_cites_its_source_and_names_a_recipe() -> None:
    entries = json.loads(
        Path(ROOT / "qualification" / "kit-engine-flags.json").read_text("utf-8")
    )
    for slug, entry in entries.items():
        assert (ROOT / "recipes" / f"{slug}.json").exists(), slug
        assert entry["source"]
        assert entry.get("tool_parser") or entry.get("reasoning_parser")


def test_a_recipe_that_takes_images_needs_a_smoke_case_that_sends_one() -> None:
    templates = DEFINITIONS["service_case_templates"]
    assert image_smoke_problems("x", ["M0", "A323"], templates, declares_image=True)
    assert not image_smoke_problems(
        "x", ["M0", "V_RED"], templates, declares_image=True
    )
    assert not image_smoke_problems(
        "x", ["M0", "LFM_OCR"], templates, declares_image=True
    )
    assert not image_smoke_problems(
        "x", ["M0", "A323"], templates, declares_image=False
    )


def test_only_an_added_recipe_is_judged() -> None:
    assert added_slugs(["recipes/new.json", "api/recipes/new.json"]) == ["new"]
    assert added_slugs(["api/recipes/old.json", "display/recipes/old.json"]) == []


def test_only_the_default_launch_decides_whether_a_recipe_takes_images() -> None:
    def takes(slug: str) -> bool:
        return base_route_takes_image(load_recipe(slug), recipe_api(slug))

    assert takes("qwen3-6-35b-a3b-nvfp4-r0b0tlab-vllm-single") is False
    assert takes("lightonocr-3-1b-vllm-single") is True


def test_a_refresh_that_turns_image_input_on_is_judged() -> None:
    slug = "lightonocr-3-1b-vllm-single"
    document, vision = load_recipe(slug), recipe_api(slug)
    text = recipe_api("qwen3-6-35b-a3b-nvfp4-r0b0tlab-vllm-single")
    assert turns_image_on(document, vision, None)
    assert turns_image_on(document, vision, text)
    assert not turns_image_on(document, vision, vision)
    assert not turns_image_on(document, text, vision)

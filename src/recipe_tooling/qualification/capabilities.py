"""What a serving recipe's engine configuration really enables.

A recipe may claim tool calling (the ``tool-use`` tag) and the sweep may run
tool-call smoke cases only when the serving configuration turns the engine's
tool-call parser on. Engines that parse nothing unless asked (vLLM, SGLang,
TensorRT-LLM) answer a tool request with HTTP 400 or with the raw tool-call
text in ``content``; that is the creator's or the playbook's configuration, not
a failure of the model, so the recipe must not promise what it does not serve.

``serving_capabilities`` reads the flags the recipe launches the engine with:
its ``runtime.arguments``, the default choice of each option, the adapter's own
launch scripts, and ``qualification/kit-engine-flags.json`` for parsers the
launch enables out of their sight: a creator kit or base image whose entrypoint
injects the flags, or an engine that turns a parser on by itself for the model
type (gpt-oss: vLLM's ``openai_gptoss`` default, TensorRT-LLM's Harmony adapter).
Each entry cites where that happens.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import TypeAdapter

from recipe_tooling.paths import QUALIFICATION_DIR, REPO_ROOT
from vonk_forge_contracts import CapabilityName, ModelDisplay, RecipeDisplay
from vonk_forge_contracts.api import ToolChoice

ROOT = REPO_ROOT
KIT_FLAGS = QUALIFICATION_DIR / "kit-engine-flags.json"
_TOOL_CHOICE: TypeAdapter[ToolChoice] = TypeAdapter(ToolChoice)

# Engines that parse tool calls and reasoning only when a flag asks them to.
FLAG_ENGINES = frozenset({"vllm", "sglang", "tensorrt-llm"})
# Engines whose server always parses (llama.cpp through its chat template,
# TensorFold, the exllamav3 OpenAI server, ds4, gr8, tessera, flare, qwengb10's qwenfront, dsgb10's dsfront,
# kimi-fast's kimi-serve, ds41-fast's ds41-serve, spark-engine's front ends, Atlas's spark server, Basalt's serve,
# ALDRISE's q4_http, nosia-nano's server, nemochonk-engine's http_server, REXL3's rexl3-serve, Hibana's server, janght-cuda's ds41-serve):
# no flag decides.
NATIVE_ENGINES = frozenset(
    {
        "aldrise",
        "atlas",
        "basalt",
        "hibana",
        "janght-cuda",
        "llama-cpp",
        "nemochonk-engine",
        "nosia",
        "rexl3",
        "tensorfold",
        "exllamav3",
        "ds4",
        "gr8",
        "tessera",
        "flare",
        "qwengb10",
        "dsgb10",
        "kimi-fast",
        "ds41-fast",
        "spark-engine",
    }
)
# A generic server whose launch takes no engine flags: no tool or reasoning parser
# unless qualification/kit-engine-flags.json records built-in server-side parsers.
UNPARSED_ENGINES = frozenset({"pytorch-server"})

TOOL_CASES = frozenset(
    {
        "T_REPORT",
        "T_PRODUCT",
        "NEM_TOOL",
        "HY_TOOL",
        "LOW_T_WEATHER",
        "MIS_T_REPORT",
        "MIS_LOW_T_REPORT",
    }
)
STRICT_ARITHMETIC = ("A391", "A323", "MIS_A391", "MIS_LOW_A391")
UNPARSED_ARITHMETIC = {"A391": "A391_UNPARSED", "A323": "A323_UNPARSED"}

# The one endpoint each non-chat API mode serves: a recipe of that mode must list
# a smoke case on it, or it would pass on ``GET /models`` alone.
MODE_ENDPOINTS: dict[str, str] = {
    "decision": "/systemone",
    "audio_transcription": "/audio/transcriptions",
    "audio_speech": "/audio/speech",
    "embedding": "/embeddings",
    "detection": "/detect",
    "realtime": "/realtime",
}

_TOOL_PARSER = re.compile(r"(?<![\w-])--?tool[-_](?:call[-_])?parser\b")
_AUTO_TOOL = re.compile(r"(?<![\w-])--enable-auto-tool-choice\b")
# A reasoning-parser flag and, when written as one, its value.
_REASONING_PARSER = re.compile(
    r"(?<![\w-])--?reasoning[-_]parser\b(?:[=\s]+[\"']?([^\s\"']+))?"
)
# Engine parsers that keep the thinking in ``content`` instead of splitting it
# out, per engine because the same name can mean different things:
# - vLLM ad7125a4 vllm/reasoning/minimax_m2_reasoning_parser.py:
#   MiniMaxM2AppendThinkReasoningParser returns (None, "<think>" + output).
# - SGLang 6a4216ed python/sglang/srt/parser/reasoning_parser.py
#   (tests/fixtures/sglang-nemotron-reasoning-parser.txt): "minimax-append-think"
#   is MiniMaxAppendThinkDetector, which prepends <think> to normal_text.
# - TensorRT-LLM 14765c7d tensorrt_llm/llmapi/reasoning_parser.py registers
#   "minimax_m2_append_think" as DeepSeekR1Parser, which splits; none listed.
CONTENT_REASONING_PARSERS: Mapping[str, frozenset[str]] = {
    "vllm": frozenset({"minimax_m2_append_think"}),
    "sglang": frozenset({"minimax-append-think"}),
    "tensorrt-llm": frozenset(),
}
_YAML_TOOL = re.compile(r"^\s*tool_parser\s*:", re.MULTILINE)
_YAML_REASONING = re.compile(r"^\s*reasoning_parser\s*:", re.MULTILINE)
_SKIPPED_DIRS = frozenset({"vendor", "patches", "tests", "licenses", "model-cards"})
_SKIPPED_SUFFIXES = frozenset({".md", ".patch", ".gz", ".json", ".lock", ".txt"})
# The recipe tags that name an input the route accepts.
INPUT_TAGS = {
    "image": frozenset({"vision", "image-input", "vision-language", "native-vision"}),
    "video": frozenset({"video", "video-input"}),
}
_VISION_TAGS = INPUT_TAGS["image"] | {"multimodal"}
_VISION_OFF = re.compile(r"language-model-only|limit-mm-per-prompt\W+\{?\W*image\W+0\b")


@dataclass(frozen=True)
class Capabilities:
    tools: bool
    reasoning_parser: bool
    vision: bool
    flags_from: str


def _arguments(recipe: Mapping[str, Any]) -> list[tuple[str, Any]]:
    found = [
        (str(item["name"]), item.get("value"))
        for item in recipe["runtime"].get("arguments", [])
    ]
    for option in recipe.get("options", []) or []:
        for choice in option.get("choices", []):
            if choice.get("default"):
                found += [
                    (str(item["name"]), item.get("value"))
                    for item in choice.get("args", [])
                ]
    return found


def _flag_text(arguments: Iterable[tuple[str, Any]]) -> str:
    """Arguments as a command line, so one pattern reads recipes and scripts."""
    parts: list[str] = []
    for name, value in arguments:
        if value is False:
            continue
        parts.append(name if name.startswith("-") else f"--{name}")
        if value is not None and value is not True:
            parts.append(str(value))
    return " ".join(parts)


def _adapter_text(recipe: Mapping[str, Any], root: Path) -> str:
    build = recipe.get("execution", {}).get("build")
    if not build:
        return ""
    base = root / build["context"]["path"]
    text: list[str] = []
    if base.is_dir():
        for path in sorted(base.rglob("*")):
            relative = path.relative_to(base)
            if (
                not path.is_file()
                or _SKIPPED_DIRS & set(relative.parts)
                or path.name.startswith(("Dockerfile", "LICENSE"))
                or path.suffix in _SKIPPED_SUFFIXES
                or path.stat().st_size > 200_000
            ):
                continue
            try:
                text.append(path.read_text(encoding="utf-8"))
            except UnicodeDecodeError:
                continue
    return "\n".join(text)


def _kit_flags() -> dict[str, Any]:
    if not KIT_FLAGS.exists():
        return {}
    return json.loads(KIT_FLAGS.read_text(encoding="utf-8"))


def tags(display: RecipeDisplay) -> set[str]:
    return set(display.tags)


def multimodal(
    recipe: Mapping[str, Any],
    models: Mapping[str, ModelDisplay],
    display: RecipeDisplay,
) -> bool:
    """The recipe serves images: declared by its tags or by an endpoint Model.

    ``models`` maps a model slug to its display, where modalities and
    capabilities are declared; a component binding's Model never counts.
    """
    arguments = _flag_text(_arguments(recipe))
    if _VISION_OFF.search(arguments):
        return False
    if tags(display) & _VISION_TAGS:
        return True
    for entry in recipe["models"]:
        if not display.is_endpoint(entry["id"]):
            continue
        model = models.get(entry["model"]["slug"])
        if model is not None and (
            "image" in model.modalities
            or CapabilityName.IMAGE_UNDERSTANDING in model.capabilities
        ):
            return True
    return False


def serving_capabilities(
    recipe: Mapping[str, Any],
    slug: str,
    models: Mapping[str, ModelDisplay],
    display: RecipeDisplay,
    root: Path = ROOT,
) -> Capabilities:
    engine = recipe["runtime"]["engine"]
    if engine in NATIVE_ENGINES:
        jinja_off = "--no-jinja" in _flag_text(_arguments(recipe))
        return Capabilities(
            tools=not jinja_off,
            reasoning_parser=True,
            vision=multimodal(recipe, models, display),
            flags_from="native",
        )
    if engine in UNPARSED_ENGINES:
        kit = _kit_flags().get(slug)
        return Capabilities(
            tools=bool(kit and kit.get("tool_parser")),
            reasoning_parser=bool(kit and kit.get("reasoning_parser")),
            vision=multimodal(recipe, models, display),
            flags_from=f"kit: {kit['source']}" if kit else "server code",
        )
    if engine not in FLAG_ENGINES:
        raise ValueError(f"{slug}: engine {engine!r} has no capability rule")
    text = _flag_text(_arguments(recipe))
    scripts = _adapter_text(recipe, root)
    source = "runtime arguments" if _TOOL_PARSER.search(text) else "adapter scripts"
    both = text + "\n" + scripts
    # A launch that declares its tool flags is judged by them alone: a vendored
    # creator start script that spells --enable-auto-tool-choice must not
    # complete a launch whose own arguments leave it out.
    declared = bool(_TOOL_PARSER.search(text) or _AUTO_TOOL.search(text))
    tool_text = text if declared else both
    if engine == "vllm":
        tools = bool(_TOOL_PARSER.search(tool_text) and _AUTO_TOOL.search(tool_text))
    else:
        tools = bool(_TOOL_PARSER.search(tool_text) or _YAML_TOOL.search(tool_text))
    content_parsers = CONTENT_REASONING_PARSERS[engine]
    reasoning = any(
        match.group(1) not in content_parsers
        for match in _REASONING_PARSER.finditer(both)
    ) or bool(_YAML_REASONING.search(both))
    kit = _kit_flags().get(slug)
    if kit:
        tools = tools or bool(kit.get("tool_parser"))
        reasoning = reasoning or bool(kit.get("reasoning_parser"))
        source = f"kit: {kit['source']}"
    return Capabilities(
        tools=tools,
        reasoning_parser=reasoning,
        vision=multimodal(recipe, models, display),
        flags_from=source,
    )


def mode_case_problems(
    slug: str,
    mode: str,
    smoke_cases: Iterable[str],
    templates: Mapping[str, Any],
) -> list[str]:
    """A non-chat route lists no smoke case on its mode's endpoint."""
    if mode == "chat":
        return []
    endpoint = MODE_ENDPOINTS.get(mode)
    if endpoint is None:
        return [f"{slug}: the {mode} mode has no endpoint in MODE_ENDPOINTS"]
    realtime = mode == "realtime"
    if any(
        templates[case]["path"] == endpoint
        and (not realtime or templates[case].get("transport") == "websocket")
        for case in smoke_cases
    ):
        return []
    over = " over a websocket" if realtime else ""
    return [f"{slug}: a {mode} recipe needs a smoke case that calls {endpoint}{over}"]


def case_tool_choice(body: Mapping[str, Any]) -> ToolChoice | None:
    """The tool_choice class a smoke case sends: auto, none, required or named.

    ``None`` when the request carries no tools. With tools and no ``tool_choice``
    the OpenAI default applies, which is ``auto``.
    """
    if not body.get("tools"):
        return None
    choice = body.get("tool_choice", "auto")
    if isinstance(choice, Mapping):
        return "named"
    return _TOOL_CHOICE.validate_python(choice)


def tool_choice_problems(
    slug: str,
    declared: Iterable[str] | None,
    smoke_cases: Iterable[str],
    templates: Mapping[str, Any],
) -> list[str]:
    """A smoke case sends tools, or a tool_choice, the route's api block rules out.

    ``auto`` and ``none`` are always honoured. An empty list means non-auto
    choices are accepted but not enforced, so only a non-empty list can refuse
    (HTTP 400). ``declared`` is ``None`` for a route that serves no tools.
    """
    listed = {"auto", "none", *(declared or ())}
    problems: list[str] = []
    for case in smoke_cases:
        body = templates[case].get("body")
        used = case_tool_choice(body) if isinstance(body, Mapping) else None
        if used is None:
            continue
        if declared is None:
            problems.append(
                f"{slug}: smoke case {case} sends tools but the api block serves none"
            )
        elif declared and used not in listed:
            problems.append(
                f"{slug}: smoke case {case} sends tool_choice {used!r} but the "
                f"api block lists only {sorted(declared)}; list it or use "
                "another case"
            )
    return problems


def generic_case_problems(
    slug: str,
    recipe: Mapping[str, Any],
    smoke_cases: list[str],
    templates: Mapping[str, Any],
    caps: Capabilities,
    display: RecipeDisplay,
) -> list[str]:
    """Every way a recipe's smoke cases or tags claim more (or less) than it serves."""
    engine = recipe["runtime"]["engine"]
    cases = set(smoke_cases)
    problems: list[str] = []
    asks_tools = bool(cases & TOOL_CASES)
    tagged = "tool-use" in tags(display)
    if engine in FLAG_ENGINES:
        if asks_tools != caps.tools:
            problems.append(
                f"{slug}: tool cases {sorted(cases & TOOL_CASES)} but the "
                f"{engine} launch {'enables' if caps.tools else 'does not enable'} "
                "a tool-call parser (tools need --enable-auto-tool-choice and "
                "--tool-call-parser on vLLM, --tool-call-parser on SGLang, "
                "tool_parser on TensorRT-LLM)"
            )
        if tagged != caps.tools:
            problems.append(
                f"{slug}: tag tool-use is {'set' if tagged else 'missing'} but "
                f"the launch {'enables' if caps.tools else 'does not enable'} "
                "a tool-call parser"
            )
    else:
        if asks_tools and not caps.tools:
            problems.append(f"{slug}: tool cases but {engine} runs without tools")
        if tagged and not caps.tools:
            problems.append(f"{slug}: tag tool-use but {engine} runs without tools")
    if "NEM_REASON" in cases and not caps.reasoning_parser:
        problems.append(f"{slug}: NEM_REASON needs a reasoning parser")
    arithmetic = [c for c in smoke_cases if c in STRICT_ARITHMETIC]
    unparsed = [c for c in smoke_cases if c in UNPARSED_ARITHMETIC.values()]
    if (
        engine in FLAG_ENGINES
        and not caps.reasoning_parser
        and "reasoning" in tags(display)
        and arithmetic
    ):
        problems.append(
            f"{slug}: a reasoning model without a reasoning parser may answer "
            f"with its thinking in content; {arithmetic} must be the _UNPARSED "
            "variant"
        )
    if (caps.reasoning_parser or engine not in FLAG_ENGINES) and unparsed:
        problems.append(f"{slug}: {unparsed} but the engine parses reasoning")
    if not caps.vision and (images := cases & image_cases(templates)):
        problems.append(
            f"{slug}: image cases {sorted(images)} but the recipe is not multimodal"
        )
    return problems


def _sends_image(node: Any) -> bool:
    if isinstance(node, Mapping):
        return (
            node.get("type") == "image_url"
            or "image" in node
            or "images" in node
            or any(_sends_image(value) for value in node.values())
        )
    if isinstance(node, list):
        return any(_sends_image(item) for item in node)
    return False


def image_cases(templates: Mapping[str, Any]) -> frozenset[str]:
    """The smoke cases whose request carries an image: chat, OCR, detection, decision."""
    return frozenset(
        case
        for case, template in templates.items()
        if _sends_image(template.get("body"))
    )


def image_smoke_problems(
    slug: str,
    smoke_cases: Iterable[str],
    templates: Mapping[str, Any],
    *,
    declares_image: bool,
) -> list[str]:
    """A recipe whose API takes image input must smoke-test an image."""
    if declares_image and not set(smoke_cases) & image_cases(templates):
        message = (
            f"{slug}: the api document declares image input but no smoke case "
            "sends an image; add one of "
            f"{sorted(image_cases(templates))}"
        )
        return [message]
    return []

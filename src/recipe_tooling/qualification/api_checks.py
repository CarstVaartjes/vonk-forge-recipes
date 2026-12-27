"""Facts a RecipeApi may not state against its recipe or the recipe's Models.

``check_recipe_api`` is the one structural check the producer guard and the
contract-example generator call. It compares the base block and every option choice's block with the
runtime the recipe really compiles to (``with_option_choices``), so a choice
that flips a runtime argument without carrying its own block is refused too, and
a choice's limits are checked against the window that choice launches
(``served_context``).
``check_api_models`` is the cross-document half: input modalities need a Model
display that declares them, and a speech route needs one that produces audio.
Whether a route really serves tools or a reasoning parser
is owned by ``qualification.capabilities.serving_capabilities`` (it reads
adapter wrappers and kit flags this package cannot see); ``tools/recipes-cli check-recipe-api``
applies it to every variant from ``api_variants``.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Mapping

from vonk_forge_contracts.api import (
    MAX_AUDIO_FILE_BYTES,
    ApiBlock,
    ApiInputModalities,
    ApiJobSize,
    ApiJobSizeKnob,
    ApiJobSizeWidthHeight,
    ApiReasoningAlwaysOn,
    ApiReasoningEffortLevels,
    ApiRemainingContext,
    ApiTokenArgument,
    ApiTokenSetting,
    ApiTokenValue,
    ApiToolsSupported,
    ApiVideoLengthFrames,
    ApiVideoLengthSeconds,
    AudioSpeechApi,
    AudioTranscriptionApi,
    ChatApi,
    DecisionApi,
    DetectionApi,
    EmbeddingApi,
    ImageGenerationApi,
    RealtimeApi,
    RecipeApi,
    UnrecognisedApiBlock,
    VideoGenerationApi,
    require_api_of,
)
from vonk_forge_contracts.display import ModelDisplay, RecipeDisplay
from vonk_forge_contracts.recipe import (
    RecipeDecisionSettings,
    RecipeDefinition,
    RecipeGenerationSettings,
    RecipeHttpServingRequest,
    RecipeJobInterface,
    RecipeJobKnob,
    RecipeJobSettings,
)
from vonk_forge_contracts.shown import CapabilityName
from vonk_forge_contracts.systemone import SystemOneRequest
from vonk_forge_contracts.unrecognised import UnrecognisedWord

# The argument each engine takes its context window from; the one table, also
# used by the memory estimator. The authored launch must bind it to the recipe's
# ``context_tokens`` setting, or the declared context and the served one can
# drift apart; an option choice may replace it with an integer, which is then
# that choice's window (``served_context``). A route whose launch fixes the
# window elsewhere says its prompt limit with an explicit ``max_input_tokens``
# instead of an argument. gr8's wrappers take ``--max-model-len``, or ``--cap``
# for the DeepSeek V4.1 Flash kit; Atlas's ``atlas-serve`` wrappers take ``--max-seq-len``
# in place of the creator profile's. nosia-nano's window is fixed when the engine is built, so its API
# document states ``max_input_tokens`` and the engine has no entry here.
CONTEXT_ARGUMENTS: dict[str, tuple[str, ...]] = {
    "atlas": ("max-seq-len",),
    "nemochonk-engine": ("max-seq-len",),
    "gr8": ("max-model-len", "cap"),
    "vllm": ("max-model-len",),
    "sglang": ("context-length",),
    "tensorrt-llm": ("max_seq_len",),
    "llama-cpp": ("ctx-size",),
    "tensorfold": ("context",),
    "ds4": ("ctx",),
    "exllamav3": ("cache_size", "max-seq-len", "window"),
    "pytorch-server": ("max-model-len",),
    "tessera": ("max-model-len",),
    "qwengb10": ("max-seq",),
    "dsgb10": ("max-ctx",),
    "kimi-fast": ("max-model-len",),
    "ds41-fast": ("max-model-len",),
    "basalt": ("max-context",),
    "aldrise": ("max-ctx",),
    "rexl3": ("max-model-len",),
    "hibana": ("max-context",),
    "janght-cuda": ("max-model-len",),
}
# The argument each engine takes its concurrency (requests in flight) from. Where a
# launch names it, it is bound to the recipe's ``concurrency`` setting, so the
# declared fact (resource planning, the soak load) and the engine's limit have one
# owner; an option choice may replace it with an integer.
# ``check-concurrency-binding`` refuses a change that adds an unbound one.
CONCURRENCY_ARGUMENTS: dict[str, str] = {
    "vllm": "max-num-seqs",
    "sglang": "max-running-requests",
    "tensorrt-llm": "max_batch_size",
    "llama-cpp": "parallel",
    "tensorfold": "parallel",
    "exllamav3": "max-batch-size",
    "tessera": "slots",
    "dsgb10": "slots",
    "flare": "max-concurrency",
    "kimi-fast": "max-concurrency",
    "ds41-fast": "max-slots",
    "gr8": "sess",
    "ds4": "batched-session",
    "basalt": "max-running",
    "aldrise": "max-batch",
    "nosia": "sessions",
    "nemochonk-engine": "slots",
    "rexl3": "slots",
    "hibana": "max-batch",
    "janght-cuda": "max-slots",
}


#: The label ``option_variants`` gives the launch without option choices.
BASE_VARIANT = "base"


def unbound_concurrency(recipe: RecipeDefinition) -> list[str]:
    """Each launch variant (``BASE_VARIANT``, then every option choice's label) whose
    concurrency argument is not bound to the setting.

    Like the context window, a choice may replace the argument the base launch binds
    with its own integer; a literal the base does not bind is unbound.
    """
    name = CONCURRENCY_ARGUMENTS.get(recipe.runtime.engine)
    bound = any(
        a.name == name and a.setting == "concurrency" for a in recipe.runtime.arguments
    )
    return [
        label
        for label, variant in option_variants(recipe)
        for argument in variant.runtime.arguments
        if argument.name == name
        and argument.setting != "concurrency"
        and not (
            bound
            and isinstance(argument.value, int)
            and not isinstance(argument.value, bool)
        )
    ]


# The capability a Model declares for each non-text input modality it accepts: the
# one table the API check and the Model modality guard share.
INPUT_MODALITY_CAPABILITIES: dict[str, CapabilityName] = {
    "image": CapabilityName.IMAGE_UNDERSTANDING,
    "audio": CapabilityName.AUDIO_UNDERSTANDING,
    "video": CapabilityName.VIDEO_UNDERSTANDING,
}


def endpoint_capabilities(
    recipe: RecipeDefinition,
    display: RecipeDisplay,
    model_displays: Mapping[str, ModelDisplay],
) -> set[CapabilityName]:
    """The display capabilities of the recipe's endpoint Models.

    ``model_displays`` is keyed by Model slug. A binding the display lists in ``component_bindings`` (a drafter, encoder,
    VAE or engram source) is part of the launch, not what it serves, so its
    Model's capabilities do not count.
    """

    return {
        CapabilityName(capability)
        for binding in recipe.models
        if display.is_endpoint(binding.id)
        for capability in model_displays[binding.model.slug].capabilities
    }


def served_capabilities(
    model_capabilities: Iterable[CapabilityName], api: RecipeApi | None
) -> tuple[CapabilityName, ...]:
    """The capabilities one recipe's launch serves, sorted by name.

    The one derivation the site, the Controller and vonkctl share. It starts
    from the endpoint Models' capabilities (``endpoint_capabilities``), replaces the input understanding ones with
    what the API accepts (a modality any option choice accepts counts), and
    drops ``tool-use`` / ``reasoning`` when the API says it has none. A recipe
    without an API document keeps its Models' capabilities.
    """

    capabilities = set(model_capabilities)
    if api is None:
        return tuple(sorted(capabilities))
    blocks = [api.api, *(choice.api for choice in api.option_choices)]
    known = [block for block in blocks if not isinstance(block, UnrecognisedApiBlock)]
    if len(known) != len(blocks):
        return tuple(sorted(capabilities))  # a newer mode: no usable facts
    blocks = known
    # A detection or job-generation route's image/video is its task's input,
    # not understanding: what it serves is the Models' own capability.
    understood = [
        block
        for block in blocks
        if not isinstance(block, DetectionApi | VideoGenerationApi | ImageGenerationApi)
    ]
    for modality, capability in INPUT_MODALITY_CAPABILITIES.items():
        capabilities.discard(capability)
        if any(getattr(accepted_modalities(block), modality) for block in understood):
            capabilities.add(capability)
    # Only a chat route states tools and reasoning; one that any route serves counts.
    # A realtime route states tools too, and never serves reasoning: its replies
    # are rendered with thinking off, so the Model's reasoning does not reach it.
    chat = [block for block in blocks if isinstance(block, ChatApi)]
    realtime = [block for block in blocks if isinstance(block, RealtimeApi)]
    if (chat or realtime) and all(
        block.tools.kind == "none" for block in [*chat, *realtime]
    ):
        capabilities.discard(CapabilityName.TOOL_USE)
    if (chat or realtime) and all(block.reasoning.kind == "none" for block in chat):
        capabilities.discard(CapabilityName.REASONING)
    return tuple(sorted(capabilities))


# The API modes each settings kind serves: the one table the kind/mode check reads.
KIND_MODES: dict[str, frozenset[str]] = {
    "generation": frozenset(
        {"chat", "audio_transcription", "audio_speech", "realtime"}
    ),
    "decision": frozenset({"decision"}),
    "embedding": frozenset({"embedding"}),
    "detection": frozenset({"detection"}),
    "job": frozenset({"video_generation", "image_generation"}),
}
# The capability a Model needs for each detection task its route serves.
DETECTION_TASK_CAPABILITIES: dict[str, CapabilityName] = {
    "detect": CapabilityName.OBJECT_DETECTION,
    "pose": CapabilityName.POSE_ESTIMATION,
    "open_vocab": CapabilityName.OBJECT_DETECTION,
}
# vLLM's own transcription upload and decode limits (environment variables,
# in MiB and seconds). A recipe that sets one states the same limit in its block;
# an upload limit above the gateway's edge bound states that bound, which is what
# a client can send.
VLLM_AUDIO_LIMITS: dict[str, tuple[str, int]] = {
    "VLLM_MAX_AUDIO_CLIP_FILESIZE_MB": ("max_file_bytes", 1 << 20),
    "VLLM_MAX_AUDIO_DECODE_DURATION_S": ("max_audio_seconds", 1),
}
_AUDIO_IN = ApiInputModalities(
    text=False, image=False, video=False, audio=True, pdf=False
)
_TEXT_IN = ApiInputModalities(
    text=True, image=False, video=False, audio=False, pdf=False
)
_AUDIO_TEXT_IN = ApiInputModalities(
    text=True, image=False, video=False, audio=True, pdf=False
)
_IMAGE_IN = ApiInputModalities(
    text=False, image=True, video=False, audio=False, pdf=False
)


class RecipeApiError(ValueError):
    """The API facts contradict the recipe's runtime or its Models."""


def accepted_modalities(block: ApiBlock) -> ApiInputModalities:
    """What the route takes in; an audio or detection mode fixes it by the endpoint."""

    if isinstance(block, AudioTranscriptionApi):
        return _AUDIO_IN
    if isinstance(block, DetectionApi):
        return _IMAGE_IN
    if isinstance(block, RealtimeApi):
        return _AUDIO_TEXT_IN if block.conversation else _AUDIO_IN
    if isinstance(block, AudioSpeechApi | VideoGenerationApi | ImageGenerationApi):
        return _TEXT_IN
    return block.input_modalities


def _choices(recipe: RecipeDefinition) -> Iterable[tuple[str, dict[str, str]]]:
    yield BASE_VARIANT, {}
    for option in recipe.options:
        for choice in option.choices:
            yield f"option {option.name}={choice.value}", {option.name: choice.value}


def option_variants(
    recipe: RecipeDefinition,
) -> Iterable[tuple[str, RecipeDefinition]]:
    """The base launch, then every single option choice merged in."""

    for label, choices in _choices(recipe):
        yield label, recipe.with_option_choices(choices)


def api_variants(
    recipe: RecipeDefinition, api: RecipeApi
) -> Iterable[tuple[str, RecipeDefinition, ApiBlock]]:
    """The base route, then every single option choice, with its block."""

    for label, choices in _choices(recipe):
        yield (
            label,
            recipe.with_option_choices(choices),
            api.for_choices(recipe, choices),
        )


def join_problems(found: dict[str, list[str]], variants: int) -> str:
    """Each distinct problem once, naming its variants unless all share it."""

    return "; ".join(
        message if len(labels) == variants else f"{message} ({', '.join(labels)})"
        for message, labels in found.items()
    )


def _argument(recipe: RecipeDefinition, name: str) -> object | None:
    """A runtime argument's literal value, ``"<setting>"`` markers aside."""

    for argument in recipe.runtime.arguments:
        if argument.name == name:
            return argument.value if argument.setting is None else argument.setting
    return None


def _is_set(recipe: RecipeDefinition, name: str) -> bool:
    value = _argument(recipe, name)
    return value is True or (isinstance(value, str) and value != "")


# vLLM never reads an environment variable for this; one adapter's wrapper
# does. adapters/deepseek/sfxnz-exl3-v41-vllm-dual/dsv41-vllm-wrapper.py:42-44
# turns LANGUAGE_MODEL_ONLY=1 into --language-model-only, so that kit's
# vision=text-only choice sets the variable. Keyed by build context, so a stock
# vLLM recipe setting the variable is still checked as served.
WRAPPER_LANGUAGE_MODEL_ONLY: dict[str, str] = {
    "adapters/deepseek/sfxnz-exl3-v41-vllm-dual": "LANGUAGE_MODEL_ONLY",
}


def _language_model_only(recipe: RecipeDefinition) -> bool:
    """True when the vLLM launch loads no multimodal tower (``--language-model-only``)."""

    if _is_set(recipe, "language-model-only"):
        return True
    variable = WRAPPER_LANGUAGE_MODEL_ONLY.get(str(recipe.execution.build.context.path))
    return variable is not None and any(
        item.name == variable and str(item.value) == "1"
        for item in recipe.runtime.environment
    )


def _mm_limits(recipe: RecipeDefinition) -> dict[str, object]:
    value = _argument(recipe, "limit-mm-per-prompt")
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            return {}
    return value if isinstance(value, dict) else {}


def integer_argument(
    recipe: RecipeDefinition,
    name: str,
    settings: RecipeGenerationSettings | RecipeDecisionSettings,
) -> int | None:
    """The integer a runtime argument carries, resolving a setting binding."""

    for argument in recipe.runtime.arguments:
        if argument.name != name:
            continue
        if argument.setting is None:
            value = argument.value
        else:
            bound = settings.knobs.get(argument.setting) or getattr(
                settings, argument.setting, None
            )
            value = bound.value if bound is not None else None
        return value if isinstance(value, int) and not isinstance(value, bool) else None
    return None


# gr8 serves ``min(--max-model-len, min(pool, cap_rows) - guard)`` per request
# (frontend/g6s2shim.py ``max_model_len``, the same in every pinned gr8 version), and
# its launcher accepts a max-model-len up to CAP, so a window at CAP is served as
# CAP - guard. ``cap_rows`` is the runtime's ``CAP`` floored to 64 rows
# (tools/launch/supervisor.py), or the context argument itself where it is the cap:
# DS41's ``--cap`` and the Inkling wrappers that turn ``--max-model-len`` into CAP
# (adapters/inkling/*/gr8-serve). The guard is 2 x the DFlash2 block (14) while
# ``DFLASH=1`` (engine/runtime/g6m4.cu ``guard_tokens = 2 * dfl::K``), else 2 x MTP
# (scheduler-rs ``Config::guard``); a build context that sets MTP in its kit
# says the value here, and anything unstated counts the larger DFlash2 guard.
GR8_CONTEXT_IS_CAP = frozenset(
    {
        "adapters/inkling/kindlingai-gr8-ink2-single",
        "adapters/inkling/kindlingai-gr8-ink2-k2-k3-k4-single",
    }
)
# DS41's tuned launch sets GR8_DS_MTP=5 for every tune (kindlingai/gr8 v1.3.1
# scripts/engine_args.sh:212,295-301).
GR8_KIT_MTP: dict[str, int] = {"adapters/deepseek/kindlingai-gr8-ds41f-four": 5}
GR8_DFLASH_GUARD = 2 * 7
ROW_PAGE = 64


def _gr8_guard(recipe: RecipeDefinition, environment: Mapping[str, str]) -> int:
    if environment.get("DFLASH") == "1":
        return GR8_DFLASH_GUARD
    if environment.get("MTP", "").isdigit():
        return 2 * int(environment["MTP"])
    kit = GR8_KIT_MTP.get(str(recipe.execution.build.context.path))
    return GR8_DFLASH_GUARD if kit is None else 2 * kit


def served_context(recipe: RecipeDefinition) -> int:
    """The most tokens one request may hold (prompt plus output) on this launch.

    ``recipe`` is the runtime an option choice compiles to (``with_option_choices``):
    the engine's context argument is the window, from ``context_tokens`` while it is
    bound and from the integer a choice replaced it with otherwise; on gr8 it is at
    most the row cap less the engine's guard. Without a context argument it is
    ``context_tokens``.
    """

    settings = recipe.settings
    assert isinstance(settings, RecipeGenerationSettings | RecipeDecisionSettings)
    context = settings.context_tokens.value
    names = CONTEXT_ARGUMENTS.get(recipe.runtime.engine, ())
    named = None
    for argument in recipe.runtime.arguments:
        if argument.name in names:
            named = argument.name
            if argument.setting is None and isinstance(argument.value, int):
                context = argument.value
            break
    if recipe.runtime.engine != "gr8":
        return context
    environment = {e.name: str(e.value) for e in recipe.runtime.environment}
    if environment.get("CAP", "").isdigit():
        cap = int(environment["CAP"])
    elif (
        named == "cap" or str(recipe.execution.build.context.path) in GR8_CONTEXT_IS_CAP
    ):
        cap = context
    else:
        return context  # the kit's own CAP, far above any window it serves
    return min(context, cap // ROW_PAGE * ROW_PAGE - _gr8_guard(recipe, environment))


def _audio_limit_problems(
    recipe: RecipeDefinition, block: AudioTranscriptionApi
) -> list[str]:
    if recipe.runtime.engine != "vllm":
        return []
    found: list[str] = []
    for item in recipe.runtime.environment:
        if item.name not in VLLM_AUDIO_LIMITS:
            continue
        field, unit = VLLM_AUDIO_LIMITS[item.name]
        try:
            limit = int(str(item.value)) * unit
        except ValueError:
            found.append(f"{item.name} is not an integer")
            continue
        if field == "max_file_bytes":
            limit = min(limit, MAX_AUDIO_FILE_BYTES)
        if getattr(block, field) != limit:
            found.append(f"{field} must be {limit}, as {item.name} sets")
    return found


def _audio_problems(
    recipe: RecipeDefinition, block: AudioTranscriptionApi | AudioSpeechApi
) -> list[str]:
    """An audio route has no token facts: only its modality and engine limits."""

    found: list[str] = []
    if isinstance(block, AudioTranscriptionApi):
        if recipe.runtime.engine == "vllm" and _language_model_only(recipe):
            found.append("audio input conflicts with --language-model-only")
        if recipe.runtime.engine == "vllm" and _mm_limits(recipe).get("audio") == 0:
            found.append("audio input conflicts with --limit-mm-per-prompt 0")
        found.extend(_audio_limit_problems(recipe, block))
    return found


def _context_argument_problems(
    authored: RecipeDefinition,
    recipe: RecipeDefinition,
    *,
    capped: bool,
    declarable: bool = True,
) -> list[str]:
    """The engine's context argument must be bound to ``context_tokens``.

    ``capped``: the block states its own prompt limit, which stands in for an
    engine with no such argument in this launch.
    """

    names = CONTEXT_ARGUMENTS.get(recipe.runtime.engine, ())
    present = [a for a in recipe.runtime.arguments if a.name in names]
    bound = {
        a.name for a in authored.runtime.arguments if a.setting == "context_tokens"
    }
    # A choice may replace the bound argument with its own window (an integer).
    found = [
        f"--{argument.name} must be bound to the context_tokens setting"
        for argument in present
        if argument.setting != "context_tokens"
        and not (
            argument.name in bound
            and isinstance(argument.value, int)
            and not isinstance(argument.value, bool)
        )
    ]
    if names and not present and not capped:
        found.append(
            f"no context argument (--{names[0]}) is bound to context_tokens; "
            "bind one" + (" or declare max_input_tokens" if declarable else "")
        )
    return found


def _problems(
    authored: RecipeDefinition, recipe: RecipeDefinition, block: ApiBlock
) -> list[str]:
    """What ``block`` states against ``recipe``, the runtime one choice compiles
    ``authored`` to."""

    settings = recipe.settings
    modes = KIND_MODES.get(settings.kind)
    if modes is None:
        return [
            "the recipe does not serve a generation, decision, embedding, detection or job route"
        ]
    if block.mode not in modes:
        return [f"a {settings.kind} recipe cannot serve a {block.mode} block"]
    if isinstance(block, AudioTranscriptionApi | AudioSpeechApi):
        return _audio_problems(recipe, block)
    if isinstance(block, EmbeddingApi | DetectionApi):
        return []
    if isinstance(block, VideoGenerationApi):
        return _video_job_problems(recipe, block)
    if isinstance(block, ImageGenerationApi):
        return _image_job_problems(recipe, block)
    if isinstance(block, RealtimeApi):
        return _realtime_problems(authored, recipe, block)
    if not isinstance(settings, RecipeGenerationSettings | RecipeDecisionSettings):
        return ["the recipe does not serve a generation or decision route"]
    engine = recipe.runtime.engine
    found = _context_argument_problems(
        authored, recipe, capped=block.max_input_tokens is not None
    )
    context = served_context(recipe)
    if block.max_input_tokens is not None and block.max_input_tokens > context:
        found.append(
            f"max_input_tokens exceeds the {context} tokens this launch serves"
        )
    # Below the context the gateway reads a null or setting-bound limit as the whole
    # context, so such a route states both limits as numbers (checked against the
    # window below; a block other choices share holds for the smallest of them).
    if context < settings.context_tokens.value and (
        block.max_input_tokens is None
        or (
            isinstance(block, ChatApi)
            and not isinstance(block.max_output_tokens, ApiTokenValue)
        )
    ):
        found.append(
            f"this launch serves {context} tokens, below context_tokens: state "
            f"max_input_tokens and max_output_tokens as numbers (at most {context})"
        )
    for modality in ("image", "video", "audio"):
        if not getattr(block.input_modalities, modality):
            continue
        if engine == "vllm" and _language_model_only(recipe):
            found.append(f"{modality} input conflicts with --language-model-only")
        if engine == "vllm" and _mm_limits(recipe).get(modality) == 0:
            found.append(f"{modality} input conflicts with --limit-mm-per-prompt 0")
    # llama-server reads other inputs through a projector, and only through one.
    if engine == "llama-cpp":
        accepts = any(
            getattr(block.input_modalities, modality)
            for modality in ("image", "video", "audio")
        )
        if accepts != _is_set(recipe, "mmproj"):
            found.append("image, video or audio input and --mmproj must come together")
    if isinstance(block, DecisionApi):
        found.extend(_unsent_layouts(recipe, block))
    if not isinstance(block, ChatApi):
        return found
    if (
        isinstance(block.max_output_tokens, ApiTokenValue)
        and block.max_output_tokens.value > context
    ):
        found.append(
            f"max_output_tokens exceeds the {context} tokens this launch serves"
        )
    if isinstance(block.default_output_tokens, ApiTokenValue) and (
        block.default_output_tokens.value > context
    ):
        found.append(
            f"default_output_tokens exceeds the {context} tokens this launch serves"
        )
    if isinstance(block.default_output_tokens, ApiTokenArgument):
        name = block.default_output_tokens.argument
        default = integer_argument(recipe, name, settings)
        if default is None:
            found.append(
                f"default_output_tokens names --{name}, which has no integer value"
            )
        elif default > context:
            found.append(
                f"default_output_tokens exceeds the {context} tokens this launch serves"
            )
    found.extend(_unserved_choices(block))
    # The engine then stops an open reply at its own default, not at the context.
    if (
        engine == "tensorfold"
        and isinstance(block.default_output_tokens, ApiRemainingContext)
        and not _is_set(recipe, "max-tokens")
    ):
        found.append(
            "default_output_tokens is TensorFold's own default without --max-tokens; "
            "state it as a number"
        )
    if engine == "llama-cpp":
        slots = _argument(recipe, CONCURRENCY_ARGUMENTS[engine])
        if slots == "concurrency" and settings.concurrency is not None:
            slots = settings.concurrency.value
        # --kv-unified: the slots share one pool, so a request may use all of it.
        if (
            isinstance(slots, int)
            and not isinstance(slots, bool)
            and slots > 1
            and not _is_set(recipe, "kv-unified")
        ):
            share = context // slots
            if block.max_input_tokens is None or block.max_input_tokens > share:
                found.append(
                    f"--parallel {slots} gives each request {share} tokens; "
                    "max_input_tokens must say so"
                )
    return found


def _unserved_choices(block: ChatApi) -> list[str]:
    """Reasoning levels and tool choices no route lists, whatever its engine."""

    found: list[str] = []
    if (
        isinstance(block.reasoning, ApiReasoningAlwaysOn)
        and isinstance(block.reasoning.effort, ApiReasoningEffortLevels)
        and "none" in block.reasoning.effort.levels
    ):
        found.append("always-on reasoning has no effort level 'none'")
    if isinstance(block.tools, ApiToolsSupported) and "none" in block.tools.tool_choice:
        found.append("tool_choice 'none' is implied: do not list it")
    return found


_SIZE_VALUE = re.compile(r"^[1-9][0-9]*x[1-9][0-9]*$")


def _is_int_knob(knob: RecipeJobKnob | None) -> bool:
    return knob is not None and type(knob.value) is int and knob.allowed_values is None


def _job_size_problems(
    knobs: Mapping[str, RecipeJobKnob], size: ApiJobSize
) -> list[str]:
    if isinstance(size, ApiJobSizeWidthHeight):
        found: list[str] = []
        for label, name in (
            ("width_knob", size.width_knob),
            ("height_knob", size.height_knob),
        ):
            if not _is_int_knob(knobs.get(name)):
                found.append(f"{label} {name!r} must name an integer job knob")
        return found
    if isinstance(size, ApiJobSizeKnob):
        knob = knobs.get(size.knob)
        if (
            knob is None
            or knob.allowed_values is None
            or not all(
                isinstance(item, str) and _SIZE_VALUE.fullmatch(item) is not None
                for item in knob.allowed_values
            )
        ):
            return [
                f"size knob {size.knob!r} must name a string enum knob of WxH values"
            ]
    return []


def _video_job_problems(
    recipe: RecipeDefinition, block: VideoGenerationApi
) -> list[str]:
    interface = recipe.interfaces[0]
    if (
        not isinstance(interface, RecipeJobInterface)
        or interface.adapter != "video-job"
    ):
        return ["a video_generation block requires a video-job interface"]
    if not isinstance(recipe.settings, RecipeJobSettings):
        return ["a video_generation block requires job settings"]
    found: list[str] = []
    in_slots = {
        slot.id: slot
        for slot in (
            interface.input.slots if interface.input and interface.input.slots else ()
        )
    }
    out_slots = {slot.id: slot for slot in interface.output.slots}
    prompt = in_slots.get(block.prompt_slot)
    if prompt is None or "text/plain" not in prompt.media_types:
        found.append(
            f"prompt_slot {block.prompt_slot!r} must name a text/plain input slot"
        )
    output = out_slots.get(block.output_slot)
    if output is None or not any(m.startswith("video/") for m in output.media_types):
        found.append(
            f"output_slot {block.output_slot!r} must name a video/* output slot"
        )
    for label, slot_id in (
        ("first_frame_slot", block.first_frame_slot),
        ("last_frame_slot", block.last_frame_slot),
    ):
        if slot_id is None:
            continue
        slot = in_slots.get(slot_id)
        if slot is None or not any(m.startswith("image/") for m in slot.media_types):
            found.append(f"{label} {slot_id!r} must name an image/* input slot")
    if block.reference_slot is not None and block.reference_slot not in in_slots:
        found.append(f"reference_slot {block.reference_slot!r} must name an input slot")
    knobs = recipe.settings.knobs
    found.extend(_job_size_problems(knobs, block.size))
    if isinstance(
        block.length, ApiVideoLengthFrames | ApiVideoLengthSeconds
    ) and not _is_int_knob(knobs.get(block.length.knob)):
        found.append(f"length knob {block.length.knob!r} must name an integer job knob")
    if block.seed_knob is not None and not _is_int_knob(knobs.get(block.seed_knob)):
        found.append(f"seed_knob {block.seed_knob!r} must name an integer job knob")
    return found


def _image_job_problems(
    recipe: RecipeDefinition, block: ImageGenerationApi
) -> list[str]:
    interface = recipe.interfaces[0]
    if (
        not isinstance(interface, RecipeJobInterface)
        or interface.adapter != "image-job"
    ):
        return ["an image_generation block requires an image-job interface"]
    if not isinstance(recipe.settings, RecipeJobSettings):
        return ["an image_generation block requires job settings"]
    found: list[str] = []
    in_slots = {
        slot.id: slot
        for slot in (
            interface.input.slots if interface.input and interface.input.slots else ()
        )
    }
    out_slots = {slot.id: slot for slot in interface.output.slots}
    prompt = in_slots.get(block.prompt_slot)
    if prompt is None or "text/plain" not in prompt.media_types:
        found.append(
            f"prompt_slot {block.prompt_slot!r} must name a text/plain input slot"
        )
    if block.image_slot is not None:
        slot = in_slots.get(block.image_slot)
        if slot is None or not any(m.startswith("image/") for m in slot.media_types):
            found.append(
                f"image_slot {block.image_slot!r} must name an image/* input slot"
            )
    output = out_slots.get(block.output_slot)
    if output is None or not any(m.startswith("image/") for m in output.media_types):
        found.append(
            f"output_slot {block.output_slot!r} must name an image/* output slot"
        )
    knobs = recipe.settings.knobs
    found.extend(_job_size_problems(knobs, block.size))
    if block.seed_knob is not None and not _is_int_knob(knobs.get(block.seed_knob)):
        found.append(f"seed_knob {block.seed_knob!r} must name an integer job knob")
    return found


def _realtime_problems(
    authored: RecipeDefinition, recipe: RecipeDefinition, block: RealtimeApi
) -> list[str]:
    """A realtime route's context is the recipe's own ``context_tokens``.

    The block names the setting, and the launch binds the engine's context
    argument to it, so no number can drift from what is served.
    """

    found = _context_argument_problems(authored, recipe, capped=False, declarable=False)
    if not isinstance(block.max_context_tokens, ApiTokenSetting):
        found.append("max_context_tokens must be bound to the context_tokens setting")
    return found


def _unsent_layouts(recipe: RecipeDefinition, block: DecisionApi) -> list[str]:
    """Declared layouts no serving check sends, so no hardware run proves them.

    A word a newer contract added (``UnrecognisedWord``, kept only by a consumer
    read) is the newer producer's to prove, never this reader's.
    """

    sent = set()
    for check in recipe.validation.serving.checks:
        if isinstance(check.request, RecipeHttpServingRequest) and (
            check.kind == "openai.systemone"
        ):
            request = SystemOneRequest.model_validate_json(
                json.dumps(check.request.body)
            )
            if request.read_kwargs is not None:
                sent.add(request.read_kwargs.decision_attention_layout)
    return [
        f"decision_attention_layouts lists {layout}, but no serving check sends it"
        for layout in block.decision_attention_layouts
        if not isinstance(layout, UnrecognisedWord) and layout not in sent
    ]


def check_recipe_api(recipe: RecipeDefinition, api: RecipeApi) -> None:
    """Raise ``RecipeApiError`` for every fact that contradicts the recipe."""

    found: dict[str, list[str]] = {}
    count = 0
    try:
        require_api_of(api, recipe.identity)
        for label, effective, block in api_variants(recipe, api):
            count += 1
            for item in _problems(recipe, effective, block):
                found.setdefault(item, []).append(label)
    except ValueError as error:  # RecipeOptionError is a ValueError
        raise RecipeApiError(str(error)) from error
    if found:
        raise RecipeApiError(join_problems(found, count))


def _undeclared_vllm_inputs(
    recipe: RecipeDefinition, block: ApiBlock, served: ModelDisplay | None
) -> list[str]:
    """Inputs a vLLM launch serves for its Model that the block leaves out.

    vLLM loads every input its model class supports unless the launch switches
    one off (``--language-model-only``, or a ``--limit-mm-per-prompt`` of 0;
    a wrapper's environment switch only through ``WRAPPER_LANGUAGE_MODEL_ONLY``;
    an omitted modality keeps vLLM's default limit). The served Model (the
    first selection) states which inputs its checkpoint takes, as modality
    plus understanding capability. Only vLLM is checked: other engines need a
    flag or a projector per modality, so they stay case by case.
    """

    if recipe.runtime.engine != "vllm" or served is None:
        return []
    if not isinstance(block, ChatApi | DecisionApi):
        return []
    if _language_model_only(recipe):
        return []
    limits = _mm_limits(recipe)
    return [
        f"the vLLM launch serves the Model's {modality} input "
        f"(no --language-model-only, no --limit-mm-per-prompt {modality}: 0); "
        f"declare {modality} input"
        for modality, capability in INPUT_MODALITY_CAPABILITIES.items()
        if modality in served.modalities
        and capability in served.capabilities
        and limits.get(modality) != 0
        and not getattr(block.input_modalities, modality)
    ]


def check_api_models(
    recipe: RecipeDefinition, api: RecipeApi, models: Iterable[ModelDisplay]
) -> None:
    """Raise unless some selected Model declares each modality the API accepts.

    The modalities and capabilities are Model display facts, so the caller
    passes the displays of the Models the recipe selects.
    """

    selected = list(models)
    served = selected[0] if selected else None
    found: dict[str, list[str]] = {}
    count = 0
    for label, effective, block in api_variants(recipe, api):
        count += 1
        wanted = accepted_modalities(block)
        for item in _undeclared_vllm_inputs(effective, block, served):
            found.setdefault(item, []).append(label)
        if isinstance(block, AudioSpeechApi) and not any(
            "audio" in m.modalities
            and CapabilityName.AUDIO_GENERATION in m.capabilities
            for m in selected
        ):
            found.setdefault(
                "audio output needs a Model with the audio modality "
                f"and the {CapabilityName.AUDIO_GENERATION} capability",
                [],
            ).append(label)
        if isinstance(block, EmbeddingApi) and not any(
            "embeddings" in m.modalities and CapabilityName.EMBEDDING in m.capabilities
            for m in selected
        ):
            found.setdefault(
                "an embedding route needs a Model with the embeddings modality "
                f"and the {CapabilityName.EMBEDDING} capability",
                [],
            ).append(label)
        if isinstance(block, RealtimeApi):
            needed = {CapabilityName.SPEECH_RECOGNITION: "streaming transcription"}
            if block.audio_output:
                needed[CapabilityName.TEXT_TO_SPEECH] = "audio output"
            if block.conversation:
                needed[CapabilityName.CHAT] = "a conversation"
            if block.tools.kind == "supported":
                needed[CapabilityName.TOOL_USE] = "tools"
            for capability, why in needed.items():
                if not any(capability in m.capabilities for m in selected):
                    found.setdefault(
                        f"a realtime route with {why} needs a Model with the "
                        f"{capability} capability",
                        [],
                    ).append(label)
        if isinstance(block, VideoGenerationApi):
            if not any(
                "video" in m.modalities
                and CapabilityName.VIDEO_GENERATION in m.capabilities
                for m in selected
            ):
                found.setdefault(
                    "a video_generation route needs a Model with the video "
                    f"modality and the {CapabilityName.VIDEO_GENERATION} capability",
                    [],
                ).append(label)
            continue
        if isinstance(block, ImageGenerationApi):
            interface = effective.interfaces[0]
            in_slots = (
                {slot.id: slot for slot in interface.input.slots}
                if isinstance(interface, RecipeJobInterface)
                and interface.input
                and interface.input.slots
                else {}
            )
            image_slot = (
                in_slots.get(block.image_slot) if block.image_slot is not None else None
            )
            needed_caps: list[CapabilityName] = []
            if image_slot is None or image_slot.min_files == 0:
                needed_caps.append(CapabilityName.IMAGE_GENERATION)
            if image_slot is not None:
                needed_caps.append(CapabilityName.IMAGE_EDITING)
            for cap in needed_caps:
                if not any(
                    "image" in m.modalities and cap in m.capabilities for m in selected
                ):
                    found.setdefault(
                        "an image_generation route needs a Model with the image "
                        f"modality and the {cap} capability",
                        [],
                    ).append(label)
            continue
        if isinstance(block, DetectionApi):
            wanted_capability = DETECTION_TASK_CAPABILITIES[block.task]
            if not any(
                "image" in m.modalities and wanted_capability in m.capabilities
                for m in selected
            ):
                found.setdefault(
                    f"a {block.task} detection route needs a Model with the image "
                    f"modality and the {wanted_capability} capability",
                    [],
                ).append(label)
            continue  # the image is the task's input, not understanding
        for modality, capability in INPUT_MODALITY_CAPABILITIES.items():
            if getattr(wanted, modality) and not any(
                modality in m.modalities and capability in m.capabilities
                for m in selected
            ):
                found.setdefault(
                    f"{modality} input needs a Model with the {modality} modality "
                    f"and the {capability} capability",
                    [],
                ).append(label)
    if found:
        raise RecipeApiError(join_problems(found, count))

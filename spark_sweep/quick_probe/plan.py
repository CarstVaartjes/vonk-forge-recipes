"""Which lanes a launch gets, from the facts it publishes: its API block and its runtime.

Nothing is asked of a route its facts do not claim: no tool lane without declared tools,
no image lane without image input, no prompt larger than the served window less the
answer and a margin, no burst beyond the launch's declared concurrency. A lane left out
is absent from the result (it does not apply); it is never a gap.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

from vonk_forge_contracts import QuickProbeLane
from vonk_forge_contracts.api import (
    ApiBlock,
    ApiToolsSupported,
    AudioSpeechApi,
    AudioTranscriptionApi,
    ChatApi,
    EmbeddingApi,
)
from vonk_forge_contracts.recipe import RecipeDefinition

from ..chat_probe import ChatFacts
from ..soak_load import context_tokens

DECODE_TOKENS = 512
PREFILL_8K_TOKENS = 8192
PREFILL_32K_TOKENS = 32768
BURST_PROMPT_TOKENS = 2048
BURST_TOKENS = 256
BURST_MAXIMUM = 4
# A visible answer's allowance (needle, tool call, image): enough for a short reply.
ANSWER_TOKENS = 512
# Room for the chat template and the instruction around a sized prompt.
MARGIN_TOKENS = 512
EMBEDDING_BATCH = 32
EMBEDDING_WORD_TOKENS = 64


@dataclass(frozen=True)
class ProbePlan:
    """One launch's probe: its lanes and the facts the lanes shape their requests by."""

    alias: str
    lanes: frozenset[QuickProbeLane]
    nonce: str
    api: ApiBlock
    facts: ChatFacts | None = None
    concurrency: int = 1
    # The launch's value of every option the recipe declares, defaults included: the
    # figures are this choice set's (``QuickProbeResult.option_choices``).
    option_choices: Mapping[str, str] = field(default_factory=dict)


def _fits(window: int | None, prompt: int, answer: int) -> bool:
    return window is None or prompt + answer + MARGIN_TOKENS <= window


def _window(api: ChatApi, launch: RecipeDefinition) -> int | None:
    sizes = [
        size
        for size in (context_tokens(launch), api.max_input_tokens)
        if size is not None
    ]
    return min(sizes) if sizes else None


def _concurrency(launch: RecipeDefinition) -> int:
    declared = getattr(launch.settings, "concurrency", None)
    return declared.value if declared is not None else 1


def _chat_lanes(
    api: ChatApi, launch: RecipeDefinition, concurrency: int
) -> set[QuickProbeLane]:
    window = _window(api, launch)
    lanes: set[QuickProbeLane] = set()
    if api.streaming and _fits(window, 256, DECODE_TOKENS):
        lanes |= {QuickProbeLane.DECODE_CODE, QuickProbeLane.DECODE_PROSE}
    if api.streaming and _fits(window, PREFILL_8K_TOKENS, DECODE_TOKENS):
        lanes.add(QuickProbeLane.PREFILL_8K)
    if api.streaming and _fits(window, PREFILL_32K_TOKENS, ANSWER_TOKENS):
        lanes |= {QuickProbeLane.PREFILL_32K, QuickProbeLane.NEEDLE_32K}
    if (
        api.streaming
        and concurrency >= 2
        and _fits(window, BURST_PROMPT_TOKENS, BURST_TOKENS)
    ):
        lanes.add(QuickProbeLane.BURST_C4)
    if isinstance(api.tools, ApiToolsSupported) and (
        {"auto", "required"} & set(map(str, api.tools.tool_choice))
    ):
        lanes.add(QuickProbeLane.TOOL_CALL)
    if api.input_modalities.image:
        lanes.add(QuickProbeLane.VISION)
    return lanes


def plan_for(
    api: ApiBlock,
    launch: RecipeDefinition,
    alias: str,
    *,
    nonce: str,
    facts: ChatFacts | None = None,
) -> ProbePlan | None:
    """The probe of this launch; None when no lane applies (a decision route, say)."""
    concurrency = _concurrency(launch)
    lanes: set[QuickProbeLane] = set()
    match api:
        case ChatApi():
            lanes = _chat_lanes(api, launch, concurrency)
        case EmbeddingApi() if api.max_input_tokens >= EMBEDDING_WORD_TOKENS:
            lanes = {QuickProbeLane.EMBEDDING}
        case AudioSpeechApi() if "wav" in map(str, api.response_formats):
            lanes = {QuickProbeLane.SPEECH}
        case AudioTranscriptionApi() if "wav" in map(str, api.input_formats):
            lanes = {QuickProbeLane.TRANSCRIPTION}
        case _:
            pass
    if not lanes:
        return None
    return ProbePlan(
        alias=alias,
        lanes=frozenset(lanes),
        nonce=nonce,
        api=api,
        facts=facts,
        concurrency=concurrency,
    )

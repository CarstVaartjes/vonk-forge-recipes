"""Prefill lanes: a long prompt cold, then the same bytes again at once.

The time to the first token of the cold request is the prompt's prefill; the replay's
shows whether the route reuses the prefix it just read. The 32K prompt carries one fact
half-way (the needle) and asks it back, so one request yields both lanes.
"""

from __future__ import annotations

from typing import Any

from vonk_forge_contracts import QuickProbeGap, QuickProbeLane
from vonk_forge_contracts.quick_probe import (
    CheckMeasure,
    PrefillMeasure,
    QuickProbeLaneResult,
)

from . import corpus
from .bodies import answer_body, user
from .budget import Budget
from .client import ProbeClient, ProbeGapError, StreamTrace
from .decode import ms, rate
from .plan import PREFILL_8K_TOKENS, PREFILL_32K_TOKENS, ProbePlan

PREFILL_SECONDS = 120.0
PREFILL_ANSWER_TOKENS = 8


def _measure(cold: StreamTrace, replay: StreamTrace | None) -> PrefillMeasure:
    if cold.first is None:
        raise ProbeGapError(QuickProbeGap.NO_OUTPUT, "no token streamed")
    ttft = cold.first - cold.started
    replay_ttft = (
        replay.first - replay.started
        if replay is not None and replay.first is not None
        else None
    )
    return PrefillMeasure(
        prompt_tokens=cold.prompt_tokens,
        ttft_ms=ms(ttft),
        prefill_tokens_per_second=rate(cold.prompt_tokens or 0, ttft),
        replay_ttft_ms=ms(replay_ttft) if replay_ttft is not None else None,
        replay_speedup=round(ttft / replay_ttft, 2)
        if replay_ttft is not None and replay_ttft > 0 and ttft > 0
        else None,
    )


def _replay(
    body: dict[str, Any], client: ProbeClient, budget: Budget
) -> StreamTrace | None:
    """The same prompt bytes again, read to their first token only."""
    try:
        return client.stream_chat(
            body, budget.timeout(PREFILL_SECONDS), first_only=True
        )
    except ProbeGapError:
        return None


def prefill_8k(
    plan: ProbePlan, client: ProbeClient, budget: Budget
) -> list[QuickProbeLaneResult]:
    text = corpus.document(PREFILL_8K_TOKENS, corpus.SEED + 8, plan.nonce)
    body = {
        "model": plan.alias,
        "messages": user(text + "\n\nReply with the word done."),
        "max_tokens": PREFILL_ANSWER_TOKENS,
    }
    cold = client.stream_chat(body, budget.timeout(PREFILL_SECONDS))
    measure = _measure(cold, _replay(body, client, budget))
    return [QuickProbeLaneResult(lane=QuickProbeLane.PREFILL_8K, measure=measure)]


def prefill_32k(
    plan: ProbePlan, client: ProbeClient, budget: Budget
) -> list[QuickProbeLaneResult]:
    needle = corpus.needle_document(PREFILL_32K_TOKENS, corpus.SEED + 32, plan.nonce)
    body = answer_body(plan, user(needle.text + "\n\n" + needle.question))
    cold = client.stream_chat(body, budget.timeout(PREFILL_SECONDS))
    measure = _measure(cold, _replay(body, client, budget))
    assert cold.last is not None  # _measure saw a first token
    passed = needle.value in cold.text
    # No visible answer, or one its token budget cut before the value: not measured.
    cut = not passed and cold.finish_reason == "length"
    found = (
        QuickProbeLaneResult(
            lane=QuickProbeLane.NEEDLE_32K,
            measure=CheckMeasure(
                passed=passed, latency_ms=ms(cold.last - cold.started)
            ),
        )
        if cold.text.strip() and not cut
        else QuickProbeLaneResult(
            lane=QuickProbeLane.NEEDLE_32K, gap=QuickProbeGap.NO_OUTPUT
        )
    )
    return [
        QuickProbeLaneResult(lane=QuickProbeLane.PREFILL_32K, measure=measure),
        found,
    ]

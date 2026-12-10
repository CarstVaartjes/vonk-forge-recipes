"""Decode lanes: one warm streamed answer each, scored from its first to its last token.

The warm-up request before them is never scored: the first requests after a run starts
can stall once (a lazily built plan, a page cache), and that stall is not decode speed.
"""

from __future__ import annotations

from vonk_forge_contracts import QuickProbeGap, QuickProbeLane
from vonk_forge_contracts.quick_probe import DecodeMeasure, QuickProbeLaneResult

from . import corpus
from .bodies import answer_body, decode_body, user
from .budget import Budget
from .client import ProbeClient, ProbeGapError, StreamTrace
from .plan import DECODE_TOKENS, ProbePlan

DECODE_SECONDS = 90.0
WARM_UP_SECONDS = 60.0
WARM_UP_TOKENS = 16


def ms(seconds: float) -> float:
    return round(max(0.0, seconds) * 1000, 1)


def rate(tokens: int, seconds: float) -> float | None:
    return round(tokens / seconds, 2) if tokens > 0 and seconds > 0 else None


def warm_up(plan: ProbePlan, client: ProbeClient, budget: Budget) -> bool:
    """One short answer nobody scores: whether the route answered it with a token.

    The same request asks, after a lane's error, whether the route still serves.
    """
    try:
        trace = client.stream_chat(
            answer_body(plan, user(corpus.WARM_UP), max_tokens=WARM_UP_TOKENS),
            budget.timeout(WARM_UP_SECONDS),
        )
    except ProbeGapError:
        return False
    return trace.first is not None


def decode_measure(trace: StreamTrace) -> DecodeMeasure:
    if trace.first is None or trace.last is None:
        raise ProbeGapError(QuickProbeGap.NO_OUTPUT, "no token streamed")
    tokens = trace.output_tokens
    return DecodeMeasure(
        output_tokens=tokens,
        reasoning_tokens=trace.reasoning_tokens,
        ttft_ms=ms(trace.first - trace.started),
        tokens_per_second=rate(tokens - 1, trace.last - trace.first),
        last_token_ms=ms(trace.last - trace.started),
        temperature=trace.temperature,
    )


def _decode(
    lane: QuickProbeLane,
    task: str,
    plan: ProbePlan,
    client: ProbeClient,
    budget: Budget,
) -> list[QuickProbeLaneResult]:
    trace = client.stream_chat(
        decode_body(plan, task, DECODE_TOKENS), budget.timeout(DECODE_SECONDS)
    )
    return [QuickProbeLaneResult(lane=lane, measure=decode_measure(trace))]


def decode_code(
    plan: ProbePlan, client: ProbeClient, budget: Budget
) -> list[QuickProbeLaneResult]:
    return _decode(QuickProbeLane.DECODE_CODE, corpus.CODE_TASK, plan, client, budget)


def decode_prose(
    plan: ProbePlan, client: ProbeClient, budget: Budget
) -> list[QuickProbeLaneResult]:
    return _decode(QuickProbeLane.DECODE_PROSE, corpus.PROSE_TASK, plan, client, budget)

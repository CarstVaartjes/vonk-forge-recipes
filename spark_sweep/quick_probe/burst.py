"""The burst lane: up to four mid-size streams started one second apart.

Each later stream's prefill lands while the earlier ones decode, so the longest pause
between two tokens of one stream shows how the route shares its work; the tokens of all
streams over the burst's span are what it serves together.
"""

from __future__ import annotations

from concurrent.futures import wait

from vonk_forge_contracts import QuickProbeGap, QuickProbeLane
from vonk_forge_contracts.quick_probe import BurstMeasure, QuickProbeLaneResult

from ..fanout import DaemonExecutor
from . import corpus
from .bodies import decode_body
from .budget import Budget
from .client import ProbeClient, ProbeGapError, StreamTrace
from .decode import ms, rate
from .plan import BURST_MAXIMUM, BURST_PROMPT_TOKENS, BURST_TOKENS, ProbePlan

BURST_SECONDS = 120.0
STAGGER_SECONDS = 1.0


def burst(
    plan: ProbePlan, client: ProbeClient, budget: Budget
) -> list[QuickProbeLaneResult]:
    count = min(BURST_MAXIMUM, plan.concurrency)
    timeout = budget.timeout(BURST_SECONDS)
    begun = budget.clock()

    def stream(index: int) -> StreamTrace:
        budget.sleep(max(0.0, begun + index * STAGGER_SECONDS - budget.clock()))
        text = corpus.document(
            BURST_PROMPT_TOKENS, corpus.SEED + 100 + index, plan.nonce
        )
        body = decode_body(plan, text + "\n\n" + corpus.BURST_TASK, BURST_TOKENS)
        return client.stream_chat(body, timeout)

    # Daemon threads: a stream in flight never holds up an interrupted sweep's exit.
    pending = [DaemonExecutor().submit(stream, index) for index in range(count)]
    # Every stream ends before the next lane measures, even when one of them failed.
    wait(pending)
    traces = [future.result() for future in pending]
    lasts = [t.last for t in traces if t.last is not None]
    if len(lasts) < count:
        raise ProbeGapError(QuickProbeGap.NO_OUTPUT, "a stream streamed no token")
    span = max(lasts) - begun
    tokens = sum(t.output_tokens for t in traces)
    measure = BurstMeasure(
        requests=count,
        output_tokens=tokens,
        aggregate_tokens_per_second=rate(tokens, span),
        max_gap_ms=ms(max(t.max_gap for t in traces)),
        last_token_ms=ms(span),
    )
    return [QuickProbeLaneResult(lane=QuickProbeLane.BURST_C4, measure=measure)]

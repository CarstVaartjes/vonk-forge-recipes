"""Running one probe: its steps in a fixed order within one deadline, never a verdict.

The order is data (:data:`STEPS`), not state: the sweep keeps the only durable state,
the lane's ``PROBING`` phase (``SLOT_EDGES``). Each step yields its lanes' results; a
step whose request does not answer as asked yields a gap for each of its lanes, and a
step the deadline leaves no time for yields ``budget``. Only the route's answers and
transport become gaps (``ProbeGapError``): a fault in the probe's own code propagates,
so the sweep records it as the probe's crash, never as the recipe's.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from datetime import datetime
from enum import StrEnum
from typing import NamedTuple

from vonk_forge_contracts import (
    CURRENT_QUICK_PROBE_SUITE,
    QuickProbeGap,
    QuickProbeLane,
    QuickProbeLaneResult,
    QuickProbeResult,
)
from vonk_forge_contracts.api import ChatApi

from .budget import Budget
from .burst import burst
from .client import ProbeClient, ProbeGapError
from .decode import decode_code, decode_prose, warm_up
from .media import embedding, speech, transcription, vision
from .plan import ProbePlan
from .prefill import prefill_8k, prefill_32k
from .tool_call import tool_call

Lanes = list[QuickProbeLaneResult]


class ProbeStep(NamedTuple):
    lanes: tuple[QuickProbeLane, ...]
    run: Callable[[ProbePlan, ProbeClient, Budget], Lanes]


#: What runs, in this order: the cheap, telling lanes first, so a short budget keeps them.
STEPS: tuple[ProbeStep, ...] = (
    ProbeStep((QuickProbeLane.DECODE_CODE,), decode_code),
    ProbeStep((QuickProbeLane.PREFILL_8K,), prefill_8k),
    ProbeStep((QuickProbeLane.BURST_C4,), burst),
    ProbeStep((QuickProbeLane.DECODE_PROSE,), decode_prose),
    ProbeStep((QuickProbeLane.TOOL_CALL,), tool_call),
    ProbeStep((QuickProbeLane.VISION,), vision),
    ProbeStep((QuickProbeLane.PREFILL_32K, QuickProbeLane.NEEDLE_32K), prefill_32k),
    ProbeStep((QuickProbeLane.EMBEDDING,), embedding),
    ProbeStep((QuickProbeLane.SPEECH,), speech),
    ProbeStep((QuickProbeLane.TRANSCRIPTION,), transcription),
)
#: The lanes that stream a chat answer: a warm-up goes first, unscored.
WARMED = frozenset(
    {
        QuickProbeLane.DECODE_CODE,
        QuickProbeLane.DECODE_PROSE,
        QuickProbeLane.PREFILL_8K,
        QuickProbeLane.PREFILL_32K,
        QuickProbeLane.BURST_C4,
    }
)


class ProbeRowStatus(StrEnum):
    """The status of a ``quick-probe`` results row: how much it measured."""

    MEASURED = "measured"  # every planned lane
    PARTIAL = "partial"  # some lanes
    UNMEASURED = "unmeasured"  # none


def row_status(result: QuickProbeResult) -> ProbeRowStatus:
    if result.measured == len(result.lanes):
        return ProbeRowStatus.MEASURED
    return ProbeRowStatus.PARTIAL if result.measured else ProbeRowStatus.UNMEASURED


def gaps(
    lanes: frozenset[QuickProbeLane], gap: QuickProbeGap
) -> list[QuickProbeLaneResult]:
    return [QuickProbeLaneResult(lane=lane, gap=gap) for lane in lanes]


def result(
    content_sha256: str,
    option_choices: Mapping[str, str],
    measured_at: datetime,
    lanes: Lanes,
    cold_first_request_ms: float | None = None,
) -> QuickProbeResult:
    order = [str(lane) for lane in QuickProbeLane]
    return QuickProbeResult(
        content_sha256=content_sha256,
        suite=CURRENT_QUICK_PROBE_SUITE,
        option_choices=dict(option_choices),
        measured_at=measured_at,
        cold_first_request_ms=cold_first_request_ms,
        lanes=tuple(sorted(lanes, key=lambda item: order.index(str(item.lane)))),
    )


#: A lane's error that may mean the engine died after the smoke, not a refusal of the lane.
_ASK_AGAIN = frozenset({QuickProbeGap.REFUSED, QuickProbeGap.NO_ANSWER})


def run_probe(
    plan: ProbePlan, client: ProbeClient, budget: Budget, results: Lanes | None = None
) -> Lanes:
    """Every planned lane's result: a measure or a gap, never an exception of the route's.

    Each finished lane is appended to ``results`` as it ends (a caller that stops the
    probe keeps what it already measured), and the same list is returned.

    An error answer is the lane's only while the route still serves (the smoke's rule:
    asked again, a short chat still answers). A chat route that no longer serves ended:
    that lane and every lane after it read ``ended`` and the probe stops.
    """
    results = [] if results is None else results
    chat = isinstance(plan.api, ChatApi)
    if plan.lanes & WARMED:
        warm_up(plan, client, budget)
    for step in STEPS:
        wanted = frozenset(step.lanes) & plan.lanes
        if not wanted:
            continue
        try:
            produced = [
                item for item in step.run(plan, client, budget) if item.lane in wanted
            ]
        except ProbeGapError as error:
            gap = budget.gap(error)
            if chat and gap in _ASK_AGAIN and not warm_up(plan, client, budget):
                done = {item.lane for item in results}
                results.extend(gaps(plan.lanes - done, QuickProbeGap.ENDED))
                return results
            produced = gaps(wanted, gap)
        results.extend(produced)
    return results

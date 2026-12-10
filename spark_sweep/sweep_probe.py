"""The quick probe after a pass (methods of ``Sweep``): a held lane that never costs a verdict.

A serving recipe whose smoke passed, outside an owner window, moves to ``PROBING``
instead of ``FINISHED`` when its published facts give the probe any lane
(``quick_probe.plan``). The pass is already recorded. The probe runs on an executor
thread within ``PROBE_SECONDS`` and ends with one ``quick-probe`` results row carrying
the public ``QuickProbeResult``; the evidence keeps it beside the records, keyed
(content, suite), and the catalog publishes it. Nothing here records, fails or requeues
the recipe: whatever would (an owner load, a stop, the run gone) ends the probe with
its row through the hold path (``_end_hold``), and a lane that ended before it finished
reads ``ended``. A restarted sweep runs the probe again while its time lasts.
"""

from __future__ import annotations

import secrets
import threading
import time
from concurrent.futures import Future
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel

from recipe_tooling.qualification.status import QualificationEvidenceStep
from vonk_forge_contracts import QuickProbeGap, QuickProbeLane, QuickProbeLaneResult

from . import memory
from .catalog import Recipe
from .chat_probe import chat_facts
from .identity import AcceptedRequest
from .quick_probe.budget import PROBE_SECONDS, Budget
from .quick_probe.client import HttpProbeClient
from .quick_probe.plan import ProbePlan, plan_for
from .quick_probe.runner import gaps, result, row_status, run_probe
from .smoke import HttpConfig
from .sweep_contract import HoldEnd, SweepSlotPhase

if TYPE_CHECKING:
    from .run import Sweep

# The sweep's own backstop past the probe's deadline: requests time out on that deadline,
# so this only ends a worker stuck outside a request.
PROBE_GRACE_SECONDS = 60.0


class ProbeHold(BaseModel):
    """A probing lane's durable state, kept in its slot (``slot["quick_probe"]``)."""

    started_at: float
    lanes: tuple[QuickProbeLane, ...]
    option_choices: dict[str, str]
    # The smoke's first streamed request: the first the run answered after it was ready.
    cold_first_request_ms: float | None = None

    def deadline(self) -> float:
        return self.started_at + PROBE_SECONDS


@dataclass(frozen=True)
class RunningProbe:
    """A submitted probe: its worker, its stop, and the lanes it has finished so far.

    The worker appends each finished lane to ``lanes`` as it goes, so a probe that
    is stopped (an owner load, the backstop) keeps what it already measured.
    """

    future: Future[Any]
    stop: threading.Event
    lanes: list[QuickProbeLaneResult] = field(default_factory=list)


def _probe_worker(
    plan: ProbePlan,
    base: str,
    http: HttpConfig,
    seconds: float,
    lanes: list[QuickProbeLaneResult],
) -> None:
    """On an executor thread: the probe on the wall clock, within ``seconds``."""
    client = HttpProbeClient(base, http, stop=http.cancelled)
    budget = Budget(time.monotonic, time.monotonic() + seconds, http.cancelled)
    run_probe(plan, client, budget, lanes)


class SweepProbe:
    def _probe_after_pass(
        self: Sweep,  # pyright: ignore[reportGeneralTypeIssues]
        key: str,
        slot: dict[str, Any],
        recipe: Recipe,
        smoke_perf: dict[str, Any] | None,
    ) -> SweepSlotPhase:
        """``PROBING`` when the launch gives the probe a lane, else ``FINISHED``.

        A probe that cannot be planned is not run: the lane finishes as any pass does.
        """
        if recipe.is_job or not recipe.is_openai:
            return SweepSlotPhase.FINISHED
        try:
            planned = self._probe_plan(slot, recipe)
        except Exception as error:  # noqa: BLE001 - a probe never costs the pass
            self.state.event(
                f"quick probe of {key} not planned: {type(error).__name__}: {str(error)[:150]}"
            )
            return SweepSlotPhase.FINISHED
        if planned is None:
            return SweepSlotPhase.FINISHED
        cold = (smoke_perf or {}).get("total_ms")
        hold = ProbeHold(
            started_at=self.clock.now(),
            lanes=tuple(lane for lane in QuickProbeLane if lane in planned[0].lanes),
            option_choices=dict(planned[0].option_choices),
            cold_first_request_ms=float(cold)
            if isinstance(cold, int | float)
            else None,
        )
        slot.update(
            quick_probe=hold.model_dump(mode="json"),
            hold_started_at=hold.started_at,
            hold_limit_s=PROBE_SECONDS + PROBE_GRACE_SECONDS,
        )
        self.state.event(
            f"quick probe of {key}: {', '.join(lane.value for lane in hold.lanes)}"
        )
        self._submit_probe(key, hold, planned)
        return SweepSlotPhase.PROBING

    def _probe_plan(
        self: Sweep,  # pyright: ignore[reportGeneralTypeIssues]
        slot: dict[str, Any],
        recipe: Recipe,
    ) -> tuple[ProbePlan, str] | None:
        """The probe of the launch that ran, and its endpoint; None when nothing applies."""
        api = self.defs.recipe_api(recipe.slug)
        definition = self._ran_recipe(recipe)
        if api is None or definition is None:
            return None
        alias = str(slot["alias"])
        self._read_launch_document(slot)
        choices = memory.intended_assignment(
            self.documents.get(str(slot.get("request_key", ""))), alias
        ).option_choices
        plan = plan_for(
            api.for_choices(definition, choices),
            definition.with_option_choices(choices),
            alias,
            nonce=secrets.token_hex(8),
            facts=chat_facts(definition, api, choices),
        )
        base = self._endpoint_base(alias) if plan is not None else None
        if plan is None or base is None:
            return None
        return replace(plan, option_choices=definition.resolve_options(choices)), base

    def _submit_probe(
        self: Sweep,  # pyright: ignore[reportGeneralTypeIssues]
        key: str,
        hold: ProbeHold,
        planned: tuple[ProbePlan, str],
    ) -> None:
        stop = threading.Event()
        lanes: list[QuickProbeLaneResult] = []
        future = self.executor.submit(
            _probe_worker,
            planned[0],
            planned[1],
            replace(self.cfg.http, cancelled=stop),
            max(0.0, hold.deadline() - self.clock.now()),
            lanes,
        )
        self.probes[key] = RunningProbe(future, stop, lanes)

    def _advance_probe(self: Sweep, key: str, slot: dict[str, Any], now: float) -> None:  # pyright: ignore[reportGeneralTypeIssues]
        try:
            hold = ProbeHold.model_validate(slot["quick_probe"])
        except (KeyError, TypeError, ValueError) as error:
            self._end_hold(key, slot, HoldEnd.UNREADABLE, type(error).__name__)
            return
        running = self.probes.get(key)
        if running is None:
            # A restarted sweep: the probe is requests only, so it runs again in its time.
            accepted = AcceptedRequest.read(slot)
            try:
                planned = (
                    self._probe_plan(slot, accepted.recipe)
                    if accepted is not None and now < hold.deadline()
                    else None
                )
            except Exception as error:  # noqa: BLE001 - a probe never costs the pass
                self._end_hold(key, slot, HoldEnd.UNREADABLE, type(error).__name__)
                return
            if planned is None:
                self._end_hold(key, slot, HoldEnd.DONE)
                return
            self._submit_probe(key, hold, planned)
            return
        if running.future.done():
            self._end_hold(key, slot, HoldEnd.DONE)
        elif now >= hold.deadline() + PROBE_GRACE_SECONDS:
            self._end_hold(key, slot, HoldEnd.MAXIMUM)

    def _probe_row(
        self: Sweep,  # pyright: ignore[reportGeneralTypeIssues]
        key: str,
        slot: dict[str, Any],
        end: HoldEnd,
        reason: str | None,
    ) -> None:
        """The probe's one results row: what finished, and ``ended`` for the rest."""
        # Stopped first: an unreadable hold below must not leave the worker running.
        running = self.probes.pop(key, None)
        if running is not None:
            running.stop.set()
        hold = ProbeHold.model_validate(slot["quick_probe"])
        lanes, crash = _finished(running)
        missing = frozenset(hold.lanes) - {item.lane for item in lanes}
        lanes += gaps(missing, QuickProbeGap.ENDED)
        accepted = AcceptedRequest.read(slot)
        if accepted is None:
            raise KeyError("request")
        probe = result(
            accepted.recipe.content_sha256,
            hold.option_choices,
            datetime.fromtimestamp(self.clock.now(), UTC),
            lanes,
            hold.cold_first_request_ms,
        )
        status = row_status(probe)
        self.record_result(
            key,
            QualificationEvidenceStep.QUICK_PROBE.value,
            status.value,
            end=end,
            reason=reason or crash,
            probe_seconds=round(self.clock.now() - hold.started_at, 1),
            quick_probe=probe.model_dump(mode="json", exclude_none=True),
            slot=slot,
        )
        self.state.event(
            f"quick probe of {key} ended ({end}): {status}, "
            f"{probe.measured}/{len(probe.lanes)} lanes measured"
            + (f"; the probe crashed: {crash}" if crash else "")
        )


def _finished(
    running: RunningProbe | None,
) -> tuple[list[QuickProbeLaneResult], str | None]:
    """The lanes the worker finished, stopped or not; a crash of the probe's own code
    is named, never raised (the lanes before it are kept)."""
    if running is None:
        return [], None
    lanes = list(running.lanes)  # a snapshot: a stopped worker may still append
    future = running.future
    if not future.done() or future.cancelled():
        return lanes, None
    error = future.exception()
    return (
        lanes,
        None if error is None else f"{type(error).__name__}: {str(error)[:200]}",
    )

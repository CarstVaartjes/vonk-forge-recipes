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
from dataclasses import replace
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel

from recipe_tooling.qualification.status import QualificationEvidenceStep
from vonk_forge_contracts import QuickProbeGap, QuickProbeLane, QuickProbeLaneResult

from . import memory, window
from .catalog import Recipe
from .chat_probe import chat_facts
from .identity import AcceptedRequest
from .lifecycle import RecipeStatus
from .quick_probe.budget import PROBE_SECONDS, Budget
from .quick_probe.client import HttpProbeClient
from .quick_probe.plan import ProbePlan, plan_for
from .quick_probe.runner import gaps, result, row_status, run_probe
from .smoke import HttpConfig
from .sweep_contract import HoldEnd, SweepSlotPhase, move_slot

if TYPE_CHECKING:
    from .run import Sweep

# The sweep's own backstop past the probe's deadline: requests time out on that deadline,
# so this only ends a worker stuck outside a request.
PROBE_GRACE_SECONDS = 60.0


class ProbeHold(BaseModel):
    """A probing lane's durable state, kept in its slot (``slot["quick_probe"]``)."""

    started_at: float
    lanes: tuple[QuickProbeLane, ...]
    # The smoke's first streamed request: the first the run answered after it was ready.
    cold_first_request_ms: float | None = None

    def deadline(self) -> float:
        return self.started_at + PROBE_SECONDS


def _probe_worker(
    plan: ProbePlan, base: str, http: HttpConfig, seconds: float
) -> list[QuickProbeLaneResult]:
    """On an executor thread: the probe on the wall clock, within ``seconds``."""
    client = HttpProbeClient(base, http, stop=http.cancelled)
    budget = Budget(time.monotonic, time.monotonic() + seconds, http.cancelled)
    return run_probe(plan, client, budget)


class SweepProbe:
    def backfilling(self: Sweep, key: str) -> bool:  # pyright: ignore[reportGeneralTypeIssues]
        """This recipe's try is the quick probe backfill's: it writes no verdict at all."""
        chosen = self.cfg.window
        return (
            chosen is not None
            and chosen.kind is window.WindowKind.PROBE
            and key in chosen.recipes
        )

    def backfill_pass(
        self: Sweep,  # pyright: ignore[reportGeneralTypeIssues]
        key: str,
        slot: dict[str, Any],
        recipe: Recipe,
        smoke_perf: dict[str, Any] | None,
    ) -> None:
        """A backfill's smoke passed: the probe runs; the recipe keeps what it had."""
        self._restore_entry(key)
        phase = self._probe_after_pass(key, slot, recipe, smoke_perf)
        if phase is SweepSlotPhase.FINISHED:
            self.backfill_ended(key, "no quick probe lane applies to this launch")
            return
        move_slot(slot, phase)
        self.state.save()

    def backfill_ended(self: Sweep, key: str, why: str) -> None:  # pyright: ignore[reportGeneralTypeIssues]
        """A backfill try that ends before its probe (a failed load or smoke, a wait).

        Its row says why; nothing is recorded against the recipe and its entry is
        restored, so its status stays what the evidence says and the window moves on.
        """
        self.record_result(
            key, QualificationEvidenceStep.QUICK_PROBE.value, "unmeasured", reason=why
        )
        self._restore_entry(key)
        window.mark(self.window_progress, "held", key)
        slot = self.state.slots.get(key)
        if slot is not None:
            move_slot(slot, SweepSlotPhase.FINISHED)
        self.state.event(f"quick probe backfill of {key} ended before its probe: {why}")
        self.state.save()

    def _restore_entry(self: Sweep, key: str) -> None:  # pyright: ignore[reportGeneralTypeIssues]
        """The entry as it was before the window requeued the recipe for its try."""
        entry = self.state.entry(key)
        previous = entry.pop("previous", None)
        if isinstance(previous, dict) and entry.get("status") == RecipeStatus.PENDING:
            entry.update({k: v for k, v in previous.items() if v is not None})
            entry.pop("requeued_because", None)
            entry["revalidate"] = False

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
        return (plan, base) if plan is not None and base is not None else None

    def _submit_probe(
        self: Sweep,  # pyright: ignore[reportGeneralTypeIssues]
        key: str,
        hold: ProbeHold,
        planned: tuple[ProbePlan, str],
    ) -> None:
        stop = threading.Event()
        self.probe_stops[key] = stop
        self.probes[key] = self.executor.submit(
            _probe_worker,
            planned[0],
            planned[1],
            replace(self.cfg.http, cancelled=stop),
            max(0.0, hold.deadline() - self.clock.now()),
        )

    def _advance_probe(self: Sweep, key: str, slot: dict[str, Any], now: float) -> None:  # pyright: ignore[reportGeneralTypeIssues]
        try:
            hold = ProbeHold.model_validate(slot["quick_probe"])
        except (KeyError, TypeError, ValueError) as error:
            self._end_hold(key, slot, HoldEnd.UNREADABLE, type(error).__name__)
            return
        future = self.probes.get(key)
        if future is None:
            # A restarted sweep: the probe is requests only, so it runs again in its time.
            accepted = AcceptedRequest.read(slot)
            planned = (
                self._probe_plan(slot, accepted.recipe)
                if accepted is not None and now < hold.deadline()
                else None
            )
            if planned is None:
                self._end_hold(key, slot, HoldEnd.DONE)
                return
            self._submit_probe(key, hold, planned)
            return
        if future.done():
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
        hold = ProbeHold.model_validate(slot["quick_probe"])
        stop = self.probe_stops.pop(key, None)
        if stop is not None:
            stop.set()
        future = self.probes.pop(key, None)
        lanes, crash = _finished(future)
        missing = frozenset(hold.lanes) - {item.lane for item in lanes}
        lanes += gaps(missing, QuickProbeGap.ENDED)
        accepted = AcceptedRequest.read(slot)
        if accepted is None:
            raise KeyError("request")
        probe = result(
            accepted.recipe.content_sha256,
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
    future: Future[list[QuickProbeLaneResult]] | None,
) -> tuple[list[QuickProbeLaneResult], str | None]:
    """A finished worker's lanes; a crash of the probe's own code is named, never raised."""
    if future is None or not future.done() or future.cancelled():
        return [], None
    try:
        return list(future.result()), None
    except Exception as error:  # noqa: BLE001 - the probe's fault is never the recipe's
        return [], f"{type(error).__name__}: {str(error)[:200]}"

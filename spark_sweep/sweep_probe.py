"""The quick probe after a pass and low-priority backfill (methods of ``Sweep``).

A serving recipe whose smoke passed, outside an owner window, moves to ``PROBING``
instead of ``FINISHED`` when its published facts give the probe any lane
(``quick_probe.plan``). The pass is already recorded. The probe runs on an executor
thread within ``PROBE_SECONDS`` and ends with one ``quick-probe`` results row carrying
the public ``QuickProbeResult``; the evidence keeps it beside the records, keyed
(content, suite), and the catalog publishes it. Nothing here records, fails or requeues
the recipe: whatever would (an owner load, a stop, the run gone) ends the probe with
its row through the hold path (``_end_hold``), and a lane that ended before it finished
reads ``ended``. A restarted sweep runs the probe again while its time lasts.

A Working serving recipe whose evidence lacks a ``quick_probe`` for its current
``(content_sha256, CURRENT_QUICK_PROBE_SUITE)`` gets one low-priority probe-only visit
when it is already loaded or when the fleet is idle. A durable per-entry marker
(``entry["quick_probe_backfill"]``) is saved before the visit begins so a crash never
repeats it.
"""

from __future__ import annotations

import secrets
import threading
import time
from collections.abc import Mapping
from concurrent.futures import Future
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from enum import StrEnum
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, ValidationError

from recipe_tooling.qualification.status import QualificationEvidenceStep
from vonk_forge_contracts import (
    CURRENT_QUICK_PROBE_SUITE,
    QualificationStatus,
    QuickProbeGap,
    QuickProbeLane,
    QuickProbeLaneResult,
    QuickProbeSuite,
    RecipeQualificationEvidence,
)

from . import memory, policy
from .catalog import Recipe
from .chat_probe import chat_facts
from .identity import AcceptedRequest
from .lifecycle import RecipeStatus
from .quick_probe.budget import PROBE_SECONDS, Budget
from .quick_probe.client import HttpProbeClient
from .quick_probe.plan import ProbePlan, plan_for
from .quick_probe.runner import gaps, result, row_status, run_probe
from .smoke import HttpConfig
from .stop import StopMode
from .sweep_contract import HoldEnd, SweepSlotPhase, move_slot
from .sweep_support import alias_for

if TYPE_CHECKING:
    from .run import Sweep

# The sweep's own backstop past the probe's deadline: requests time out on that deadline,
# so this only ends a worker stuck outside a request.
PROBE_GRACE_SECONDS = 60.0
PROBE_BACKFILL_KEY = "quick_probe_backfill"


class ProbeBackfillState(StrEnum):
    STARTED = "started"
    DONE = "done"


class ProbeBackfillMode(StrEnum):
    ALREADY_LOADED = "already-loaded"
    IDLE = "idle"


class ProbeBackfillMarker(BaseModel):
    """Durable per-entry record of a probe-only backfill visit."""

    content_sha256: str
    suite: QuickProbeSuite
    at: float
    mode: ProbeBackfillMode
    state: ProbeBackfillState = ProbeBackfillState.STARTED


def has_quick_probe(
    evidence: RecipeQualificationEvidence | None,
    content_sha256: str,
) -> bool:
    """Whether ``evidence`` already carries a quick probe for this content and suite."""
    return evidence is not None and any(
        probe.content_sha256 == content_sha256
        and probe.suite == CURRENT_QUICK_PROBE_SUITE
        for probe in evidence.quick_probe
    )


def probe_backfill_marked(entry: Mapping[str, Any], content_sha256: str) -> bool:
    """Whether ``entry`` already attempted a backfill probe for this content and suite.

    A malformed marker fails closed so a corrupted entry cannot loop forever.
    """
    raw = entry.get(PROBE_BACKFILL_KEY)
    if raw is None:
        return False
    try:
        marker = ProbeBackfillMarker.model_validate(raw)
    except (ValidationError, TypeError, ValueError):
        return True
    return (
        marker.content_sha256 == content_sha256
        and marker.suite == CURRENT_QUICK_PROBE_SUITE
    )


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
        if slot.get("probe_reused"):
            choices = {
                str(k): str(v) for k, v in (slot.get("option_choices") or {}).items()
            }
        else:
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
        if slot.get("probe_only"):
            self._set_probe_backfill_done(key)

    def _mark_probe_backfill(
        self: Sweep,  # pyright: ignore[reportGeneralTypeIssues]
        key: str,
        content_sha256: str,
        mode: ProbeBackfillMode,
        state: ProbeBackfillState = ProbeBackfillState.STARTED,
    ) -> None:
        marker = ProbeBackfillMarker(
            content_sha256=content_sha256,
            suite=CURRENT_QUICK_PROBE_SUITE,
            at=self.clock.now(),
            mode=mode,
            state=state,
        )
        self.state.entry(key)[PROBE_BACKFILL_KEY] = marker.model_dump(mode="json")

    def _set_probe_backfill_done(self: Sweep, key: str) -> None:  # pyright: ignore[reportGeneralTypeIssues]
        entry = self.state.recipes.get(key)
        if entry is None:
            return
        raw = entry.get(PROBE_BACKFILL_KEY)
        if raw is None:
            return
        try:
            marker = ProbeBackfillMarker.model_validate(raw)
        except (ValidationError, TypeError, ValueError):
            return
        if marker.state is not ProbeBackfillState.DONE:
            entry[PROBE_BACKFILL_KEY] = marker.model_copy(
                update={"state": ProbeBackfillState.DONE}
            ).model_dump(mode="json")

    def _finish_probe_only(
        self: Sweep,  # pyright: ignore[reportGeneralTypeIssues]
        key: str,
        slot: dict[str, Any],
        end: HoldEnd,
        reason: str | None = None,
    ) -> None:
        """End a probe-only slot before ``PROBING`` without changing its recipe status."""
        self._set_probe_backfill_done(key)
        self.state.event(
            f"probe-only backfill of {key} ended ({end})"
            + (f": {reason}" if reason else "")
        )
        move_slot(slot, SweepSlotPhase.FINISHED)
        self.state.save()

    def _probe_backfill_candidates(self: Sweep) -> list[Recipe]:  # pyright: ignore[reportGeneralTypeIssues]
        """Working serving recipes lacking a current-suite probe and backfill marker."""
        if (
            not self.catalog_loaded
            or self.cfg.window is not None
            or self.stop_mode is StopMode.DRAIN
            or self.paused
            or self.blind
        ):
            return []
        enrolled = self.fleet_capacity()
        if not enrolled:
            return []
        out: list[Recipe] = []
        for recipe in self.recipes.values():
            if recipe.is_job or not recipe.is_openai:
                continue
            if not self._selected(recipe):
                continue
            if recipe.key not in self.authored or recipe.key in self.unserved_keys:
                continue
            if recipe.key in self.state.slots:
                continue
            if recipe.node_count > enrolled or self.lanes_short(recipe):
                continue
            if self.defs.recipe_api(recipe.slug) is None:
                continue
            entry = self.state.recipes.get(recipe.key)
            if entry is None or entry.get("status") != RecipeStatus.PASSED:
                continue
            if probe_backfill_marked(entry, recipe.content_sha256):
                continue
            evidence = self._recipe_evidence(recipe)
            if has_quick_probe(evidence, recipe.content_sha256):
                continue
            view = self.qualification_view(recipe, evidence)
            if (
                view is None
                or view.status != QualificationStatus.WORKING
                or view.last_pass is None
            ):
                continue
            out.append(recipe)
        out.sort(key=lambda r: (r.updated_at, r.key), reverse=True)
        return out

    def _loaded_run_for_probe(
        self: Sweep,  # pyright: ignore[reportGeneralTypeIssues]
        recipe: Recipe,
    ) -> tuple[str, list[str], str] | None:
        """An already-serving healthy run for ``recipe`` on unheld online Sparks."""
        if not self.fleet.sparks:
            return None
        online = {s.id for s in self.sparks()}
        held = self._lane_holds()
        aliases = dict.fromkeys((alias_for(recipe, self.defs), *recipe.aliases))
        for alias in aliases:
            if not alias:
                continue
            found = [
                p
                for p in self.fleet.presences
                if p.alias == alias
                and p.node_id in online
                and p.node_id not in held
                and p.healthy
                and p.route_state == "published"
                and p.run_state == "running"
            ]
            run_ids = {p.run_id for p in found}
            if len(found) == recipe.node_count and len(run_ids) == 1:
                return alias, sorted(p.node_id for p in found), run_ids.pop()
        return None

    def _export_sweep_assignments(self: Sweep) -> dict[str, dict[str, Any]] | None:  # pyright: ignore[reportGeneralTypeIssues]
        """Assignments in the sweep profile by alias; None when unreadable."""
        # sequential: one read per pass, only when an unprobed recipe is already loaded
        reply = self.vk.run("profile", "export", profile=self.cfg.sweep_profile)
        document = reply.document if reply.ok else None
        items = document.get("assignments") if isinstance(document, dict) else None
        if not isinstance(items, list):
            return None
        return {
            str(item["assignment_name"]): item
            for item in items
            if isinstance(item, dict) and isinstance(item.get("assignment_name"), str)
        }

    def _start_loaded_probe(
        self: Sweep,  # pyright: ignore[reportGeneralTypeIssues]
        recipe: Recipe,
        alias: str,
        node_ids: list[str],
        run_id: str,
        assignment: Mapping[str, Any],
        now: float,
    ) -> bool:
        """Mark durably, open a probe-only slot on an already-loaded run, and start probing."""
        raw_choices = assignment.get("option_choices")
        choices = (
            {str(k): str(v) for k, v in raw_choices.items()}
            if isinstance(raw_choices, Mapping)
            else {}
        )
        names = {s.id: s.name for s in self.sparks()}
        # Persist the marker before starting the probe so a crash never repeats it.
        self._mark_probe_backfill(
            recipe.key, recipe.content_sha256, ProbeBackfillMode.ALREADY_LOADED
        )
        slot: dict[str, Any] = {
            "accepted_content": AcceptedRequest(
                request_key=f"probe-backfill:{recipe.content_sha256}",
                recipe=recipe,
                library_commit=self.library_commit or None,
            ).model_dump(mode="json"),
            "alias": alias,
            "node_ids": node_ids,
            "spark_names": [names.get(i, i) for i in node_ids],
            "phase": SweepSlotPhase.PROBING,
            "request_key": "",
            "started_at": now,
            "ready_at": now,
            "run_id": run_id,
            "ran_revision": recipe.revision_id,
            "release": self.release_sha,
            "deadline": now + PROBE_SECONDS + PROBE_GRACE_SECONDS,
            "model_bytes": 0,
            "digests": list(recipe.model_digests),
            "option_choices": choices,
            "probe_only": True,
            "probe_reused": True,
        }
        self.state.slots[recipe.key] = slot
        self.state.save()
        phase = self._probe_after_pass(recipe.key, slot, recipe, None)
        if phase is not SweepSlotPhase.PROBING:
            self._set_probe_backfill_done(recipe.key)
            del self.state.slots[recipe.key]
            self.state.save()
            return False
        self.state.save()
        return True

    def _schedule_probe_backfill(
        self: Sweep,  # pyright: ignore[reportGeneralTypeIssues]
        now: float,
        *,
        allow_load: bool,
    ) -> bool:
        """Schedule at most one low-priority probe-only visit (already loaded, or idle fleet)."""
        candidates = self._probe_backfill_candidates()
        if not candidates:
            return False
        # 1. Prefer a Working recipe that is already loaded in the sweep profile.
        loaded: list[tuple[Recipe, tuple[str, list[str], str]]] = []
        for recipe in candidates:
            found = self._loaded_run_for_probe(recipe)
            if found is not None:
                loaded.append((recipe, found))
        if loaded:
            assignments = self._export_sweep_assignments()
            if assignments is not None:
                for recipe, (alias, node_ids, run_id) in loaded:
                    assignment = assignments.get(alias)
                    if (
                        assignment is None
                        or assignment.get("recipe_selector") != recipe.key
                    ):
                        continue
                    rev = assignment.get("recipe_revision_id")
                    if isinstance(rev, str) and rev and rev != recipe.revision_id:
                        continue
                    if self._start_loaded_probe(
                        recipe, alias, node_ids, run_id, assignment, now
                    ):
                        return True
        if not allow_load:
            return False
        # 2. Otherwise load one cached Working recipe only when the fleet is idle.
        if (
            self.state.slots
            or self._cleanup_nodes()
            or self.state.data.get("released")
            or self.unobserved_loads
        ):
            return False
        own_aliases = set(self.state.data.get("own_aliases", ()))
        if any(p.alias not in own_aliases for p in self.fleet.presences):
            return False
        cached = [r for r in candidates if self.ready(r)]
        if not cached:
            return False
        bins = self._bins()
        if not bins:
            return False
        placement: policy.Placement | None = None
        for recipe in cached:
            if recipe.node_count == 2:
                placement = policy.place_dual([recipe], bins)
            else:
                placed = policy.place_singles(
                    [recipe], bins, lambda r: alias_for(r, self.defs)
                )
                placement = placed[0] if placed else None
            if placement is None and len(bins) >= recipe.node_count:
                open_bins = [
                    b for b in bins if recipe.key not in b.disk_blocked_recipes
                ]
                if len(open_bins) >= recipe.node_count:
                    placement = policy.Placement(
                        recipe, tuple(b.id for b in open_bins[: recipe.node_count])
                    )
            if placement is not None:
                break
        if placement is None:
            return False
        if not self._take_over(now, place_ready=True):
            return False
        if self._prune_profile().waiting_on is not None:
            return False
        # Persist the marker before submitting the load so a crash never repeats it.
        self._mark_probe_backfill(
            placement.recipe.key,
            placement.recipe.content_sha256,
            ProbeBackfillMode.IDLE,
        )
        self.state.save()
        self._apply([placement], self.clock.now(), probe_only=True)
        return True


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

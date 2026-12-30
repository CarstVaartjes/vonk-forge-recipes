"""Holding a passed lane for an owner-started window: a soak or fault trials (methods of ``Sweep``).

Outside a window the same hold path carries the quick probe (``sweep_probe``).

A lane whose smoke passed moves to ``SOAKING`` or ``FAULTING`` instead of ``FINISHED`` when
the owner's window names its recipe (``window.holds``). Each pass then advances the hold
from the pass's own observations; the hold ends on its own (settled, its maximum, its last
trial) or when the lane ends (an owner load, an interrupt, the run gone). Every end writes
its rows and moves the lane to ``FINISHED`` through ``move_slot``; none writes a verdict
or changes the recipe's status. Everything a hold needs lives in its slot, so a
restarted window carries on with it.
"""

from __future__ import annotations

from concurrent.futures import Future
from pathlib import Path
from typing import TYPE_CHECKING, Any

from vonk_forge_contracts import RecipeDefinition
from vonk_forge_contracts.recipe import RecipeOpenAIInterface

from . import fault, memory, soak, soak_load, window
from .catalog import Recipe, dig, serving_run
from .chat_probe import bounded_chat_body
from .fault import (
    FaultHold,
    FaultKind,
    FaultVerdict,
    Observation,
    Trial,
    TrialPhase,
)
from .identity import AcceptedRequest
from .soak import SoakHold, SoakOutcome, SoakSamples
from .sweep_contract import HoldEnd, SweepSlotPhase, move_slot
from .vonkctl import VonkctlError

if TYPE_CHECKING:
    from .run import Sweep

ROOT = Path(__file__).resolve().parents[1]
# A fault trial's request: a few words, answered at once by a healthy run.
FAULT_REQUEST_SECONDS = 20.0


class SweepHold:
    def _hold_after_pass(
        self: Sweep,  # pyright: ignore[reportGeneralTypeIssues]
        key: str,
        slot: dict[str, Any],
        recipe: Recipe,
        smoke_perf: dict[str, Any] | None = None,
    ) -> SweepSlotPhase:
        """Where a passed lane goes: held for the owner's window (its hold stored), the
        quick probe outside one (``sweep_probe``), or finished.

        A hold that cannot be begun is not held: the lane finishes as any pass does.
        """
        if self.cfg.window is None or not window.holds(self.window_progress, key):
            return self._probe_after_pass(key, slot, recipe, smoke_perf)
        try:
            held = self._begin_hold(key, slot, recipe)
        except Exception as error:  # noqa: BLE001 - a hold never costs the pass
            self.state.event(
                f"hold of {key} not begun: {type(error).__name__}: {str(error)[:150]}"
            )
            return SweepSlotPhase.FINISHED
        slot.update(held)
        return (
            SweepSlotPhase.SOAKING
            if self.cfg.window.kind is window.WindowKind.SOAK
            else SweepSlotPhase.FAULTING
        )

    def _begin_hold(
        self: Sweep,  # pyright: ignore[reportGeneralTypeIssues]
        key: str,
        slot: dict[str, Any],
        recipe: Recipe,
    ) -> dict[str, Any]:
        """The hold's durable fields for the lane's slot."""
        assert self.cfg.window is not None
        now = self.clock.now()
        alias = str(slot["alias"])
        application = self._placed(slot, alias)
        definition = self._ran_recipe(recipe)
        if self.cfg.window.kind is window.WindowKind.SOAK:
            launch = _launch(definition, application, alias)
            hold = SoakHold(
                samples=SoakSamples(
                    started_at=now,
                    alias=alias,
                    node_ids=tuple(slot["node_ids"]),
                    declared_bytes=recipe.memory_bytes,
                    load_peak_bytes=recipe.load_peak_bytes,
                    minimum_swap_bytes=recipe.minimum_swap_bytes,
                ),
                minimum_seconds=self.cfg.window.soak_minimum_seconds,
                maximum_seconds=self.cfg.window.soak_maximum_seconds,
                application=application,
                concurrency=soak_load.concurrency(launch) if launch else 1,
            )
            self.state.event(f"soaking {key} (up to {hold.maximum_seconds / 3600:g} h)")
            return {
                "soak": hold.model_dump(mode="json"),
                "hold_started_at": now,
                "hold_limit_s": hold.maximum_seconds,
            }
        interface = next(
            (
                item
                for item in (definition.interfaces if definition else [])
                if isinstance(item, RecipeOpenAIInterface)
            ),
            None,
        )
        health_node, inject_on, target = self._fault_nodes(slot, alias)
        trials = fault.plan(
            self.cfg.window.faults,
            self.cfg.window.fault_seconds,
            node_count=recipe.node_count,
            inject_on=inject_on,
            health_node=health_node,
            target=target,
            load_seconds=float(slot["deadline"]) - float(slot["started_at"]),
        )
        self.state.event(
            f"fault trials on {key}: {', '.join(t.kind for t in trials) or 'none apply'}"
        )
        return {
            "fault": FaultHold(
                trials=trials,
                port=interface.port if interface else None,
                health_path=interface.health_path if interface else None,
                backend=_backend(definition),
            ).model_dump(mode="json"),
            "hold_started_at": now,
            "hold_limit_s": sum(
                trial.seconds + 2 * trial.load_seconds for trial in trials
            ),
        }

    def _placed(self: Sweep, slot: dict[str, Any], alias: str) -> dict[str, Any] | None:  # pyright: ignore[reportGeneralTypeIssues]
        """The Controller's assignment of the run, kept as a minimal application document."""
        try:
            assignment = memory.intended_assignment(
                self.documents.get(str(slot.get("request_key", ""))), alias
            )
        except (StopIteration, ValueError, TypeError):
            return None
        return {
            "progress": {
                "intended_profile": {
                    "assignments": [assignment.model_dump(mode="json")]
                }
            }
        }

    def _fault_nodes(
        self: Sweep,  # pyright: ignore[reportGeneralTypeIssues]
        slot: dict[str, Any],
        alias: str,
    ) -> tuple[str, str, str | None]:
        """Rank 0's Spark (its health), the Spark to fault (the last rank) and its run id.

        The run id is the one serving now: a restart after an earlier trial runs anew.
        """
        ranks = sorted(
            (
                (p.rank if p.rank is not None else slot["node_ids"].index(p.node_id), p)
                for p in self.fleet.presences
                if p.alias == alias and p.node_id in slot["node_ids"]
            ),
            key=lambda item: item[0],
        )
        names = {s.id: s.name for s in self.fleet.sparks}
        first = ranks[0][1].node_id if ranks else slot["node_ids"][0]
        last = ranks[-1][1] if ranks else None
        node = last.node_id if last else slot["node_ids"][-1]
        return (
            names.get(first, first),
            names.get(node, node),
            last.run_id if last else slot.get("run_id"),
        )

    def _advance_hold(self: Sweep, key: str, slot: dict[str, Any], now: float) -> None:  # pyright: ignore[reportGeneralTypeIssues]
        if slot["phase"] == SweepSlotPhase.PROBING:
            # The sweep's own hold after a pass: no window owns it.
            self._advance_probe(key, slot, now)
            return
        if self.cfg.window is None or key not in self.cfg.window.recipes:
            # Only the owner starts a window: a sweep without it never continues a hold.
            self._end_hold(key, slot, HoldEnd.WINDOW_CLOSED)
            return
        try:
            if slot["phase"] == SweepSlotPhase.SOAKING:
                self._advance_soak(key, slot, now)
            else:
                self._advance_fault(key, slot, now)
        except (KeyError, TypeError, ValueError) as error:
            # A hold whose saved state cannot be read heals by ending.
            self._end_hold(
                key, slot, HoldEnd.UNREADABLE, f"{type(error).__name__}: {error}"
            )

    # ---------------------------------------------------------------- the soak

    def _advance_soak(self: Sweep, key: str, slot: dict[str, Any], now: float) -> None:  # pyright: ignore[reportGeneralTypeIssues]
        hold = SoakHold.model_validate(slot["soak"])
        if self.blind or self.fleet.document is None:
            # An unread fleet is unknown: nothing is sampled on it, but the soak's own
            # bounds still end it, so the wait is bounded by --max-hours.
            end = hold.end(now)
            if end is not None:
                self._end_hold(key, slot, end)
            return
        alias = str(slot["alias"])
        listed = any(
            p.alias == alias and p.node_id in slot["node_ids"]
            for p in self.fleet.presences
        )
        hold.absent_since = None if listed else (hold.absent_since or now)
        samples = hold.samples
        observed = memory.observe(
            self.fleet.document,
            samples.node_ids,
            alias,
            samples.declared_bytes,
            samples.load_peak_bytes,
            samples.minimum_swap_bytes,
        )
        hold = self._feed_soak(
            key, slot, hold.model_copy(update={"samples": samples.add(now, observed)})
        )
        slot["soak"] = hold.model_dump(mode="json")
        end = hold.end(now)
        if end is not None:
            self._end_hold(key, slot, end)

    def _feed_soak(
        self: Sweep,  # pyright: ignore[reportGeneralTypeIssues]
        key: str,
        slot: dict[str, Any],
        hold: SoakHold,
    ) -> SoakHold:
        """Count the finished requests and keep the plan's next ones in flight."""
        futures = self.hold_requests.setdefault(key, [])
        finished = [future for future in futures if future.done()]
        futures[:] = [future for future in futures if not future.done()]
        answered = [_answered(future) for future in finished]
        hold = hold.model_copy(
            update={
                "requests_ok": hold.requests_ok + answered.count(True),
                "requests_failed": hold.requests_failed + answered.count(False),
            }
        )
        base = hold.api_base or self._endpoint_base(str(slot["alias"]))
        facts = self._hold_facts(key, slot, hold.application)
        if base is None or facts is None:
            return hold
        hold = hold.model_copy(update={"api_base": base})
        while len(futures) < hold.concurrency:
            body = soak_load.request(hold.next_request, str(slot["alias"]), facts)
            if body is None:
                break
            futures.append(
                self.executor.submit(soak_load.send, base, body, self.cfg.http)
            )
            hold = hold.model_copy(update={"next_request": hold.next_request + 1})
        return hold

    def _soak_row(
        self: Sweep,  # pyright: ignore[reportGeneralTypeIssues]
        key: str,
        slot: dict[str, Any],
        end: HoldEnd,
        reason: str | None,
    ) -> None:
        hold = SoakHold.model_validate(slot["soak"])
        accepted = AcceptedRequest.read(slot)
        observed = hold.samples.observed()
        definition = (
            self._ran_recipe(accepted.recipe)
            if accepted is not None and observed is not None
            else None
        )
        # Unknown counts as a cache the engine gives back: nothing unknown is published.
        reclaimable = definition is None or soak.reclaimable_cache(definition, ROOT)
        measured: tuple[Any, ...] = ()
        if accepted is not None and not reclaimable:
            measured = memory.measurement(
                observed,
                hold.application,
                str(slot["alias"]),
                definition,
                accepted.recipe.content_sha256,
            )
        quality = soak.notes(hold.samples)
        if definition is not None and reclaimable:
            quality.append(
                {
                    "case": "memory-reclaimable-cache",
                    "expected": "a steady peak without memory the engine gives back",
                    "got": "its spare-RAM cache counts as used in the host reading: "
                    "the soak publishes no measured peak",
                    "ok": False,
                }
            )
        outcome = hold.samples.outcome()
        self.record_result(
            key,
            "soak",
            outcome,
            end=end,
            reason=reason,
            soak_seconds=round(self.clock.now() - hold.samples.started_at),
            windows={node: len(per) for node, per in hold.samples.windows.items()},
            memory=observed,
            measured_memory=[row.model_dump(mode="json") for row in measured] or None,
            quality=quality or None,
            requests={"ok": hold.requests_ok, "failed": hold.requests_failed},
            slot=slot,
        )
        self.state.event(f"soak of {key} ended ({end}): {outcome}")

    # ---------------------------------------------------------------- fault trials

    def _advance_fault(self: Sweep, key: str, slot: dict[str, Any], now: float) -> None:  # pyright: ignore[reportGeneralTypeIssues]
        hold = FaultHold.model_validate(slot["fault"])
        if hold.current >= len(hold.trials):
            self._end_hold(key, slot, HoldEnd.DONE)
            return
        alias = str(slot["alias"])
        trial = fault.start(hold.trials[hold.current], now)
        # An unread fleet or Spark is unknown: nothing is observed or injected on it,
        # but the trial's deadline still ends it, so the wait is bounded.
        request_ok = None if self.blind else self._fault_request(key, slot, hold)
        health: int | None = None
        if not self.blind:
            health = (
                self.read_health(
                    trial.health_node, hold.port, hold.health_path or "/health"
                )
                if hold.port
                else 0
            )
        if health is None:
            trial = fault.overdue(trial, now)
        else:
            accepted = AcceptedRequest.read(slot)
            serving = accepted is not None and (
                serving_run(
                    self.fleet, alias, slot["node_ids"], accepted.recipe.node_count
                )
                is not None
            )
            trial = fault.advance(
                trial,
                Observation(
                    at=now, health=health, serving=serving, request_ok=request_ok
                ),
            )
            if fault.ready(trial):
                trial = self._inject(trial, slot)
        hold.trials[hold.current] = trial
        if trial.phase in fault.TERMINAL:
            self._fault_row(key, slot, hold, trial, None)
            hold.current += 1
        slot["fault"] = hold.model_dump(mode="json")
        if hold.current >= len(hold.trials):
            self._end_hold(key, slot, HoldEnd.DONE)

    def _inject(self: Sweep, trial: Trial, slot: dict[str, Any]) -> Trial:  # pyright: ignore[reportGeneralTypeIssues]
        if trial.kind is FaultKind.PAUSE:
            # The run that serves now: a partition before it may have restarted it.
            _, _, target = self._fault_nodes(slot, str(slot["alias"]))
            trial = trial.model_copy(update={"target": target})
        injector = self.injectors.get(trial.node) or self.choose_injector(trial.node)
        self.injectors[trial.node] = injector
        self.state.save()  # a restart mid-injection re-observes from the baseline
        why = injector.inject(trial.kind, trial.node, trial.seconds, trial.target)
        if why is not None:
            self.state.event(f"fault {trial.kind} on {trial.node} not injected: {why}")
            return trial.model_copy(update={"detail": why})
        self.state.event(
            f"fault {trial.kind} injected on {trial.node} for {trial.seconds}s"
        )
        # t0 is the sweep's clock when the injector returned: one time base throughout.
        return fault.injected(trial.model_copy(update={"detail": ""}), self.clock.now())

    def _fault_request(
        self: Sweep,  # pyright: ignore[reportGeneralTypeIssues]
        key: str,
        slot: dict[str, Any],
        hold: FaultHold,
    ) -> bool | None:
        """The outcome of the trial's last chat, if one finished; keeps one in flight."""
        futures = self.hold_requests.setdefault(key, [])
        outcome = None
        if futures and futures[0].done():
            outcome = _answered(futures.pop(0))
        if futures:
            return outcome
        alias = str(slot["alias"])
        hold.api_base = hold.api_base or self._endpoint_base(alias)
        facts = self._hold_facts(key, slot, None)
        if hold.api_base is not None:
            body = bounded_chat_body(
                {
                    "model": alias,
                    "messages": [
                        {"role": "user", "content": "Reply with the word OK."}
                    ],
                    "max_tokens": 16,
                },
                facts,
            )
            futures.append(
                self.executor.submit(
                    soak_load.send,
                    hold.api_base,
                    body,
                    self.cfg.http,
                    FAULT_REQUEST_SECONDS,
                )
            )
        return outcome

    def _fault_row(
        self: Sweep,  # pyright: ignore[reportGeneralTypeIssues]
        key: str,
        slot: dict[str, Any],
        hold: FaultHold,
        trial: Trial,
        reason: str | None,
    ) -> None:
        verdict = fault.verdict(trial)
        self.record_result(
            key,
            "fault",
            verdict,
            backend=hold.backend,
            fault=fault.summary(trial),
            reason=reason,
            slot=slot,
        )
        self.state.event(f"fault {trial.kind} on {key}: {verdict}")

    # ---------------------------------------------------------------- shared

    def _end_hold(
        self: Sweep,  # pyright: ignore[reportGeneralTypeIssues]
        key: str,
        slot: dict[str, Any],
        end: HoldEnd,
        reason: str | None = None,
    ) -> None:
        """End the hold with its rows; the recipe keeps its verdict and its status."""
        if slot.get("probe_only") and slot["phase"] != SweepSlotPhase.PROBING:
            self._finish_probe_only(key, slot, end, reason)
            return
        for future in self.hold_requests.pop(key, []):
            future.cancel()
        self.hold_facts.pop(key, None)
        try:
            if slot["phase"] == SweepSlotPhase.PROBING:
                self._probe_row(key, slot, end, reason)
            elif slot["phase"] == SweepSlotPhase.SOAKING:
                self._soak_row(key, slot, end, reason)
            elif slot["phase"] == SweepSlotPhase.FAULTING:
                hold = FaultHold.model_validate(slot["fault"])
                if hold.current < len(hold.trials):
                    current = hold.trials[hold.current]
                    if current.phase is not TrialPhase.BASELINE or current.observations:
                        self._fault_row(key, slot, hold, current, reason or end)
        except (KeyError, TypeError, ValueError) as error:
            # Its saved state is unreadable: the lane still ends, with nothing measured.
            if slot["phase"] == SweepSlotPhase.PROBING:
                self.state.event(
                    f"quick probe of {key} ended ({end}) unreadable: {type(error).__name__}"
                )
                if slot.get("probe_only"):
                    self._set_probe_backfill_done(key)
                move_slot(slot, SweepSlotPhase.FINISHED)
                self.state.save()
                return
            soaking = slot["phase"] == SweepSlotPhase.SOAKING
            self.record_result(
                key,
                "soak" if soaking else "fault",
                SoakOutcome.UNMEASURED if soaking else FaultVerdict.UNOBSERVED,
                end=end,
                reason=f"{reason or end}; hold state unreadable: {type(error).__name__}",
                slot=slot,
            )
        if slot["phase"] != SweepSlotPhase.PROBING:
            # Only a window's own hold (soak, fault) completes its try; a probe that ran
            # inside a window that did not hold leaves the window's request as it was.
            window.mark(self.window_progress, "held", key)
        move_slot(slot, SweepSlotPhase.FINISHED)
        self.state.save()

    def _endpoint_base(self: Sweep, alias: str) -> str | None:  # pyright: ignore[reportGeneralTypeIssues]
        try:
            endpoints = self.vk.call(
                "profile", "endpoint", alias, profile=self.cfg.sweep_profile
            )
        except VonkctlError:
            return None
        item = next(
            (
                item
                for item in dig(endpoints, "assignments", default=[])
                if isinstance(item, dict) and item.get("alias") == alias
            ),
            {},
        )
        base = dig(item, "endpoint", "api_base")
        return base if isinstance(base, str) else None

    def _hold_facts(
        self: Sweep,  # pyright: ignore[reportGeneralTypeIssues]
        key: str,
        slot: dict[str, Any],
        application: Any,
    ) -> Any:
        """The launch's chat facts, read once per hold (a restart reads them again)."""
        if key not in self.hold_facts:
            accepted = AcceptedRequest.read(slot)
            alias = str(slot["alias"])
            placed = application or self._placed(slot, alias)
            self.hold_facts[key] = (
                self._chat_facts(accepted.recipe, alias, placed)
                if accepted is not None
                else None
            )
        return self.hold_facts[key]


def _answered(future: Future[bool]) -> bool:
    try:
        return bool(future.result())
    except Exception:  # noqa: BLE001 - a request that raised did not answer
        return False


def _launch(
    definition: RecipeDefinition | None, application: Any, alias: str
) -> RecipeDefinition | None:
    if definition is None or application is None:
        return None
    try:
        choices = memory.intended_assignment(application, alias).option_choices
        return definition.with_option_choices(choices)
    except (StopIteration, ValueError, TypeError):
        return None


def _backend(definition: RecipeDefinition | None) -> str | None:
    parallelism = dig(
        definition.model_dump(mode="json") if definition else {},
        "topology",
        "parallelism",
        default={},
    )
    backend = parallelism.get("backend") if isinstance(parallelism, dict) else None
    return backend if isinstance(backend, str) else None

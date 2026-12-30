"""Controller receipts: held, ended and fresh request identities; one reader of a receipt."""

from __future__ import annotations

import ast
import copy
import json
from copy import deepcopy
from dataclasses import replace
from datetime import UTC, datetime
from itertools import pairwise
from pathlib import Path
from typing import Any

import pytest
from repo_root import FIXTURES, ROOT
from sweep_fakes import (
    GB,
    PROGRESS_STALL_WINDOW,
    STALLED,
    FakeModel,
    FakeRecipe,
    Gateway,
    StallAlarm,
    make_sweep,
)
from test_sweep_waits import RECEIPT, controller_document

from spark_sweep import verdict
from spark_sweep.lifecycle import LifecycleState, RecipeStatus
from spark_sweep.policy import TimeoutPolicy
from spark_sweep.prefetch import PIN_RETRY_MAX_SECONDS, PrefetchConfig, pin_alias
from spark_sweep.report import write_status
from spark_sweep.state import State
from spark_sweep.sweep_contract import SweepWait, SweepWaitCode, SweepWaitReason

# ----------------------------------------------------------------------------
# A bound receipt the Controller still works on keeps its lane (2026-10-25).
#
# Production 2026-10-24T20:13Z on: Controller waits carry no forward marks, so a
# lane's local wait window expired while its bound application still waited
# (``receipt-missing``, ``run-switch.phase-retry``). The lane was requeued, pruned
# from the sweep profile, and the next placement's whole-profile load superseded the
# receipt the Controller was still working on (30 of 35 applies superseded, 27 of 33
# run-switches cancelled by the sweep's own loads). Only the Controller ends such a
# wait: the receipt's own end, its stall alarm, or newer content.
#
# Every scenario runs against the Controller's stall alarm as vonk-forge #1899 raises
# it (``sweep_fakes.StallAlarm``): one ``PROGRESS_STALL_WINDOW`` after a wait last moved
# forward, also for wait-only applications such as ``receipt-missing``. Today's
# Controller raises it only from ``progress.blockers``, so the stall-alarm endings depend
# on #1899 being deployed. A release today's Controller already produces: the child or
# application fails (reconcile.py:440-450).


DIGEST = "1" * 64


#: Each lane's local window: shorter than the Controller's stall window, so a lane's
#: window runs out while the Controller still works its receipt without alarm.
WINDOW = 600.0


def held_lane(tmp_path, monkeypatch, node_count=1, bound=None, first_wait=True):
    """Lane A is bound and its Run/Switch child waits on the Controller; B is not queued.

    ``first_wait=False``: the child shows no wait yet; adding the application to ``waiting``
    starts it.
    """
    a = FakeRecipe(
        "a",
        content="a" * 64,
        digests=(DIGEST,),
        local="cached",
        node_count=node_count,
        load_seconds=10**6,
    )
    b = FakeRecipe("b", content="b" * 64, digests=(DIGEST,), local="cached")
    sweep, fleet, clock = make_sweep(
        tmp_path,
        [a, b],
        [FakeModel(DIGEST, local="cached")],
        timeouts=TimeoutPolicy(
            first_start_seconds=WINDOW, floor_seconds=WINDOW, cap_seconds=WINDOW
        ),
    )
    clock.t = datetime.fromisoformat(RECEIPT["recorded_at"]).timestamp()
    if bound is not None:
        sweep.cfg.held_stall_seconds = bound
    sweep.preflight()
    sweep.refresh_catalog()
    sweep.cached_models = sweep._cached_models()
    sweep.queue = [a.key]
    sweep.schedule(clock.now())
    (application,) = fleet.apps
    original = fleet._app_doc
    waiting = {application} if first_wait else set()

    def observed(app):
        document = original(app)
        if app["id"] in waiting and app["state"] == LifecycleState.RUNNING:
            document.update(controller_document(RECEIPT, app))
        return document

    monkeypatch.setattr(fleet, "_app_doc", observed)
    alarm = StallAlarm(fleet).install(monkeypatch)
    sweep.advance_slots(clock.now())
    slot = sweep.state.slots[a.key]
    if first_wait:
        assert slot["watch"]["wait"]["controller"]["reason"] == "receipt-missing"
    assert sweep.state.data["loads"][slot["request_key"]]["admission_unbound"] is False
    assert slot["deadline"] - slot["started_at"] == WINDOW < PROGRESS_STALL_WINDOW
    return sweep, fleet, clock, a, b, application, waiting, alarm


def until_alarm(sweep, clock, alarm, slot):
    """Observe each poll until the lane ends; it is held until the Controller alarms."""
    for _ in range(1000):
        clock.sleep(sweep.cfg.poll_seconds)
        sweep.advance_slots(clock.now())
        if slot["phase"] != "loading":
            assert alarm.alarmed, "released before the Controller's stall alarm"
            return
    raise AssertionError("the hold never ended")


def expire_window_and_place_b(sweep, clock, a, b):
    slot = sweep.state.slots[a.key]
    clock.t = slot["watch"]["wait_deadline"] + 1
    sweep.advance_slots(clock.now())
    sweep.enqueue_finished_cleanup()
    sweep.queue = [a.key, b.key]
    sweep.schedule(clock.now())


def test_window_expiry_never_supersedes_the_sweeps_own_held_receipt(
    tmp_path, monkeypatch
) -> None:
    sweep, fleet, clock, a, b, application, _, _ = held_lane(tmp_path, monkeypatch)
    expire_window_and_place_b(sweep, clock, a, b)
    # A keeps its lane, its Spark and its assignment; B takes the free Spark.
    assert sweep.state.slots[a.key]["phase"] == "loading"
    assert sweep.state.slots[b.key]["node_ids"] == ["spk_b"]
    exported = {x["assignment_name"] for x in fleet.profiles[90]["assignments"]}
    assert {"a", "b"} <= exported
    assert not [c for c in fleet.writes(90) if c[:3] == ("profile", "remove", "a")]
    # B's whole-profile load adopted A's unchanged child: the receipt continues.
    assert fleet.apps[application]["state"] == LifecycleState.RUNNING
    assert any(run["alias"] == "a" for run in fleet.runs)
    assert sweep.state.entry(a.key).get("attempts", 0) == 0
    assert "controller_wait" not in sweep.state.entry(a.key)
    # Never silent: the status names the held receipt, not a due re-plan.
    write_status(sweep)
    status = (tmp_path / "status.md").read_text()
    assert f"held on Controller receipt {application}" in status
    assert "re-plan due" not in status


def test_a_held_receipt_ends_on_its_own_end(tmp_path, monkeypatch) -> None:
    sweep, fleet, clock, a, b, application, waiting, _ = held_lane(
        tmp_path, monkeypatch
    )
    expire_window_and_place_b(sweep, clock, a, b)
    # The Controller's child receipt arrives and the run comes up: A goes on.
    waiting.clear()
    for item in fleet.apps[application]["assign"]:
        item["at"] = clock.now()
    clock.sleep(sweep.cfg.poll_seconds)
    sweep.advance_slots(clock.now())
    assert sweep.state.slots[a.key]["phase"] == "smoking"
    assert sweep.state.entry(a.key).get("attempts", 0) == 0


def test_a_held_receipt_ends_on_the_controllers_stall_alarm(
    tmp_path, monkeypatch
) -> None:
    """Depends on vonk-forge #1899: the alarm on a receipt-missing application."""
    sweep, _, clock, a, b, application, _, alarm = held_lane(tmp_path, monkeypatch)
    expire_window_and_place_b(sweep, clock, a, b)
    slot = sweep.state.slots[a.key]
    until_alarm(sweep, clock, alarm, slot)
    assert slot["phase"] == "finished"
    # The alarm comes one stall window after the wait last moved, never earlier.
    (since,) = {at for at, app in alarm.alarmed if app == application}
    assert since - slot["started_at"] > PROGRESS_STALL_WINDOW
    assert sweep.controller_wait_holds()[a.key].live
    assert sweep.state.entry(a.key).get("attempts", 0) == 0


def test_a_blind_pass_does_not_release_a_held_receipt(tmp_path, monkeypatch) -> None:
    sweep, _, clock, a, _, _, _, _ = held_lane(tmp_path, monkeypatch)
    slot = sweep.state.slots[a.key]
    clock.t = slot["watch"]["wait_deadline"] + 1
    sweep.blind = True
    sweep._advance_loading(a.key, slot, clock.now())
    assert slot["phase"] == "loading"


def test_newer_content_steers_past_a_held_receipt(tmp_path, monkeypatch) -> None:
    sweep, _, clock, a, b, _, _, _ = held_lane(tmp_path, monkeypatch)
    expire_window_and_place_b(sweep, clock, a, b)
    recipe = sweep.recipes[a.key]
    sweep.recipes[a.key] = replace(recipe, content_sha256="d" * 64)
    clock.sleep(sweep.cfg.poll_seconds)
    sweep.advance_slots(clock.now())
    assert sweep.state.slots[a.key]["phase"] == "finished"
    sweep.enqueue_finished_cleanup()
    sweep._refresh_controller_waits(clock.now())
    clock.sleep(sweep.cfg.defer_delay + 1)
    assert a.key in {r.key for r in sweep.ready_candidates()}
    assert sweep.state.entry(a.key).get("attempts", 0) == 0


def test_a_hold_that_clears_without_movement_is_no_recipe_silence(
    tmp_path, monkeypatch
) -> None:
    sweep, fleet, clock, a, _, _, _, _ = held_lane(tmp_path, monkeypatch)
    shown = fleet._app_doc
    declared = {"wait": False}

    def document(app):
        # The recorded child snapshot throughout; only the Controller's wait comes and goes.
        observed = shown(app)
        if not declared["wait"]:
            observed.pop("wait", None)
            observed.pop("next_attempt_at", None)
        return observed

    monkeypatch.setattr(fleet, "_app_doc", document)
    slot = sweep.state.slots[a.key]
    sweep.advance_slots(clock.now())  # own work seen moving
    assert "progressed_at" in slot["watch"]
    declared["wait"] = True
    for _ in range(2):  # past the lane window, inside the Controller's
        clock.sleep(WINDOW)
        sweep.advance_slots(clock.now())
        assert slot["phase"] == "loading"
    # The wait clears and the child shows exactly what it showed before the hold.
    declared["wait"] = False
    clock.sleep(sweep.cfg.poll_seconds)
    sweep.advance_slots(clock.now())
    assert slot["phase"] == "loading"
    assert sweep.state.entry(a.key).get("attempts", 0) == 0


def test_a_held_receipt_ends_when_the_controller_fails_its_child(
    tmp_path, monkeypatch
) -> None:
    # Today's Controller: a load follows its child, and a child that ended failed is
    # a definite end of the application (reconcile.py:440-450).
    sweep, fleet, clock, a, b, application, _, _ = held_lane(tmp_path, monkeypatch)
    expire_window_and_place_b(sweep, clock, a, b)
    fleet.apps[application].update(
        state=LifecycleState.FAILED, reason="Profile step 1 ended in failed"
    )
    clock.sleep(sweep.cfg.poll_seconds)
    sweep.advance_slots(clock.now())
    assert sweep.state.slots[a.key]["phase"] == "finished"
    assert "spk_a" not in {
        node
        for slot in sweep.state.slots.values()
        if slot["phase"] == "loading"
        for node in slot["node_ids"]
    }
    (row,) = [row for row in sweep.log.entries() if row.get("recipe") == a.key]
    assert row["evidence"]["application_state"] == LifecycleState.FAILED


def test_an_offline_lane_spark_keeps_a_held_dual_until_the_stall_alarm(
    tmp_path, monkeypatch
) -> None:
    """Depends on vonk-forge #1899: the alarm on a receipt-missing application."""
    sweep, fleet, clock, a, _, application, _, alarm = held_lane(
        tmp_path, monkeypatch, node_count=2
    )
    slot = sweep.state.slots[a.key]
    assert sorted(slot["node_ids"]) == ["spk_a", "spk_b"]
    fleet.offline_nodes.add("spk_b")
    # The receipt cannot move; the Controller alarms on it and the hold ends, bounded.
    until_alarm(sweep, clock, alarm, slot)
    assert slot["phase"] == "finished"
    assert fleet.apps[application]["state"] == LifecycleState.RUNNING
    assert sweep.controller_wait_holds()[a.key].live
    assert sweep.state.entry(a.key).get("attempts", 0) == 0


def test_the_fake_alarm_has_the_controllers_shape(tmp_path, monkeypatch) -> None:
    """vonk-forge #1899: only the stall is stored; the alarm is read-time, last."""
    _, fleet, clock, _, _, application, _, alarm = held_lane(tmp_path, monkeypatch)
    app = fleet.apps[application]
    fresh = fleet._app_doc(app)
    assert all(b["code"] != STALLED for b in fresh["wait"]["blockers"])
    clock.sleep(PROGRESS_STALL_WINDOW + 1)
    view = fleet._app_doc(app)
    for blockers in (
        view["blockers"],
        view["progress"]["blockers"],
        view["wait"]["blockers"],
    ):
        assert [b["code"] for b in blockers] == ["receipt-missing", STALLED]
        assert blockers[-1]["severity"] == "error"
        assert blockers[-1]["detail"].startswith("No progress since ")
        assert blockers[-1]["detail"].endswith(
            ": receipt-missing: Waiting for the exact Run/Switch child receipt"
        )
    assert view["state"] == LifecycleState.RUNNING
    assert app["state"] == LifecycleState.RUNNING
    assert "stalled" not in app
    assert alarm.alarmed


def test_an_old_wait_only_row_alarms_at_its_first_re_check(
    tmp_path, monkeypatch
) -> None:
    """vonk-forge #1899: a first observation begins at the row's own write or wait."""
    _, fleet, clock, _, _, application, _, _ = held_lane(tmp_path, monkeypatch)
    app = fleet.apps[application]
    for written, alarmed in (
        (clock.now() - PROGRESS_STALL_WINDOW - 60, True),
        (clock.now() - 60, False),
    ):
        app["updated_at"] = written
        document = fleet._app_doc(app)
        document["wait"]["first_blocked_at"] = datetime.fromtimestamp(
            written - 10, UTC
        ).isoformat()
        view = StallAlarm(fleet).view(document, app)  # the upgraded Controller
        codes = [b["code"] for b in view["wait"]["blockers"]]
        assert (codes[-1] == STALLED) is alarmed


#: Under the Controller's stall window, over the lane window: the sweep's own bound ends first.
BOUND = 900.0


def test_a_held_wait_without_progress_ends_deferred_alarmed_and_stays_out(
    tmp_path, monkeypatch
) -> None:
    sweep, fleet, clock, a, _, application, _, alarm = held_lane(
        tmp_path, monkeypatch, bound=BOUND
    )
    shown = fleet._app_doc

    def replayed(app):
        document = shown(app)
        # runtime-install is exempt like start (#4791); target-copy stays under the bound.
        document["progress"]["child_progress"]["phase"] = "target-copy"
        document["progress"]["intended_profile"] = {"reviewed_application_id": "first"}
        document["status_reason"] = "objects do not match the cache manifest"
        return document

    monkeypatch.setattr(fleet, "_app_doc", replayed)
    slot = sweep.state.slots[a.key]
    started = slot["watch"]["wait_started_at"]
    until_alarm_free = 0
    while slot["phase"] == "loading":
        clock.sleep(sweep.cfg.poll_seconds)
        sweep.advance_slots(clock.now())
        until_alarm_free += 1
        assert until_alarm_free < 1000
    assert not alarm.alarmed
    assert clock.now() - started > BOUND
    entry = sweep.state.entry(a.key)
    assert entry["wait_deferral"]["code"] == "sweep.wait_budget_exhausted"
    assert entry.get("attempts", 0) == 0
    hold = sweep.controller_wait_holds()[a.key]
    assert hold.live
    assert hold.application_id == application
    assert hold.alert is not None
    assert "first" in hold.alert
    assert "objects do not match the cache manifest" in hold.alert
    write_status(sweep)
    assert hold.alert in json.loads((tmp_path / "status.json").read_text())["alerts"]
    # Unchanged identity, release and failure: not planned again, however long it waits.
    sweep.enqueue_finished_cleanup()
    sweep.queue = [a.key]
    clock.sleep(10 * sweep.cfg.defer_delay)
    sweep._refresh_controller_waits(clock.now())
    assert a.key not in {r.key for r in sweep.ready_candidates()}
    # New content releases it.
    sweep.recipes[a.key] = replace(sweep.recipes[a.key], content_sha256="d" * 64)
    sweep._refresh_controller_waits(clock.now())
    assert a.key in {r.key for r in sweep.ready_candidates()}


def test_a_held_wait_whose_marks_rise_keeps_its_lane(tmp_path, monkeypatch) -> None:
    sweep, fleet, clock, a, _, _, _, _ = held_lane(tmp_path, monkeypatch, bound=BOUND)
    shown = fleet._app_doc

    def copying(app):
        document = shown(app)
        child = document.setdefault("progress", {}).setdefault("child_progress", {})
        child["bytes"] = 10**12 + int(clock.now())  # bytes keep moving under the wait
        return document

    monkeypatch.setattr(fleet, "_app_doc", copying)
    slot = sweep.state.slots[a.key]
    for _ in range(int(1.5 * BOUND / sweep.cfg.poll_seconds)):
        clock.sleep(sweep.cfg.poll_seconds)
        sweep.advance_slots(clock.now())
        assert slot["phase"] == "loading"
    assert a.key not in sweep.controller_wait_holds()


def test_a_wait_free_poll_per_replay_never_restarts_the_bound(
    tmp_path, monkeypatch
) -> None:
    """The Controller clears the wait at each replay's step dispatch: no movement (2026-11-30)."""
    sweep, fleet, clock, a, _, _, _, alarm = held_lane(
        tmp_path, monkeypatch, bound=BOUND
    )
    shown = fleet._app_doc
    polls = {"n": 0}

    def document(app):
        observed = shown(app)
        child = observed["progress"]["child_progress"]
        # runtime-install is exempt like start (#4791); target-copy stays under the bound.
        child["phase"] = "target-copy"
        polls["n"] += 1
        if polls["n"] % 30 == 0:
            # A running replay row: no wait, a restamped phase, the same marks.
            observed.pop("wait", None)
            observed.pop("next_attempt_at", None)
            child["operation"]["last_progress_at"] = str(clock.now())
        return observed

    monkeypatch.setattr(fleet, "_app_doc", document)
    slot = sweep.state.slots[a.key]
    started = slot["watch"]["wait_started_at"]
    while slot["phase"] == "loading":
        clock.sleep(sweep.cfg.poll_seconds)
        sweep.advance_slots(clock.now())
        assert clock.now() - started <= BOUND + sweep.cfg.poll_seconds
    assert polls["n"] >= 30
    assert not alarm.alarmed
    assert (
        sweep.state.entry(a.key)["wait_deferral"]["code"]
        == "sweep.wait_budget_exhausted"
    )
    assert sweep.controller_wait_holds()[a.key].alert


def test_an_engine_start_without_marks_stays_under_the_controllers_alarm(
    tmp_path, monkeypatch
) -> None:
    """A start raises no forward mark and can run past the bound (1941 s passed, 2026-11-01)."""
    sweep, fleet, clock, a, _, _, _, alarm = held_lane(
        tmp_path, monkeypatch, bound=BOUND
    )
    shown = fleet._app_doc

    def starting(app):
        observed = shown(app)
        observed["progress"]["child_progress"]["phase"] = "start"
        return observed

    monkeypatch.setattr(fleet, "_app_doc", starting)
    slot = sweep.state.slots[a.key]
    for _ in range(int(1.5 * BOUND / sweep.cfg.poll_seconds)):
        clock.sleep(sweep.cfg.poll_seconds)
        sweep.advance_slots(clock.now())
        assert slot["phase"] == "loading"
    assert not alarm.alarmed
    until_alarm(sweep, clock, alarm, slot)


def test_a_runtime_install_without_marks_stays_under_the_controllers_alarm(
    tmp_path, monkeypatch
) -> None:
    """A runtime-install can run past the bound without mark rises (observed 1772 s, #4791)."""
    sweep, fleet, clock, a, _, _, _, alarm = held_lane(
        tmp_path, monkeypatch, bound=BOUND
    )
    shown = fleet._app_doc

    def installing(app):
        observed = shown(app)
        observed["progress"]["child_progress"]["phase"] = "runtime-install"
        return observed

    monkeypatch.setattr(fleet, "_app_doc", installing)
    slot = sweep.state.slots[a.key]
    for _ in range(int(1.5 * BOUND / sweep.cfg.poll_seconds)):
        clock.sleep(sweep.cfg.poll_seconds)
        sweep.advance_slots(clock.now())
        assert slot["phase"] == "loading"
    assert not alarm.alarmed
    until_alarm(sweep, clock, alarm, slot)


@pytest.mark.parametrize(
    "first_wait", [True, False], ids=["waited-before", "first-wait"]
)
def test_a_wait_after_long_own_progress_keeps_its_lane(
    tmp_path, monkeypatch, first_wait
) -> None:
    """The bound counts from the wait's own start, not from the lane's: no stale clock."""
    sweep, fleet, clock, a, _, application, waiting, _ = held_lane(
        tmp_path, monkeypatch, bound=BOUND, first_wait=first_wait
    )
    waiting.add(application)
    shown = fleet._app_doc
    declared = {"wait": False, "steps": 0}

    def document(app):
        observed = shown(app)
        observed.setdefault("progress", {})["completed_steps"] = declared["steps"]
        if not declared["wait"]:
            observed.pop("wait", None)
            observed.pop("next_attempt_at", None)
        return observed

    monkeypatch.setattr(fleet, "_app_doc", document)
    slot = sweep.state.slots[a.key]
    # Own work moves for longer than the bound; no wait is shown.
    for _ in range(int(1.2 * BOUND / sweep.cfg.poll_seconds)):
        declared["steps"] += 1
        clock.sleep(sweep.cfg.poll_seconds)
        sweep.advance_slots(clock.now())
        assert slot["phase"] == "loading"
    # A legitimate held wait begins: its first ticks are not silence.
    declared["wait"] = True
    for _ in range(3):
        clock.sleep(sweep.cfg.poll_seconds)
        sweep.advance_slots(clock.now())
        assert slot["phase"] == "loading"
    assert a.key not in sweep.controller_wait_holds()


def test_a_hold_survives_the_lineage_rotating_its_rows(tmp_path, monkeypatch) -> None:
    sweep, fleet, clock, a, _, application, waiting, _ = held_lane(
        tmp_path, monkeypatch, bound=BOUND
    )
    slot = sweep.state.slots[a.key]
    while slot["phase"] == "loading":
        clock.sleep(sweep.cfg.poll_seconds)
        sweep.advance_slots(clock.now())
    # The Controller replays: a new queued row (no progress yet) takes over from the old one.
    old = fleet.apps[application]
    new = dict(old, id="replay-1", state="queued", successor_of=application)
    new["assign"] = [dict(item) for item in old["assign"]]
    fleet.apps["replay-1"] = new
    old.update(state=LifecycleState.SUPERSEDED, superseded_by="replay-1")
    waiting.add("replay-1")
    clock.sleep(sweep.cfg.defer_delay + 1)
    sweep._refresh_controller_waits(clock.now())
    hold = sweep.controller_wait_holds()[a.key]
    assert hold.application_id == "replay-1"
    clock.sleep(sweep.cfg.defer_delay + 1)
    sweep._refresh_controller_waits(clock.now())
    assert a.key in sweep.controller_wait_holds()


# ----------------------------------------------------------------------------
# An ended Controller wait receipt is planned again later, never followed astray.
#
# Behaviour through ``_tick()`` against the faithful fake: a pending admission ends
# superseded by the newer load that takes its Sparks (``superseded_by``), or with no
# successor once a newer profile save reaches its next re-plan.


WAIT = 600.0  # every lane's local wait budget


REPLAN_CAP = 3600.0  # run.ENDED_RECEIPT_REPLAN_CAP


@pytest.fixture
def gateway():
    gateway = Gateway()
    yield gateway
    gateway.stop()


def _recipe(slug: str, **kwargs: Any) -> FakeRecipe:
    return FakeRecipe(slug, (DIGEST,), content=slug[0] * 64, local="cached", **kwargs)


def _make(tmp_path, gateway, recipes):
    sweep, fleet, clock = make_sweep(
        tmp_path,
        recipes,
        [FakeModel(DIGEST, local="cached")],
        gateway=gateway,
        timeouts=TimeoutPolicy(
            first_start_seconds=WAIT, floor_seconds=WAIT, cap_seconds=WAIT
        ),
    )
    sweep.preflight()
    sweep.refresh_catalog()
    return sweep, fleet, clock


def _placed(fleet, key: str) -> list[float]:
    """When the sweep put ``key`` into the sweep profile (one entry per placement)."""
    return sorted(
        {
            at
            for (profile, args), at in zip(fleet.calls, fleet.call_times, strict=False)
            if profile == 90 and args[:3] == ("profile", "add", key)
        }
    )


def _one_dependency(app: dict[str, Any]) -> dict[str, Any]:
    """A bound child's typed dependency (child waits of two applications can share it).

    Never a pending admission's wait: the Controller stamps that with the application
    itself (the fake's default ``_admission_wait``).
    """
    reason = "observation-unavailable"
    return {
        "reason": reason,
        "blockers": [
            {
                "code": reason,
                "detail": reason,
                "operation": {"id": "dependency-1", "kind": "fleet-profile"},
                "severity": "warning",
            }
        ],
    }


def _passed(sweep, recipe: FakeRecipe) -> bool:
    return sweep.state.entry(recipe.key).get("status") == RecipeStatus.PASSED


@pytest.mark.unbounded_clock
def test_a_receipt_that_keeps_ending_is_planned_again_at_growing_intervals(
    tmp_path, gateway
) -> None:
    held = _recipe("a", blocked=True)
    others = [_recipe(f"{slug}x", load_seconds=500) for slug in "bcd"]
    sweep, fleet, clock = _make(tmp_path, gateway, [held, *others])
    start = clock.now()
    while clock.now() - start < 12 * 3600:
        sweep._tick()
        clock.sleep(60)  # a minute is far below every gap judged (>= WAIT)
    # The other Spark keeps getting work: every other recipe passed.
    assert all(_passed(sweep, r) for r in others)
    placed = _placed(fleet, held.key)
    gaps = [later - earlier for earlier, later in pairwise(placed)]
    assert len(gaps) >= 4
    # Never back to back: each re-placement waits at least as long as the one
    # before (time-based doubling) until the ceiling, then stays at the ceiling.
    assert all(gap > WAIT + sweep.cfg.defer_delay for gap in gaps)
    assert all(later >= min(earlier, REPLAN_CAP) for earlier, later in pairwise(gaps))
    assert gaps[-1] >= REPLAN_CAP
    assert sweep.state.entry(held.key).get("attempts", 0) == 0


def test_successor_of_another_recipe_is_not_followed_or_shared(
    tmp_path, gateway, monkeypatch
) -> None:
    # A waits for admission on spark-a for ever. Once its lane is released, B takes
    # spark-a: B's admission retires A's receipt (superseded_by = B's load), and B's
    # bound child then waits on the same typed dependency: the Controller still works
    # that receipt, so B keeps its lane while the other Spark keeps taking work.
    held = _recipe("a", blocked=True)
    taker = _recipe("b", load_seconds=10**6)
    later = [_recipe(f"{slug}x", load_seconds=300) for slug in "cdef"]
    sweep, fleet, clock = _make(tmp_path, gateway, [held, taker, *later])
    shown = fleet._app_doc

    def document(app):
        doc = shown(app)
        if not app.get("admission_pending") and any(
            item["alias"] == "b" for item in app["assign"]
        ):
            doc["wait"] = _one_dependency(app)
        return doc

    monkeypatch.setattr(fleet, "_app_doc", document)
    first: str | None = None
    for _ in range(900):
        sweep._tick()
        hold = sweep.controller_wait_holds().get(held.key)
        if first is None and hold is not None:
            first = hold.application_id
        # Another recipe's load is no continuation of A's receipt, so it cannot
        # make B's wait look shared: nothing pauses the fleet.
        assert sweep.controller_wait_issue() is None
        if all(_passed(sweep, r) for r in later):
            break
        clock.sleep(10)
    assert first is not None
    holds = sweep.controller_wait_holds()
    slot = sweep.state.slots[taker.key]
    assert slot["phase"] == "loading"
    assert taker.key not in holds
    assert fleet.apps[first]["state"] == LifecycleState.SUPERSEDED
    assert (
        fleet.apps[first]["superseded_by"]
        == sweep.state.data["loads"][slot["request_key"]]["app_id"]
    )
    # A's hold never followed into B's load: it ended and plans A again later.
    assert holds[held.key].application_id == first
    assert held.key not in {r.key for r in sweep.ready_candidates()}
    # Unrelated recipes kept being placed on the other Spark past B's local window.
    assert all(_passed(sweep, r) for r in later)
    assert max(_placed(fleet, later[-1].key)) > min(_placed(fleet, taker.key)) + WAIT


def test_two_expired_pending_admissions_replan_and_admit_fresh_requests(
    tmp_path, gateway
) -> None:
    # A and B each wait for admission on their own application (the Controller's
    # defer path: persisted_waits.schedule_wait stamps the application itself), so
    # their waits are never shared. Each receipt ends superseded with no successor
    # (the sweep's own saves retired it at its next re-plan) and each recipe gets a
    # fresh request that is admitted once the Controller's hold ends.
    a = _recipe("a", blocked=True, blocked_for=3600)
    b = _recipe("b", blocked=True, blocked_for=3600)
    sweep, fleet, clock = _make(tmp_path, gateway, [a, b])
    start = clock.now()
    receipts: dict[str, str] = {}
    for _ in range(900):
        sweep._tick()
        for recipe in (a, b):
            hold = sweep.controller_wait_holds().get(recipe.key)
            if hold is not None:
                receipts.setdefault(recipe.key, hold.application_id)
        # Two admission waits, each on its own application: never one incident.
        assert sweep.controller_wait_issue() is None
        if _passed(sweep, a) and _passed(sweep, b):
            break
        clock.sleep(10)
    assert set(receipts) == {a.key, b.key}
    assert receipts[a.key] != receipts[b.key]
    ended = [fleet.apps[app] for app in receipts.values()]
    assert {app["state"] for app in ended} == {LifecycleState.SUPERSEDED}
    assert all(app.get("superseded_by") is None for app in ended)
    # Each recipe got a fresh request after its first receipt and passed.
    for recipe in (a, b):
        first = fleet.apps[receipts[recipe.key]]["created"]
        assert max(_placed(fleet, recipe.key)) > first
        assert _passed(sweep, recipe)
    assert clock.now() - start < 3600 + 2 * REPLAN_CAP


# ----------------------------------------------------------------------------
# Ended intents release request identities; uncertain reads never duplicate effects.


def setup(tmp_path: Path):
    fake = FakeRecipe("fresh")
    sweep, fleet, clock = make_sweep(
        tmp_path,
        [fake],
        [FakeModel("m1")],
        prefetch=PrefetchConfig(pin_profile=92, pin_spark="spark-a"),
    )
    sweep.refresh_catalog()
    return sweep, fleet, clock, sweep.recipes[fake.key]


@pytest.mark.parametrize(
    "ending", [LifecycleState.CANCELLED, LifecycleState.SUPERSEDED]
)
@pytest.mark.parametrize("resume", [False, True])
def test_ended_download_releases_key_then_fresh_selector_completes(
    tmp_path: Path,
    ending: LifecycleState,
    resume: bool,
) -> None:
    sweep, fleet, clock, recipe = setup(tmp_path)
    prefetch = sweep.prefetcher
    prefetch._request(recipe, "model")
    old = copy.deepcopy(sweep.state.downloads[recipe.key])
    fleet.ops[old["operation_id"]]["state"] = ending
    prefetch._poll()
    retired = sweep.state.downloads[recipe.key]
    assert "request_key" not in retired
    assert retired["previous_request_key"] == old["request_key"]
    assert retired["terminal_receipt"]["state"] == ending
    assert not prefetch._active(recipe.key)
    assert not prefetch._can_request(recipe, clock.now())
    assert retired["retry_at"] - clock.now() <= PIN_RETRY_MAX_SECONDS
    if resume:
        sweep.state.save()
        sweep.state = State.load(sweep.state.path, clock.now)
        prefetch.state = sweep.state
    clock.sleep(prefetch.config.retry_cooldown)
    assert prefetch._can_request(recipe, clock.now())
    prefetch.tick(
        sweep.recipes,
        sweep.models,
        [recipe],
        sweep.sizes,
        sweep._present(),
        sweep.boost,
        sweep._cached_models(),
    )
    current = sweep.state.downloads[recipe.key]
    assert current["request_key"] != old["request_key"]
    assert current["operation_id"] != old["operation_id"]
    assert current["retry_of_operation_id"] is None
    clock.sleep(fleet.download_seconds + 1)
    prefetch._poll()
    assert current["state"] == LifecycleState.SUCCEEDED
    assert not any(
        "observing original request" in e["message"] for e in sweep.state.data["events"]
    )


def test_unreadable_or_foreign_ending_preserves_identity_with_bounded_reads(
    tmp_path: Path,
) -> None:
    sweep, fleet, clock, recipe = setup(tmp_path)
    prefetch = sweep.prefetcher
    prefetch._request(recipe, "model")
    old = copy.deepcopy(sweep.state.downloads[recipe.key])
    canonical = fleet._op_doc(fleet.ops[old["operation_id"]])
    for status, document in (
        (2, {"error_type": "control_api", "code": "controller.transport_timeout"}),
        (0, {**canonical, "state": LifecycleState.CANCELLED, "id": "foreign"}),
        (0, {**canonical, "state": LifecycleState.SUPERSEDED, "request_id": "foreign"}),
    ):
        fleet.observations.append((("recipe", "progress"), status, document))
        prefetch._poll()
        assert sweep.state.downloads[recipe.key]["request_key"] == old["request_key"]
        assert not prefetch._can_request(recipe, clock.now())
        calls = len(fleet.calls)
        prefetch._poll()
        assert len(fleet.calls) == calls
        clock.sleep(60)
    assert len([c for _, c in fleet.calls if c[:2] == ("recipe", "download")]) == 1


def test_repeated_endings_back_off_to_a_fixed_ceiling(tmp_path: Path) -> None:
    sweep, fleet, clock, recipe = setup(tmp_path)
    delays = []
    keys = set()
    for _ in range(9):
        sweep.prefetcher._request(recipe, "model")
        record = sweep.state.downloads[recipe.key]
        keys.add(record["request_key"])
        fleet.ops[record["operation_id"]]["state"] = LifecycleState.CANCELLED
        sweep.prefetcher._poll()
        delay = record["retry_at"] - clock.now()
        delays.append(delay)
        clock.sleep(delay)
        assert sweep.prefetcher._can_request(recipe, clock.now())
    assert len(keys) == 9
    assert delays == sorted(delays)
    assert max(delays) == PIN_RETRY_MAX_SECONDS


@pytest.mark.parametrize("missing", [False, True])
def test_pin_observation_recovers_current_assignments_without_gating_downloads(
    tmp_path: Path,
    missing: bool,
) -> None:
    sweep, fleet, clock, recipe = setup(tmp_path)
    prefetch = sweep.prefetcher
    fleet.observations.append(
        (
            ("profile", "export"),
            2,
            {
                "error_type": "control_api",
                "code": "controller.not_found"
                if missing
                else "controller.transport_timeout",
            },
        )
    )

    def reconcile():
        present = set(recipe.model_digests)
        plans = prefetch.plan_queue([recipe], sweep.sizes, present, sweep.boost)
        prefetch._reconcile_pins(plans, {recipe.key: recipe}, present)

    reconcile()
    if not missing:
        assert "controller.transport_timeout" in (prefetch.pin_error or "")
        before = len(fleet.calls)
        reconcile()
        assert len(fleet.calls) == before
        assert prefetch._can_request(recipe, clock.now())
        prefetch._request(recipe, "model")
        clock.sleep(prefetch.config.retry_cooldown)
    fleet.profiles.setdefault(92, {"assignments": [], "revision": 1})["assignments"] = [
        {"assignment_name": pin_alias("obsolete")},
        {"assignment_name": "foreign"},
    ]
    reconcile()
    assert {a["assignment_name"] for a in fleet.profiles[92]["assignments"]} == {
        "foreign",
        pin_alias(recipe.key),
    }
    assert prefetch.pin_error is None
    assert prefetch.pin_failures == 0
    assert (
        bool([c for _, c in fleet.calls if c[:2] == ("profile", "configure")])
        == missing
    )


@pytest.mark.parametrize(
    "ending",
    [LifecycleState.FAILED, LifecycleState.CANCELLED, LifecycleState.SUPERSEDED],
)
@pytest.mark.parametrize("projection", [False, True])
def test_terminal_clear_without_stop_receipt_admits_fresh_clear_from_current_fleet(
    tmp_path: Path,
    ending: LifecycleState,
    projection: bool,
) -> None:
    sweep, fleet, clock, _ = setup(tmp_path)
    fleet.runs.append(
        {
            "alias": "external",
            "recipe": "external",
            "run_id": "run-external",
            "node_ids": ["spk_a"],
            "ready": True,
        }
    )
    fleet.cleanup_stop_seconds["external"] = 3600
    sweep.preflight()
    assert sweep._take_over(clock.now())
    old_key, load = next(iter(sweep.state.data["cleanup_loads"].items()))
    app = fleet.apps[load["app_id"]]
    app["state"] = ending
    document = fleet._app_doc(app)
    if not projection:
        document["progress"] = {}
    fleet.observations.append((("profile", "progress"), 0, document))
    sweep.observe_cleanup()
    assert load["terminal_receipt"]["state"] == ending
    # The fleet can change after the ending. The fresh clear must re-read it.
    fleet.runs[0]["run_id"] = "run-new"
    clock.sleep(300)
    assert sweep._take_over(clock.now())
    new_key = next(reversed(sweep.state.data["cleanup_loads"]))
    assert new_key != old_key
    assert (
        sweep.state.data["cleanup_loads"][new_key]["reviewed_stops"]
        != load["reviewed_stops"]
    )
    assert any(p.run_id == "run-new" for p in sweep.fleet.presences)


def test_terminal_receipt_reconnects_after_lost_acceptance_reply(
    tmp_path: Path,
) -> None:
    sweep, fleet, clock, recipe = setup(tmp_path)
    prefetch = sweep.prefetcher
    prefetch._request(recipe, "model")
    record = sweep.state.downloads[recipe.key]
    old_key = record["request_key"]
    operation = record.pop("operation_id")
    record["requested_intent"] = record["accepted_intent"]
    record["state"] = LifecycleState.OBSERVING
    fleet.ops[operation]["state"] = LifecycleState.CANCELLED
    sweep.state.save()
    sweep.state = State.load(sweep.state.path, clock.now)
    prefetch.state = sweep.state
    prefetch._poll()
    record = sweep.state.downloads[recipe.key]
    assert record["terminal_receipt"]["id"] == operation
    assert record["previous_request_key"] == old_key
    clock.sleep(prefetch.config.retry_cooldown)
    assert prefetch._can_request(recipe, clock.now())
    prefetch._request(recipe, "model")
    assert sweep.state.downloads[recipe.key]["request_key"] != old_key


# ----------------------------------------------------------------------------
# New authorized intents use fresh keys; uncertain owned requests keep theirs.


OWNER = {
    "alias": "owner-glm",
    "recipe": "x",
    "run_id": "run-owner",
    "node_ids": ["spk_a", "spk_b"],
    "ready": True,
}


def _load_keys(fleet, profile: int) -> list[str]:
    return [
        c[c.index("--request-key") + 1]
        for p, c in fleet.calls
        if p == profile and c[:3] == ("profile", "load", "--yes")
    ]


def test_a_second_run_in_the_same_state_dir_clears_todays_owner_workload(
    tmp_path: Path, gateway: Gateway
) -> None:
    recipes = [FakeRecipe("a", ("m1",))]
    first, fleet, _ = make_sweep(tmp_path, recipes, [FakeModel("m1")], gateway=gateway)
    fleet.runs.append(dict(OWNER))
    first.run()
    assert first.state.recipes["vonk-forge/a"]["status"] == "passed"
    # Yesterday's takeover succeeded. Today the owner's workload is back and there is new work.
    fleet.runs.append(dict(OWNER))
    fleet.recipes["vonk-forge/b"] = FakeRecipe("b", ("m2",))
    fleet.models["m2"] = FakeModel("m2")
    again, _, _ = make_sweep(
        tmp_path,
        [*recipes, fleet.recipes["vonk-forge/b"]],
        [FakeModel("m1"), FakeModel("m2")],
        fleet=fleet,
    )
    again.state.data["took_over"] = False
    assert again.run() == 0
    assert again.state.recipes["vonk-forge/b"]["status"] == "passed"
    assert all(r["alias"] != "owner-glm" for r in fleet.runs)
    keys = _load_keys(fleet, 90)
    assert len(keys) == len(set(keys))  # no key was ever sent twice


def test_every_attempt_has_its_own_key_recorded_in_own_loads(
    tmp_path: Path, gateway: Gateway
) -> None:
    sweep, _, _ = make_sweep(
        tmp_path, [FakeRecipe("a")], [FakeModel("m1")], gateway=gateway
    )
    keys = {
        sweep._own_key(kind, profile)
        for kind in ("takeover", "stop")
        for profile in (2, 90)
        for _ in range(3)
    }
    assert len(keys) == 12
    assert sweep.state.data["own_seq"] == 12


def test_a_retired_owned_application_leaves_the_state_and_admits_new_loads(
    tmp_path: Path, gateway: Gateway
) -> None:
    sweep, fleet, _ = make_sweep(
        tmp_path, [FakeRecipe("a")], [FakeModel("m1")], gateway=gateway
    )
    fleet.runs.append(dict(OWNER))
    sweep.state.data["own_loads"].append(
        {
            "request_key": "old",
            "kind": "takeover",
            "profile": 90,
            "application_id": "app-0001",
        }
    )
    fleet.apps["app-0001"] = {
        "id": "app-0001",
        "profile": 90,
        "created": 0,
        "assign": [],
        "state": "succeeded",
        "request_key": "old",
    }
    fleet.profiles[90] = {
        "revision": 1,
        "assignments": [],
        "latest": "app-0001",
        "labels": {"purpose": "hardware-sweep"},
    }
    sweep.preflight()
    sweep.refresh_catalog()
    for _ in range(6):
        sweep.tick()
        sweep.clock.sleep(300)
    # Retired once fresh fleet facts showed nothing running; the newer clearing replaces it.
    assert "old" not in sweep.state.data["cleanup_loads"]
    assert _load_keys(fleet, 90)
    assert "old" not in _load_keys(fleet, 90)
    assert len(sweep.state.data["own_loads"]) > 1
    assert not any(r["alias"] == "owner-glm" for r in fleet.runs)
    assert sweep.state.recipes["vonk-forge/a"]["status"] != "failed"
    assert any(item["kind"] == "placement" for item in sweep.state.data["own_loads"])


def test_foreign_acceptance_reconciles_only_the_original_owned_request(
    tmp_path: Path, gateway: Gateway
) -> None:
    sweep, fleet, _ = make_sweep(
        tmp_path, [FakeRecipe("a")], [FakeModel("m1")], gateway=gateway
    )
    fleet.runs.append(dict(OWNER))
    fleet.apps["app-0001"] = {
        "id": "app-0001",
        "profile": 90,
        "created": 0,
        "assign": [],
        "state": "succeeded",
        "request_key": "old",
    }
    fleet.profiles[90] = {
        "revision": 1,
        "assignments": [],
        "latest": "app-0001",
        "labels": {"purpose": "hardware-sweep"},
    }
    fleet.stale_loads = 1
    sweep.preflight()
    sweep.refresh_catalog()
    with pytest.raises(RuntimeError, match="acceptance does not match"):
        sweep._take_over(sweep.clock.now())
    original = sweep.state.data["own_loads"][-1]
    request = original["request_key"]
    assert original.get("application_id") is None
    assert _load_keys(fleet, 90) == [request]
    sweep.clock.sleep(1800)
    for malformed in (
        {"code": "controller.not_found"},
        {"error_type": "arguments", "code": "controller.not_found"},
    ):
        fleet.observations.append((("profile", "progress"), 2, malformed))
        sweep.observe_cleanup()
        assert _load_keys(fleet, 90) == [request]
        assert original.get("application_id") is None
        sweep.clock.sleep(60)
    # A canonical not-found receipt and unchanged allowed review authorize only
    # reentry with the same request, never a timer-generated replacement key.
    sweep.observe_cleanup()
    sweep.observe_cleanup()
    assert _load_keys(fleet, 90) == [request, request]
    assert len(sweep.state.data["own_loads"]) == 1
    assert sweep.state.data["cleanup_loads"][request]["projection_known"]
    assert not sweep._cleanup_nodes()
    assert not [c for _, c in fleet.calls if c[:2] == ("profile", "cancel")]


def test_empty_aggregate_success_reobserves_fleet_and_admits_new_clear(
    tmp_path: Path, gateway: Gateway
) -> None:
    sweep, fleet, _ = make_sweep(
        tmp_path, [FakeRecipe("a")], [FakeModel("m1")], gateway=gateway
    )
    fleet.runs.append(dict(OWNER))
    fleet.ignore_clearing = (
        1  # the first clearing load "succeeds" but the owner's workload keeps running
    )
    sweep.preflight()
    sweep.refresh_catalog()
    for _ in range(20):
        if sweep.state.data["own_loads"]:
            break
        sweep.tick()
        sweep.clock.sleep(60)
    original = dict(sweep.state.data["own_loads"][-1])
    for _ in range(6):
        sweep.tick()
        sweep.clock.sleep(300)
    assert sweep.state.data["own_loads"][0] == original
    assert len(sweep.state.data["own_loads"]) > 1
    assert len(set(_load_keys(fleet, 90))) == len(_load_keys(fleet, 90))
    assert not sweep._cleanup_nodes()
    assert sweep.state.recipes["vonk-forge/a"]["status"] != "failed"
    assert any(item["kind"] == "placement" for item in sweep.state.data["own_loads"])
    assert not any(r["alias"] == "owner-glm" for r in fleet.runs)


def test_unknown_stop_projection_keeps_claims_without_testing_on_busy_fleet(
    tmp_path: Path, gateway: Gateway
) -> None:
    sweep, fleet, _ = make_sweep(
        tmp_path, [FakeRecipe("a")], [FakeModel("m1")], gateway=gateway
    )
    fleet.runs.append(dict(OWNER))
    fleet.cleanup_projection = False
    fleet.cleanup_stop_seconds["owner-glm"] = 10**6
    sweep.refresh_catalog()
    assert sweep._take_over(sweep.clock.now()) is True
    original = dict(sweep.state.data["own_loads"][-1])
    sweep.clock.sleep(1800)
    sweep.observe_cleanup()
    assert sweep.state.data["own_loads"] == [original]
    assert sweep._cleanup_nodes() == {"spk_a", "spk_b"}
    assert not [c for p, c in fleet.calls if p == 90 and c[:2] == ("profile", "add")]


def test_restores_after_resumed_runs_never_reuse_a_key(
    tmp_path: Path, gateway: Gateway
) -> None:
    recipes = [FakeRecipe("a", load_seconds=900)]
    fleet = None
    for _ in range(2):
        sweep, fleet, clock = make_sweep(
            tmp_path,
            recipes,
            [FakeModel("m1")],
            gateway=gateway if fleet is None else None,
            fleet=fleet,
            restore_owner=2,
        )
        start, fired = clock.now(), []

        def hook(now: float, start: float = start, fired: list[Any] = fired) -> None:
            if now - start >= 200 and not fired:
                fired.append(True)
                raise KeyboardInterrupt

        clock.hooks[:] = [hook]
        assert sweep.run() == 130
    restores = [
        x
        for x in json.loads((tmp_path / "state.json").read_text())["own_loads"]
        if x["kind"] == "restore-owner"
    ]
    assert len(restores) == 2
    assert restores[0]["request_key"] != restores[1]["request_key"]
    sent = _load_keys(fleet, 2)
    assert (
        len(sent) == len(set(sent)) == 2
    )  # the second restore was not answered with the first one


def test_a_sweep_with_nothing_testable_never_takes_over_the_fleet(
    tmp_path: Path, gateway: Gateway
) -> None:
    sweep, fleet, _ = make_sweep(tmp_path, [], [], gateway=gateway)
    fleet.runs.append(dict(OWNER))
    assert sweep.run() == 0
    assert any(r["alias"] == "owner-glm" for r in fleet.runs)
    assert not _load_keys(fleet, 90)


# ----------------------------------------------------------------------------
# Work under a Controller wait on a bound receipt ends only with the Controller.
#
# Replays the 2026-10-24 incident: a lane held by the Controller's info ``receipt-missing``
# wait (its run-switch child pending) while the distribution moved, froze, retried or
# flapped. The Controller still works that receipt, so neither the lane's local window nor
# a dependency deadline the Controller does not act on releases it: releasing would prune
# its assignment and the sweep's next load would supersede the receipt. The receipt's own
# end or the Controller's stall alarm does: one ``PROGRESS_STALL_WINDOW`` after the last
# new high or new child phase (``StallAlarm``, the alarm of vonk-forge #1899, which this
# behaviour depends on for wait-only receipts). Forward-only marks still renew other
# waits (``test_only_a_rising_mark_renews_a_wait``).


MODEL = "1" * 64


RECORDS = json.loads(
    (FIXTURES / "sweep-verdicts/controller-waits-2026-10-23.json").read_text()
)


# The recorded info receipt-missing wait without a Controller dependency deadline.
RECEIPT_WAIT = next(
    row["controller_document"]["wait"]
    for row in RECORDS
    if row["controller_document"]["wait"]["reason"] == "receipt-missing"
    and "dependency_deadline" not in row["controller_document"]["wait"]
)


# The same wait as recorded with the Controller's own dependency deadline.
DEADLINE_RECORD = next(
    row
    for row in RECORDS
    if row["controller_document"]["wait"]["reason"] == "receipt-missing"
    and "dependency_deadline" in row["controller_document"]["wait"]
)


#: These tests follow the Controller's own stall alarm, so the sweep's no-progress bound is out of
#: reach; the bound itself is tested in test_sweep_receipts.py.
ALARM_ENDS = 10**9


def _timeouts() -> TimeoutPolicy:
    return TimeoutPolicy(
        first_start_seconds=WINDOW, floor_seconds=WINDOW, cap_seconds=WINDOW
    )


def _held_by_receipt_wait(
    fleet, monkeypatch, wait=RECEIPT_WAIT
) -> list[dict[str, Any]]:
    """The Controller declares its wait on every running application, as recorded.

    Returns the child progress the sweep was shown, in order.
    """
    original = fleet._app_doc
    shown: list[dict[str, Any]] = []

    def held(app):
        document = original(app)
        if document["state"] == LifecycleState.RUNNING:
            document["wait"] = deepcopy(wait)
            shown.append(deepcopy(document["progress"]["child_progress"]))
        return document

    monkeypatch.setattr(fleet, "_app_doc", held)
    return shown


def _until(sweep, clock, done) -> None:
    for _ in range(1000):
        sweep.tick()
        if done():
            return
        clock.sleep(sweep.cfg.poll_seconds)
    raise AssertionError("the sweep never got there")


def _expired(tmp_path: Path, key: str) -> list[dict[str, Any]]:
    if not (tmp_path / "results.jsonl").exists():
        return []
    return [
        row["evidence"]
        for row in _rows(tmp_path)
        if row.get("recipe") == key
        and row.get("code") == SweepWaitCode.BUDGET_EXHAUSTED
    ]


def _rows(tmp_path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in (tmp_path / "results.jsonl").read_text().splitlines()
    ]


def _loads(fleet) -> list[float]:
    return [
        t
        for t, (profile, call) in zip(fleet.call_times, fleet.calls, strict=True)
        if profile == 90 and call[:3] == ("profile", "load", "--yes")
    ]


def test_bytes_moving_under_a_controller_wait_outlast_the_lane_budget(
    tmp_path: Path, gateway: Gateway, monkeypatch
) -> None:
    big = FakeRecipe(
        "big",
        content="a" * 64,
        digests=(MODEL,),
        copy_seconds=4 * WINDOW,
        load_seconds=60,
    )
    sweep, fleet, clock = make_sweep(
        tmp_path, [big], [FakeModel(MODEL)], gateway=gateway, timeouts=_timeouts()
    )
    _held_by_receipt_wait(fleet, monkeypatch)
    sweep.preflight()
    for _ in range(600):
        sweep.tick()
        if sweep.state.status(big.key) == "passed":
            break
        clock.sleep(sweep.cfg.poll_seconds)
    else:
        raise AssertionError("the moving copy never completed under the wait")
    assert not [
        row
        for row in _rows(tmp_path)
        if row.get("code") == SweepWaitCode.BUDGET_EXHAUSTED
    ]
    assert not any(c[:2] == ("profile", "cancel") for _, c in fleet.calls)


def _alarm_since(evidence: dict[str, Any]) -> float:
    """When the Controller's alarm says the wait last moved (``No progress since``)."""
    (alarm,) = [
        b for b in evidence["wait"]["controller"]["blockers"] if b["code"] == STALLED
    ]
    since = alarm["detail"].removeprefix("No progress since ").split(": ", 1)[0]
    return datetime.fromisoformat(since).timestamp()


def test_a_frozen_copy_keeps_its_held_lane_until_the_controller_alarms(
    tmp_path: Path, gateway: Gateway, monkeypatch
) -> None:
    # The copy moves for 2 windows (20 % of 10), then freezes under the same wait.
    stuck = FakeRecipe(
        "a-stuck",
        content="a" * 64,
        digests=(MODEL,),
        copy_seconds=10 * WINDOW,
        copy_stalls=True,
        memory=90 * GB,
    )
    good = FakeRecipe(
        "b-good", content="b" * 64, digests=(MODEL,), load_seconds=60, memory=90 * GB
    )
    sweep, fleet, clock = make_sweep(
        tmp_path,
        [stuck, good],
        [FakeModel(MODEL)],
        gateway=gateway,
        timeouts=_timeouts(),
    )
    fleet.sparks = fleet.sparks[:1]  # one lane: the next recipe needs the held Spark
    _held_by_receipt_wait(fleet, monkeypatch)
    alarm = StallAlarm(fleet).install(monkeypatch)
    sweep.preflight()
    _until(sweep, clock, lambda: stuck.key in sweep.state.slots)
    first_load = _loads(fleet)[0]
    frozen = first_load + 2 * WINDOW
    # Past the lane window, before the Controller's: still held, nothing else placed.
    _until(sweep, clock, lambda: clock.now() > frozen + WINDOW)
    assert not alarm.alarmed
    assert sweep.state.slots[stuck.key]["phase"] == "loading"
    assert not _expired(tmp_path, stuck.key)
    assert _loads(fleet) == [first_load]
    # The Controller alarms one stall window after the last new high; the freed
    # lane goes to the next recipe.
    _until(sweep, clock, lambda: sweep.state.status(good.key) == "passed")
    (evidence,) = _expired(tmp_path, stuck.key)
    assert evidence["wait"]["reason"] == SweepWaitReason.CONTROLLER_WAIT
    assert evidence["wait"]["controller"]["reason"] == RECEIPT_WAIT["reason"]
    since = _alarm_since(evidence)
    poll = sweep.cfg.poll_seconds
    assert frozen - 2 * poll <= since <= frozen + poll
    assert evidence["observed_at"] - since > PROGRESS_STALL_WINDOW
    assert sweep.state.entry(stuck.key).get("attempts", 0) == 0
    assert _loads(fleet)[-1] >= evidence["observed_at"]


@pytest.mark.parametrize("case", ["retried-copy", "flapping-phase"])
def test_a_retried_or_flapping_child_reaches_the_controllers_alarm(
    tmp_path: Path, gateway: Gateway, monkeypatch, case: str
) -> None:
    # Every copy attempt fails at 20 % and restarts from 0, rising again below its
    # old mark; or the child's operation flaps prepare <-> runtime-preflight with 0
    # bytes and a fresh progress time each flip. Neither is a new high or a new
    # child phase, so the Controller's window runs from the last real movement.
    recipe = FakeRecipe(
        case,
        content="a" * 64,
        digests=(MODEL,),
        copy_seconds=0 if case == "flapping-phase" else 10 * WINDOW,
        copy_retries=case == "retried-copy",
        load_seconds=10 * WINDOW,
        phase_flap=case == "flapping-phase",
    )
    sweep, fleet, clock = make_sweep(
        tmp_path,
        [recipe],
        [FakeModel(MODEL)],
        gateway=gateway,
        timeouts=_timeouts(),
        held_stall_seconds=ALARM_ENDS,
    )
    shown = _held_by_receipt_wait(fleet, monkeypatch)
    alarm = StallAlarm(fleet).install(monkeypatch)
    sweep.preflight()
    _until(sweep, clock, lambda: _expired(tmp_path, recipe.key))
    first_load = _loads(fleet)[0]
    poll = sweep.cfg.poll_seconds
    if case == "retried-copy":
        attempts = [child["operation"]["completed_bytes"] for child in shown]
        assert any(b < a for a, b in pairwise(attempts))
        last_high = first_load + 2 * WINDOW  # the first attempt's 20 %
    else:
        assert len({child["operation"]["phase"] for child in shown}) == 2
        assert len({child["operation"]["last_progress_at"] for child in shown}) > 2
        # The second operation phase is the last one not seen before.
        last_high = first_load + 30
    (evidence,) = _expired(tmp_path, recipe.key)
    since = _alarm_since(evidence)
    assert last_high - 2 * poll <= since <= last_high + 2 * poll
    assert alarm.alarmed[0][0] - since > PROGRESS_STALL_WINDOW
    # Held until the Controller's alarm: no earlier release, no second load.
    assert evidence["observed_at"] >= alarm.alarmed[0][0]
    assert _loads(fleet) == [first_load]
    assert sweep.state.entry(recipe.key).get("attempts", 0) == 0


#: The 2026-10-24 incident's rotating lead wait: each stays this long.
ROTATION = 900.0


ROTATING = [
    {
        "reason": "receipt-missing",
        "blockers": [
            {
                "code": "receipt-missing",
                "detail": "Waiting for the exact Run/Switch child receipt",
                "operation": {"kind": "run-switch"},
                "severity": "info",
            }
        ],
    },
    {
        "reason": "run-switch.phase-retry",
        "blockers": [
            {
                "code": "run-switch.phase-retry",
                "detail": "admission.capacity_busy",
                "node_ids": ["spk_a"],
                "severity": "warning",
            }
        ],
    },
    {
        "reason": "runtime_preflight.required",
        "blockers": [
            {
                "code": "runtime_preflight.required",
                "detail": "runtime_preflight.required",
                "operation": {"kind": "fleet-profile"},
                "severity": "warning",
            }
        ],
    },
]


def test_a_rotating_wait_on_a_retried_copy_alarms_one_window_after_its_cycle(
    tmp_path: Path, gateway: Gateway, monkeypatch
) -> None:
    # receipt-missing -> run-switch.phase-retry -> runtime_preflight.required ->
    # receipt-missing ..., each copy attempt failing at 20 % and retried from 0.
    # A wait recurring is not movement: once the cycle showed every wait, the
    # Controller alarms one stall window after the last of them first showed.
    recipe = FakeRecipe(
        "rotating",
        content="a" * 64,
        digests=(MODEL,),
        copy_seconds=10 * WINDOW,
        copy_retries=True,
        load_seconds=10 * WINDOW,
    )
    sweep, fleet, clock = make_sweep(
        tmp_path,
        [recipe],
        [FakeModel(MODEL)],
        gateway=gateway,
        timeouts=_timeouts(),
        held_stall_seconds=ALARM_ENDS,
    )
    original = fleet._app_doc

    def rotating(app):
        document = original(app)
        if document["state"] == LifecycleState.RUNNING:
            turn = int((clock.now() - app["created"]) // ROTATION) % len(ROTATING)
            document["wait"] = deepcopy(ROTATING[turn])
        return document

    monkeypatch.setattr(fleet, "_app_doc", rotating)
    alarm = StallAlarm(fleet).install(monkeypatch)
    sweep.preflight()
    _until(sweep, clock, lambda: _expired(tmp_path, recipe.key))
    first_load = _loads(fleet)[0]
    cycle = first_load + 2 * ROTATION  # the third wait first shows
    assert cycle > first_load + 2 * WINDOW  # after the copy's last new high
    poll = sweep.cfg.poll_seconds
    (evidence,) = _expired(tmp_path, recipe.key)
    since = _alarm_since(evidence)
    assert cycle - poll <= since <= cycle + 2 * poll
    assert alarm.alarmed[0][0] - since > PROGRESS_STALL_WINDOW
    # Held until then; the alarm follows the wait the load shows at that moment.
    assert _loads(fleet) == [first_load]
    turn = int((alarm.alarmed[0][0] - first_load) // ROTATION) % len(ROTATING)
    blockers = evidence["wait"]["controller"]["blockers"]
    assert [b["code"] for b in blockers][-2:] == [
        ROTATING[turn]["blockers"][0]["code"],
        STALLED,
    ]
    assert sweep.state.entry(recipe.key).get("attempts", 0) == 0


def test_an_agent_re_execution_mid_copy_stays_held_without_an_alarm(
    tmp_path: Path, gateway: Gateway, monkeypatch
) -> None:
    # Half-way the agent restarts the copy: a new checkpoint key under the same
    # attempt, its bytes from 0 while the child's max-merged bytes stand still for
    # longer than the Controller's stall window. The re-execution's counters start
    # over, so each new byte is movement.
    recipe = FakeRecipe(
        "re-executed",
        content="a" * 64,
        digests=(MODEL,),
        copy_seconds=8 * WINDOW,
        copy_reexecutes=True,
    )
    sweep, fleet, clock = make_sweep(
        tmp_path,
        [recipe],
        [FakeModel(MODEL)],
        gateway=gateway,
        timeouts=_timeouts(),
        held_stall_seconds=ALARM_ENDS,
    )
    shown = _held_by_receipt_wait(fleet, monkeypatch)
    alarm = StallAlarm(fleet).install(monkeypatch)
    sweep.preflight()
    _until(sweep, clock, lambda: recipe.key in sweep.state.slots)
    first_load = _loads(fleet)[0]
    restart = first_load + 4 * WINDOW
    assert 4 * WINDOW > PROGRESS_STALL_WINDOW  # the child bytes stand still that long
    _until(sweep, clock, lambda: clock.now() > restart + 4 * WINDOW - 3 * 10)
    keys = [child["operation"].get("checkpoint", {}).get("key") for child in shown]
    assert {"copy-1", "copy-2"} <= set(keys)
    attempts = [child["operation"]["completed_bytes"] for child in shown]
    assert any(b < a for a, b in pairwise(attempts))
    assert len({child["retry_attempt"] for child in shown}) == 1
    assert not alarm.alarmed
    assert sweep.state.slots[recipe.key]["phase"] == "loading"
    assert not _expired(tmp_path, recipe.key)
    assert _loads(fleet) == [first_load]


@pytest.mark.parametrize("case", ["rising-copy", "deadline"])
def test_a_copy_reaching_new_highs_stays_held_without_an_alarm(
    tmp_path: Path, gateway: Gateway, monkeypatch, case: str
) -> None:
    # The copy keeps reaching new highs past the lane window and past the
    # Controller's stall window; in "deadline" the Controller also declares a
    # dependency deadline it does not act on (no fleet-profile code reads it).
    recipe = FakeRecipe(
        case, content="a" * 64, digests=(MODEL,), copy_seconds=20 * WINDOW
    )
    sweep, fleet, clock = make_sweep(
        tmp_path, [recipe], [FakeModel(MODEL)], gateway=gateway, timeouts=_timeouts()
    )
    wait = RECEIPT_WAIT
    if case == "deadline":
        clock.t = datetime.fromisoformat(DEADLINE_RECORD["recorded_at"]).timestamp()
        wait = DEADLINE_RECORD["controller_document"]["wait"]
    _held_by_receipt_wait(fleet, monkeypatch, wait)
    alarm = StallAlarm(fleet).install(monkeypatch)
    sweep.preflight()
    _until(sweep, clock, lambda: recipe.key in sweep.state.slots)
    first_load = _loads(fleet)[0]
    _until(sweep, clock, lambda: clock.now() > first_load + 6 * WINDOW)
    assert 6 * WINDOW > PROGRESS_STALL_WINDOW
    if case == "deadline":
        assert (
            clock.now()
            > datetime.fromisoformat(wait["dependency_deadline"]).timestamp()
        )
    assert not alarm.alarmed
    assert sweep.state.slots[recipe.key]["phase"] == "loading"
    assert not _expired(tmp_path, recipe.key)
    assert _loads(fleet) == [first_load]
    assert not any(
        c[:2] in (("profile", "cancel"), ("profile", "remove")) for _, c in fleet.calls
    )
    assert sweep.state.entry(recipe.key).get("attempts", 0) == 0


@pytest.mark.parametrize("marks", [True, False], ids=["with-marks", "older-watch"])
def test_a_restart_adopts_a_moving_wait(
    tmp_path: Path, gateway: Gateway, monkeypatch, marks: bool
) -> None:
    big = FakeRecipe(
        "big",
        content="a" * 64,
        digests=(MODEL,),
        copy_seconds=3 * WINDOW,
        load_seconds=60,
    )
    sweep, fleet, clock = make_sweep(
        tmp_path, [big], [FakeModel(MODEL)], gateway=gateway, timeouts=_timeouts()
    )
    _held_by_receipt_wait(fleet, monkeypatch)
    sweep.preflight()
    start = clock.now()
    _until(sweep, clock, lambda: clock.now() > start + 1.5 * WINDOW)
    slot = sweep.state.slots[big.key]
    assert slot["watch"]["wait_marks"]
    assert slot["watch"]["wait_started_at"] > start + WINDOW
    if not marks:  # as a sweep before this rule left it
        slot["watch"].pop("wait_marks")
        sweep.state.data["loads"][slot["request_key"]]["signal"].pop("marks")
    sweep.state.save()
    again, _, _ = make_sweep(
        tmp_path, [big], [FakeModel(MODEL)], fleet=fleet, timeouts=_timeouts()
    )
    again.preflight()
    _until(again, clock, lambda: again.state.status(big.key) == "passed")
    assert not _expired(tmp_path, big.key)


def test_only_a_rising_mark_renews_a_wait() -> None:
    receipt = SweepWait(reason=SweepWaitReason.CONTROLLER_RETRY)
    watch: dict[str, Any] = {}

    def observe(marks, now, wait=receipt, signature=None):
        signal = verdict.Signal((now,) if signature is None else signature, wait, marks)
        return verdict.progress_verdict(signal, watch, window=10, now=now)

    assert observe((1, None), 0) is verdict.Progress.WAITING
    # A changed reason or a changed signature with no rising mark is no progress.
    assert observe((1, None), 5, SweepWait(reason=SweepWaitReason.OBSERVATION))
    assert observe((1, None), 11) is verdict.Progress.WAIT_EXPIRED
    watch.clear()
    assert observe((1, None), 0) is verdict.Progress.WAITING
    for now in (8, 16, 24):  # the bytes keep rising past the window
        assert observe((now, None), now) is verdict.Progress.WAITING
    assert watch["wait_started_at"] == 24
    # Bytes reset by a retry, and back to the old mark: neither renews.
    assert observe((0, None), 28) is verdict.Progress.WAITING
    assert observe((24, None), 30) is verdict.Progress.WAITING
    # A counter that stops being reported keeps its mark and renews nothing.
    assert observe((None, None), 32) is verdict.Progress.WAITING
    assert watch["wait_marks"] == [24, None]
    assert observe((24, None), 35) is verdict.Progress.WAIT_EXPIRED
    # A counter first reported, an own-work pass in between, an unreadable pass.
    watch.clear()
    assert observe((1, None), 0) is verdict.Progress.WAITING
    assert observe((1, 3), 4) is verdict.Progress.WAITING
    verdict.progress_verdict(
        verdict.Signal((9,), None, (1, 3)), watch, window=10, now=6
    )
    verdict.progress_verdict(None, watch, window=10, now=8)
    assert observe((1, 3), 11) is verdict.Progress.WAIT_EXPIRED
    # The route publication wait has no counter: a new run or route state never renews.
    watch.clear()
    publication = SweepWait(reason=SweepWaitReason.ROUTE_PUBLICATION)
    for now, run in ((0, "r1"), (6, "r2"), (11, "r3")):
        progress = observe((), now, publication, (("n1", run, "running", True),))
    assert progress is verdict.Progress.WAIT_EXPIRED
    # An older watch (no marks, or another shape) is adopted: it records, renews nothing.
    for older in ({}, {"wait_marks": [5]}, {"wait_signature": [1]}):
        watch.clear()
        watch.update(older, wait_started_at=0)
        assert observe((7, 7), 5) is verdict.Progress.WAITING
        assert watch["wait_marks"] == [7, 7]
        assert observe((7, 7), 11) is verdict.Progress.WAIT_EXPIRED


# ----------------------------------------------------------------------------
# One reader of a receipt's failure: the sweep's outcome comes from ``spark_sweep/receipt.py``.
#
# Reading only a receipt's lifecycle word (or its failure beside it) is how 383 exhausted
# preparations were re-requested forever. No other module may read ``failure`` off a document.


SWEEP_SOURCE = ROOT / "spark_sweep"


def _reads(tree: ast.AST):
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "get"
            and node.args
            and isinstance(node.args[0], ast.Constant)
            and node.args[0].value == "failure"
        ) or (
            isinstance(node, ast.Subscript)
            and isinstance(node.ctx, ast.Load)  # recording our own signature is no read
            and isinstance(node.slice, ast.Constant)
            and node.slice.value == "failure"
        ):
            yield node.lineno


def test_no_module_reads_a_receipts_failure_but_the_receipt_reader() -> None:
    offenders = [
        f"{path.name}:{line}"
        for path in sorted(SWEEP_SOURCE.glob("*.py"))
        if path.name != "receipt.py"
        for line in _reads(ast.parse(path.read_text()))
    ]
    assert not offenders, offenders

"""Waits: Controller waits and budgets, stalled work, review transport; no wait is silent."""

from __future__ import annotations

import ast
import itertools
import json
import threading
from collections.abc import Sequence
from concurrent.futures import Future
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from uuid import NAMESPACE_URL, uuid5

import pytest
from repo_root import FIXTURES, ROOT
from sweep_fakes import (
    FakeFleet,
    FakeModel,
    FakeRecipe,
    Gateway,
    StallAlarm,
    make_sweep,
)

from spark_sweep import policy, smoke, verdict
from spark_sweep.identity import AcceptedRequest, ControllerWaitHold, content_identity
from spark_sweep.lifecycle import LifecycleState, RecipeStatus, RetestReason
from spark_sweep.policy import TimeoutPolicy
from spark_sweep.recovery import Fingerprint
from spark_sweep.report import build_status
from spark_sweep.state import State
from spark_sweep.sweep_contract import (
    CliObservation,
    CliObservationReply,
    CliObservationStatus,
    ControllerWait,
    ControllerWaitBlocker,
    ControllerWaitOperation,
    InfrastructureIncident,
    SweepWait,
    SweepWaitCode,
    SweepWaitExpiry,
    SweepWaitReason,
)
from spark_sweep.vonkctl import Reply

# ----------------------------------------------------------------------------
# Replay the 2026-10-23 waits at the Controller document/scheduler boundary.


FIXTURE = FIXTURES / "sweep-verdicts/controller-waits-2026-10-23.json"


RECORDS = json.loads(FIXTURE.read_text())


COPY = next(row for row in RECORDS if row["code"] == "copy.stalled")


RECEIPT = RECORDS[0]


OBSERVATION = next(
    row
    for row in RECORDS
    if row["controller_document"]["wait"]["reason"] == "observation-unavailable"
)


#: These tests follow the Controller's own stall alarm, so the sweep's no-progress bound is out of
#: reach; the bound itself is tested in test_sweep_receipts.py.
ALARM_ENDS = 10**9


def controller_document(record, app):
    """A recorded wait as the Controller sends it for one application.

    The recordings keep only the blocker operation's kind; the Controller's
    ``BlockingOperation`` always names its id too: the application's own pending
    child (``reconcile.py``). Each application issues its own children, so a retry
    successor waits behind a new child id, and so does a lost child the Controller
    dispatches again (``child_operation_id``); a record that names an id keeps it.
    """
    document = deepcopy(record["controller_document"])
    document["id"] = app["id"]
    child = app.get("child_operation_id") or str(
        uuid5(NAMESPACE_URL, f"{app['id']}/child")
    )
    for blocker in document["wait"]["blockers"]:
        if "operation" in blocker:
            blocker["operation"].setdefault("id", child)
    return document


#: One Controller operation that two applications both wait behind.
SHARED_OPERATION = "5d7f0b8e-4c1a-4e7b-9a52-0d6c3b1e2f40"


SHARED = deepcopy(COPY)


SHARED["controller_document"]["wait"]["blockers"][0]["operation"]["id"] = (
    SHARED_OPERATION
)


@pytest.mark.parametrize("row", RECORDS, ids=lambda row: row["recorded_at"])
def test_exact_records_preserve_the_declared_wait_and_deadline(row) -> None:
    document = controller_document(row, row["controller_document"])
    signal = verdict.application_signal(document)
    assert signal.wait is not None
    assert signal.wait.reason is SweepWaitReason.CONTROLLER_WAIT
    assert signal.wait.controller is not None
    assert signal.wait.controller.reason == document["wait"]["reason"]
    operation = document["wait"]["blockers"][0]["operation"]
    assert signal.wait.controller.identity == (
        document["wait"]["reason"],
        frozenset({(operation["kind"], operation["id"])}),
    )
    assert document["wait"]["blockers"][0]["detail"] in signal.waiting_on
    now = datetime.fromisoformat(row["recorded_at"]).timestamp()
    watch = {}
    assert (
        verdict.progress_verdict(signal, watch, window=3600, now=now)
        is verdict.Progress.WAITING
    )
    declared = document["wait"].get("dependency_deadline")
    deadline = (
        min(now + 3600, datetime.fromisoformat(declared).timestamp())
        if declared
        else now + 3600
    )
    assert watch["wait_deadline"] == deadline
    # Heartbeats/reasons/restarts cannot silently extend the declared deadline.
    watch = json.loads(json.dumps(watch))
    assert (
        verdict.progress_verdict(signal, watch, window=7200, now=deadline + 1)
        is verdict.Progress.WAIT_EXPIRED
    )
    assert watch["wait_deadline"] == deadline


def test_child_target_copy_is_not_copy_progress() -> None:
    document = deepcopy(COPY["controller_document"])
    assert not policy.distribution(document).copying
    child = document["progress"]["child_progress"]
    child["operation"]["completed_bytes"] = 10
    assert policy.distribution(document, previous_bytes=9).copying
    assert not policy.distribution(document, previous_bytes=10).copying
    child["operation"]["phase"] = "target-copy"
    assert policy.distribution(document, previous_bytes=10).copying


def prepare(tmp_path, monkeypatch, *, second=False, record=COPY):
    # Every record is a bound (admitted) application whose child waits.
    slow = {"digests": ("1" * 64,), "local": "cached", "load_seconds": 10**6}
    recipes = [FakeRecipe("a", content="a" * 64, **slow)]
    if second:
        recipes.append(FakeRecipe("b", content="b" * 64, **slow))
    sweep, fleet, clock = make_sweep(
        tmp_path,
        recipes,
        [FakeModel("1" * 64, local="cached")],
        held_stall_seconds=ALARM_ENDS,
    )
    clock.t = datetime.fromisoformat(record["recorded_at"]).timestamp()
    sweep.preflight()
    sweep.refresh_catalog()
    sweep.queue = list(sweep.recipes)
    sweep.cached_models = sweep._cached_models()
    sweep.schedule(clock.now())
    original = fleet._app_doc

    def held_document(app):
        document = original(app)
        document.update(controller_document(record, app))
        return document

    monkeypatch.setattr(fleet, "_app_doc", held_document)
    sweep.poll_application()
    return sweep, fleet, clock, original


def expire(sweep, clock):
    """Each bound lane is held until the Controller raises its stall alarm on it."""
    slots = list(sweep.state.slots.items())
    for _, slot in slots:
        assert sweep._observe_load(slot, clock.now()) is verdict.Progress.WAITING
    clock.t = max(clock.now(), *(s["watch"]["wait_deadline"] + 1 for _, s in slots))
    for key, slot in slots:
        # The local window alone never releases a receipt the Controller still works.
        sweep._advance_loading(key, slot, clock.now())
        assert slot["phase"] == "loading"
        sweep.state.data["loads"][slot["request_key"]]["stalled"] = verdict.STALLED_CODE
        sweep._advance_loading(key, slot, clock.now())
        if slot["phase"] == "loading":
            # The stall alarm starts its own budget (the Controller's deadline may cap it).
            clock.t = slot["stall_watch"]["wait_deadline"] + 1
            sweep._advance_loading(key, slot, clock.now())
        assert slot["phase"] == "finished"
    sweep.enqueue_finished_cleanup()


def test_exact_copy_record_waits_in_the_loading_consumer(tmp_path, monkeypatch) -> None:
    sweep, _, clock, _ = prepare(tmp_path, monkeypatch)
    slot = next(iter(sweep.state.slots.values()))
    assert sweep._observe_load(slot, clock.now()) is verdict.Progress.WAITING
    clock.sleep(603)
    sweep._advance_loading("vonk-forge/a", slot, clock.now())
    assert slot["phase"] == "loading"
    assert not slot["copying"]
    assert sweep.state.entry("vonk-forge/a").get("attempts", 0) == 0
    assert "observation-unavailable" in slot["watch"]["waiting_on"]


def test_declared_wait_wins_even_over_a_real_copy_phase(tmp_path, monkeypatch) -> None:
    record = deepcopy(COPY)
    record["controller_document"]["progress"]["child_progress"]["operation"][
        "phase"
    ] = "target-copy"
    sweep, _, clock, _ = prepare(tmp_path, monkeypatch, record=record)
    slot = next(iter(sweep.state.slots.values()))
    assert sweep._observe_load(slot, clock.now()) is verdict.Progress.WAITING
    clock.sleep(603)
    assert sweep._observe_load(slot, clock.now()) is verdict.Progress.WAITING


@pytest.mark.parametrize("record", [COPY, OBSERVATION, RECEIPT])
def test_expired_wait_reobserves_original_receipt_without_identical_loads(
    tmp_path, monkeypatch, record
) -> None:
    sweep, fleet, clock, original = prepare(tmp_path, monkeypatch, record=record)
    expire(sweep, clock)
    before = sum(c[:3] == ("profile", "load", "--yes") for _, c in fleet.calls)
    # Persistence and repeated deadline expiry do not create a retry loop.
    sweep.state.save()
    sweep.state = State.load(tmp_path / "state.json", clock.now)
    for _ in range(4):
        clock.sleep(sweep.cfg.defer_delay + 1)
        sweep.schedule(clock.now())
    assert sum(c[:3] == ("profile", "load", "--yes") for _, c in fleet.calls) == before
    entry = sweep.state.entry("vonk-forge/a")
    assert entry.get("attempts", 0) == 0
    assert (
        entry["wait_deferral"]["wait"]["controller"]["reason"]
        == record["controller_document"]["wait"]["reason"]
    )
    hold = ControllerWaitHold.model_validate(entry["controller_wait"])
    assert hold.next_check > clock.now()
    assert build_status(sweep)["controller_waits"]
    # Fault recovery changes observed behaviour, then permits canonical re-planning
    # after the wait stays absent for a full poll window.
    monkeypatch.setattr(fleet, "_app_doc", original)
    clock.sleep(sweep.cfg.defer_delay + 1)
    sweep._refresh_controller_waits(clock.now())
    assert sweep.controller_wait_holds()
    clock.sleep(sweep.cfg.defer_delay + 1)
    sweep._refresh_controller_waits(clock.now())
    assert not sweep.controller_wait_holds()


def test_shared_wait_is_a_platform_issue_by_content_not_a_retry_count(
    tmp_path, monkeypatch
) -> None:
    sweep, fleet, clock, original = prepare(
        tmp_path, monkeypatch, second=True, record=SHARED
    )
    # Expire both lanes against the same typed platform dependency.
    expire(sweep, clock)
    assert sweep.controller_wait_issue() is not None
    assert "recipe.run-switch.v2" in sweep.controller_wait_issue()
    assert not sweep.ready_candidates()
    assert all(e.get("attempts", 0) == 0 for e in sweep.state.recipes.values())
    # Repeated observations of one content identity alone are not shared evidence.
    holds = sweep.controller_wait_holds()
    same = holds["vonk-forge/b"].model_copy(
        update={"identity": holds["vonk-forge/a"].identity}
    )
    sweep.state.entry("vonk-forge/b")["controller_wait"] = same.model_dump(mode="json")
    assert sweep.controller_wait_issue() is None
    sweep.state.entry("vonk-forge/b")["controller_wait"] = holds[
        "vonk-forge/b"
    ].model_dump(mode="json")
    # One original receipt genuinely resumes (absent for a full poll window): both converge away.
    monkeypatch.setattr(fleet, "_app_doc", original)
    clock.sleep(sweep.cfg.defer_delay + 1)
    sweep._refresh_controller_waits(clock.now())
    assert sweep.controller_wait_holds()
    clock.sleep(sweep.cfg.defer_delay + 1)
    sweep._refresh_controller_waits(clock.now())
    assert not sweep.controller_wait_holds()


def test_ended_shared_receipts_release_the_incident_and_replan(
    tmp_path, monkeypatch
) -> None:
    sweep, fleet, clock, _ = prepare(tmp_path, monkeypatch, second=True, record=SHARED)
    expire(sweep, clock)
    assert sweep.controller_wait_issue() is not None
    holds = sweep.controller_wait_holds()
    a, b = (holds[f"vonk-forge/{slug}"].application_id for slug in "ab")
    assert a != b
    # A's receipt is superseded by B's load (another recipe's request: not
    # followed); B's is cancelled with no successor. Ended receipts never resume,
    # so they can neither prove the incident nor hold their recipes for ever.
    ended = {
        a: {"id": a, "state": LifecycleState.SUPERSEDED, "superseded_by": b},
        b: {"id": b, "state": LifecycleState.CANCELLED, "superseded_by": None},
    }
    monkeypatch.setattr(fleet, "_app_doc", lambda app: ended[app["id"]])
    clock.sleep(sweep.cfg.defer_delay + 1)
    sweep._refresh_controller_waits(clock.now())
    assert sweep.controller_wait_issue() is None
    holds = sweep.controller_wait_holds()
    assert holds["vonk-forge/a"].application_id == a
    for hold in holds.values():
        assert not hold.live
        assert hold.not_before is not None
        assert hold.not_before > clock.now()
    assert not sweep.ready_candidates()
    clock.t = max(hold.not_before or 0.0 for hold in holds.values())
    assert {r.key for r in sweep.ready_candidates()} == set(holds)
    assert all(e.get("attempts", 0) == 0 for e in sweep.state.recipes.values())


def test_a_persisted_ended_hold_is_planned_at_its_time_after_restart(
    tmp_path, monkeypatch
) -> None:
    sweep, fleet, clock, _ = prepare(tmp_path, monkeypatch)
    expire(sweep, clock)
    monkeypatch.setattr(
        fleet,
        "_app_doc",
        lambda app: {"id": app["id"], "state": LifecycleState.CANCELLED},
    )
    clock.sleep(sweep.cfg.defer_delay + 1)
    sweep._refresh_controller_waits(clock.now())
    hold = sweep.controller_wait_holds()["vonk-forge/a"]
    assert not hold.live
    assert hold.not_before is not None
    not_before = hold.not_before
    assert not_before > clock.now()
    # A restart reloads the ended hold: it is planned at its time, not at once.
    sweep.state.save()
    sweep.state = State.load(tmp_path / "state.json", clock.now)
    probes = len(fleet.calls)
    clock.sleep(1)
    sweep._refresh_controller_waits(clock.now())
    assert not any("--load" in c for _, c in fleet.calls[probes:])
    hold = sweep.controller_wait_holds()["vonk-forge/a"]
    assert not hold.live
    assert hold.not_before == not_before
    assert not sweep.ready_candidates()
    clock.t = not_before
    assert [r.key for r in sweep.ready_candidates()] == ["vonk-forge/a"]


def test_hold_follows_a_successor_and_replans_once_nothing_waits(
    tmp_path, monkeypatch
) -> None:
    sweep, fleet, clock, _ = prepare(tmp_path, monkeypatch)
    expire(sweep, clock)
    held = fleet._app_doc
    (first,) = fleet.apps
    successor = "8cb1d3a7-0000-4000-8000-0000000000b1"
    fleet.apps[successor] = dict(fleet.apps[first], id=successor)
    ended: dict[str, tuple[LifecycleState, str | None]] = {
        first: (LifecycleState.SUPERSEDED, successor)
    }

    def document(app):
        if app["id"] not in ended:
            document = held(app)
            if app["id"] == successor:  # a continuation has its own child operation
                for blocker in document["wait"]["blockers"]:
                    if blocker.get("operation"):
                        blocker["operation"] = {**blocker["operation"], "id": successor}
            return document
        state, by = ended[app["id"]]
        return {"id": app["id"], "state": state, "superseded_by": by}

    monkeypatch.setattr(fleet, "_app_doc", document)
    clock.sleep(sweep.cfg.defer_delay + 1)
    sweep._refresh_controller_waits(clock.now())
    # The Controller continued the receipt: the successor carries the same wait.
    assert sweep.controller_wait_holds()["vonk-forge/a"].application_id == successor
    clock.sleep(sweep.cfg.defer_delay + 1)
    sweep._refresh_controller_waits(clock.now())
    assert sweep.controller_wait_holds()["vonk-forge/a"].application_id == successor
    assert not sweep.ready_candidates()
    # Ended without a successor (a newer save, a cancel): nothing waits any more.
    ended[successor] = (LifecycleState.CANCELLED, None)
    clock.sleep(sweep.cfg.defer_delay + 1)
    sweep._refresh_controller_waits(clock.now())
    hold = sweep.controller_wait_holds()["vonk-forge/a"]
    assert not hold.live
    assert hold.not_before is not None
    assert hold.not_before >= clock.now() + sweep.cfg.defer_delay
    assert sweep.controller_wait_issue() is None
    # Planned again at its named time, not straight back into the same wait.
    assert not sweep.ready_candidates()
    clock.t = hold.not_before
    assert [r.key for r in sweep.ready_candidates()] == ["vonk-forge/a"]
    assert sweep.state.entry("vonk-forge/a").get("attempts", 0) == 0


def test_an_absent_receipt_replans_and_a_failed_read_probes_again(
    tmp_path, monkeypatch
) -> None:
    sweep, fleet, clock, _ = prepare(tmp_path, monkeypatch)
    expire(sweep, clock)
    (first,) = fleet.apps
    answer: tuple[int, object] = (1, None)  # a transient read failure first
    monkeypatch.setattr(fleet, "_app_progress", lambda data, args: answer)
    for _ in range(3):
        clock.sleep(sweep.cfg.defer_delay + 1)
        sweep._refresh_controller_waits(clock.now())
        hold = sweep.controller_wait_holds()["vonk-forge/a"]
        # Unknown is no ending: the receipt stays live and is observed again.
        assert hold.live
        assert hold.next_check > clock.now()
    # The Controller's definite answer: the application no longer exists.
    answer = fleet._error("controller.not_found", "no application")
    clock.sleep(sweep.cfg.defer_delay + 1)
    sweep._refresh_controller_waits(clock.now())
    hold = sweep.controller_wait_holds()["vonk-forge/a"]
    assert hold.application_id == first
    assert not hold.live
    assert hold.not_before is not None
    assert "is absent at the Controller" in str(sweep.state.data["events"])
    assert not sweep.ready_candidates()
    clock.t = hold.not_before
    assert [r.key for r in sweep.ready_candidates()] == ["vonk-forge/a"]


def test_latest_content_gets_a_new_review(tmp_path, monkeypatch) -> None:
    sweep, _, clock, _ = prepare(tmp_path, monkeypatch)
    expire(sweep, clock)
    recipe = sweep.recipes["vonk-forge/a"]
    sweep.recipes[recipe.key] = replace(recipe, content_sha256="d" * 64)
    sweep._refresh_controller_waits(clock.now())
    assert not sweep.controller_wait_holds()
    assert content_identity(sweep.recipes[recipe.key]) != content_identity(recipe)


def test_same_reason_with_different_operation_kind_is_not_shared(
    tmp_path, monkeypatch
) -> None:
    sweep, _, clock, _ = prepare(tmp_path, monkeypatch, second=True)
    expire(sweep, clock)
    hold = sweep.controller_wait_holds()["vonk-forge/b"]
    assert hold.wait.controller is not None
    operation = hold.wait.controller.blockers[0].operation
    assert operation is not None
    operation.kind = "another-operation"
    sweep.state.entry("vonk-forge/b")["controller_wait"] = hold.model_dump(mode="json")
    assert sweep.controller_wait_issue() is None


def test_unavailable_receipt_keeps_a_visible_next_observation(
    tmp_path, monkeypatch
) -> None:

    sweep, _, clock, _ = prepare(tmp_path, monkeypatch)
    expire(sweep, clock)
    monkeypatch.setattr(sweep.vk, "run", lambda *a, **kw: Reply((), 1, None, "offline"))
    clock.sleep(sweep.cfg.defer_delay + 1)
    sweep._refresh_controller_waits(clock.now())
    holds = sweep.controller_wait_holds()
    assert holds["vonk-forge/a"].next_check > clock.now()
    assert not sweep.ready_candidates()


def test_observed_platform_content_change_replans_without_counting_attempts(
    tmp_path, monkeypatch
) -> None:

    sweep, _, clock, _ = prepare(tmp_path, monkeypatch)
    before = Fingerprint("worker", "a" * 40, "c" * 64)
    after = Fingerprint("worker", "b" * 40, "c" * 64)
    monkeypatch.setattr(sweep, "_component_observations", lambda: {"worker": before})
    for load in sweep.state.data["loads"].values():
        load.pop("wait_platform", None)
    sweep.poll_application()
    # The original observation ages out while the dependency is still waiting.
    monkeypatch.setattr(sweep, "_component_observations", lambda: {"worker": None})
    expire(sweep, clock)
    assert sweep.controller_wait_holds()["vonk-forge/a"].platform["worker"] == before
    sweep._refresh_controller_waits(clock.now())
    assert (
        sweep.controller_wait_holds()
    )  # unavailable provenance is not changed content
    monkeypatch.setattr(sweep, "_component_observations", lambda: {"worker": after})
    sweep._refresh_controller_waits(clock.now())
    assert not sweep.controller_wait_holds()
    assert sweep.state.entry("vonk-forge/a").get("attempts", 0) == 0


def test_stalled_alarm_cannot_replace_a_declared_dependency(
    tmp_path, monkeypatch
) -> None:
    sweep, _, clock, _ = prepare(tmp_path, monkeypatch)
    slot = sweep.state.slots["vonk-forge/a"]
    load = sweep.state.data["loads"][slot["request_key"]]
    load["stalled"] = verdict.STALLED_CODE
    sweep._advance_loading("vonk-forge/a", slot, clock.now())
    watch = slot["stall_watch"]
    assert watch["wait"]["controller"]["reason"] == "observation-unavailable"
    clock.t = watch["wait_deadline"] + 1
    sweep._advance_loading("vonk-forge/a", slot, clock.now())
    assert sweep.controller_wait_holds()
    assert sweep.state.entry("vonk-forge/a").get("attempts", 0) == 0


def test_stall_alarm_observes_from_when_it_was_seen_not_from_the_lane_start(
    tmp_path, monkeypatch
) -> None:
    sweep, _, clock, _ = prepare(tmp_path, monkeypatch)
    slot = sweep.state.slots["vonk-forge/a"]
    load = sweep.state.data["loads"][slot["request_key"]]
    sweep.documents[slot["request_key"]] = {
        "progress": {"child_progress": {"phase": "start"}}
    }
    load["signal"]["wait"]["controller"].pop("dependency_deadline", None)
    clock.t = slot["started_at"] + 10 * (slot["deadline"] - slot["started_at"])
    load["stalled"] = verdict.STALLED_CODE
    sweep._advance_loading("vonk-forge/a", slot, clock.now())
    assert (
        slot["phase"] == "loading"
    )  # long after the lane's start, the wait is not spent
    assert slot["stall_watch"]["wait_deadline"] > clock.now()
    assert sweep.state.entry("vonk-forge/a").get("attempts", 0) == 0


def test_a_returning_stall_alarm_does_not_renew_its_budget(
    tmp_path, monkeypatch
) -> None:
    sweep, _, clock, _ = prepare(tmp_path, monkeypatch)
    slot = sweep.state.slots["vonk-forge/a"]
    load = sweep.state.data["loads"][slot["request_key"]]
    sweep.documents[slot["request_key"]] = {
        "progress": {"child_progress": {"phase": "start"}}
    }
    load["signal"]["wait"]["controller"].pop("dependency_deadline", None)
    load["stalled"] = verdict.STALLED_CODE
    sweep._advance_loading("vonk-forge/a", slot, clock.now())
    first = slot["stall_watch"]["wait_deadline"]
    del load["stalled"]  # the alarm clears with nothing moving ...
    sweep._advance_loading("vonk-forge/a", slot, clock.now())
    clock.t = first + 1
    load["stalled"] = verdict.STALLED_CODE  # ... and returns after the budget is spent
    sweep._advance_loading("vonk-forge/a", slot, clock.now())
    assert slot["stall_watch"]["wait_deadline"] == first
    assert slot["phase"] == "finished"


def test_a_stall_budget_ends_when_marks_rise(tmp_path, monkeypatch) -> None:
    sweep, _, clock, _ = prepare(tmp_path, monkeypatch)
    slot = sweep.state.slots["vonk-forge/a"]
    load = sweep.state.data["loads"][slot["request_key"]]
    sweep.documents[slot["request_key"]] = {
        "progress": {"child_progress": {"phase": "start"}}
    }
    load["signal"]["wait"]["controller"].pop("dependency_deadline", None)
    load["signal"]["marks"] = [100, 1]
    sweep._advance_loading("vonk-forge/a", slot, clock.now())
    load["stalled"] = verdict.STALLED_CODE
    sweep._advance_loading("vonk-forge/a", slot, clock.now())
    first = slot["stall_watch"]["wait_deadline"]
    del load["stalled"]
    clock.t = first + 100  # past the old budget, while bytes keep rising
    load["signal"]["marks"] = [200, 2]
    sweep._advance_loading("vonk-forge/a", slot, clock.now())
    assert "stall_watch" not in slot
    load["stalled"] = verdict.STALLED_CODE  # a second alarm gets its own budget
    sweep._advance_loading("vonk-forge/a", slot, clock.now())
    assert slot["phase"] == "loading"


def test_a_dependency_wait_on_a_running_load_still_counts_as_waited(
    tmp_path, monkeypatch
) -> None:
    sweep, _, clock, _ = prepare(tmp_path, monkeypatch)
    slot = sweep.state.slots["vonk-forge/a"]
    load = sweep.state.data["loads"][slot["request_key"]]
    load["signal"]["wait"] = SweepWait(
        reason=SweepWaitReason.CONTROLLER_WAIT,
        controller=ControllerWait(reason="dependency-pending"),
    ).model_dump(mode="json")
    load["state"] = LifecycleState.RUNNING
    slot["last_tick"] = clock.now()
    clock.sleep(60)
    sweep._observe_load(slot, clock.now())
    assert slot["waited_seconds"] == 60


def test_route_publication_wait_starts_at_first_sight_after_a_long_load(
    tmp_path, monkeypatch
) -> None:
    sweep, _, clock, _ = prepare(tmp_path, monkeypatch)
    slot = sweep.state.slots["vonk-forge/a"]
    clock.t = slot["started_at"] + 10 * (slot["deadline"] - slot["started_at"])
    found = SimpleNamespace(
        alias=slot["alias"],
        node_id=slot["node_ids"][0],
        run_id="r1",
        run_state="running",
        healthy=True,
        route_state="pending",
    )
    sweep.fleet = SimpleNamespace(presences=[found])
    assert sweep._observe_readiness(slot, clock.now()) is verdict.Progress.WAITING


def test_unscoped_wait_does_not_hold_alternative_placement(
    tmp_path, monkeypatch
) -> None:
    record = deepcopy(COPY)
    del record["controller_document"]["wait"]["blockers"][0]["operation"]
    sweep, _, clock, _ = prepare(tmp_path, monkeypatch, record=record)
    expire(sweep, clock)
    assert not sweep.controller_wait_holds()
    assert sweep.state.entry("vonk-forge/a").get("attempts", 0) == 0


def test_operation_identity_does_not_depend_on_blocker_code_spelling() -> None:
    document = controller_document(SHARED, {"id": "app"})
    document["wait"]["reason"] = "dependency-pending"
    signal = verdict.application_signal(document)
    assert signal.wait is not None
    assert signal.wait.controller is not None
    assert signal.wait.controller.identity == (
        "dependency-pending",
        frozenset({("recipe.run-switch.v2", SHARED_OPERATION)}),
    )


def test_every_operation_field_separates_wait_identity() -> None:
    # Guard: a correlating identity that drops an operation field (as it once
    # dropped the id) makes unrelated waits look like one shared dependency.
    signal = verdict.application_signal(controller_document(SHARED, {"id": "app"}))
    assert signal.wait is not None
    assert signal.wait.controller is not None
    wait = signal.wait.controller
    for name in ControllerWaitOperation.model_fields:
        other = wait.model_copy(deep=True)
        operation = other.blockers[0].operation
        assert operation is not None
        setattr(operation, name, "another")
        assert other.identity != wait.identity, name


def test_publication_alone_does_not_release_unknown_image_wait(
    tmp_path, monkeypatch
) -> None:
    sweep, _, clock, _ = prepare(tmp_path, monkeypatch)
    recipe = sweep.recipes["vonk-forge/a"]
    unknown = replace(recipe, runtime_image=None, library_commit="publication-a")
    sweep.recipes[recipe.key] = unknown
    slot = sweep.state.slots[recipe.key]
    accepted = AcceptedRequest.read(slot)
    assert accepted is not None
    slot["accepted_content"] = accepted.model_copy(
        update={"recipe": unknown}
    ).model_dump(mode="json")
    expire(sweep, clock)
    sweep.recipes[recipe.key] = replace(unknown, library_commit="publication-b")
    sweep._refresh_controller_waits(clock.now())
    assert sweep.controller_wait_holds()
    assert not sweep.ready_candidates()


def waits_behind_applications(tmp_path, monkeypatch, record, *, free=True):
    """Through tick(): a and b wait until the Controller alarms; c (``free``) is free.

    The Controller's stall alarm (``StallAlarm``, vonk-forge #1899) ends each hold one
    stall window after the wait last moved; the local window alone never does.
    """
    slow = {"digests": ("1" * 64,), "local": "cached", "load_seconds": 10**6}
    recipes = [FakeRecipe(slug, content=slug * 64, **slow) for slug in "ab"]
    if free:
        recipes.append(
            FakeRecipe("c", content="c" * 64, digests=("1" * 64,), local="cached")
        )
    sweep, fleet, clock = make_sweep(
        tmp_path, recipes, [FakeModel("1" * 64, local="cached")]
    )
    clock.t = datetime.fromisoformat(record["recorded_at"]).timestamp()
    original = fleet._app_doc
    resumed: set[str] = set()

    def observed(app):
        document = original(app)
        held = {row["alias"] for row in app.get("assign", [])} & {"a", "b"}
        live = app["state"] in (LifecycleState.QUEUED, LifecycleState.RUNNING)
        if held and live and app["id"] not in resumed:
            document.update(controller_document(record, app))
        return document

    monkeypatch.setattr(fleet, "_app_doc", observed)
    StallAlarm(fleet).install(monkeypatch)
    for _ in range(1000):
        sweep.tick()
        if set(sweep.controller_wait_holds()) == {"vonk-forge/a", "vonk-forge/b"}:
            return sweep, fleet, clock, resumed
        clock.sleep(sweep.cfg.poll_seconds)
    raise AssertionError("the waits never expired into Controller wait holds")


def places(sweep, clock, key) -> bool:
    for _ in range(100):
        sweep.tick()
        if key in sweep.state.slots:
            return True
        clock.sleep(sweep.cfg.poll_seconds)
    return False


def test_unrelated_waits_with_one_reason_do_not_pause_placement(
    tmp_path, monkeypatch
) -> None:
    # 2026-10-24: two unrelated loads, each behind its own Run/Switch child.
    sweep, _, clock, _ = waits_behind_applications(tmp_path, monkeypatch, RECEIPT)
    holds = sweep.controller_wait_holds()
    assert holds["vonk-forge/a"].wait.description == (
        holds["vonk-forge/b"].wait.description
    )
    assert sweep.controller_wait_issue() is None
    assert places(sweep, clock, "vonk-forge/c")


def test_one_shared_dependency_is_reported_and_holds_only_its_recipes(
    tmp_path, monkeypatch
) -> None:
    shared = deepcopy(RECEIPT)
    shared["controller_document"]["wait"]["blockers"][0]["operation"]["id"] = (
        SHARED_OPERATION
    )
    sweep, _, clock, _ = waits_behind_applications(tmp_path, monkeypatch, shared)
    assert sweep.controller_wait_issue() is not None
    assert places(sweep, clock, "vonk-forge/c")
    assert {"vonk-forge/a", "vonk-forge/b"} <= set(sweep.controller_wait_holds())
    issue = sweep.controller_wait_issue()
    assert issue is not None
    assert SHARED_OPERATION in issue


def test_one_receipt_resuming_releases_only_its_own_dependency(
    tmp_path, monkeypatch
) -> None:
    sweep, _, clock, resumed = waits_behind_applications(
        tmp_path, monkeypatch, RECEIPT, free=False
    )
    holds = sweep.controller_wait_holds()
    resumed.add(holds["vonk-forge/a"].application_id)
    clock.sleep(sweep.cfg.defer_delay + 1)
    sweep.tick()
    assert "vonk-forge/a" in sweep.controller_wait_holds()
    clock.sleep(sweep.cfg.defer_delay + 1)
    sweep.tick()
    holds = sweep.controller_wait_holds()
    assert "vonk-forge/a" not in holds
    assert "vonk-forge/b" in holds


def test_a_flapping_wait_keeps_the_controller_wait_hold(tmp_path, monkeypatch) -> None:
    """A transient wait-free poll keeps the hold until absent for a full poll window."""
    sweep, _, clock, resumed = waits_behind_applications(
        tmp_path, monkeypatch, RECEIPT, free=False
    )
    app_id = sweep.controller_wait_holds()["vonk-forge/a"].application_id
    # Poll 1: wait disappears transiently -> hold stays, absence timer starts.
    resumed.add(app_id)
    clock.sleep(sweep.cfg.defer_delay + 1)
    sweep._refresh_controller_waits(clock.now())
    hold = sweep.controller_wait_holds()["vonk-forge/a"]
    assert hold.wait_absent_since is not None
    # Poll 2: wait flaps back -> hold stays, absence timer clears.
    resumed.discard(app_id)
    clock.sleep(sweep.cfg.defer_delay + 1)
    sweep._refresh_controller_waits(clock.now())
    hold = sweep.controller_wait_holds()["vonk-forge/a"]
    assert hold.wait_absent_since is None
    # Poll 3: wait disappears again -> must wait a fresh full poll window.
    resumed.add(app_id)
    clock.sleep(sweep.cfg.defer_delay + 1)
    sweep._refresh_controller_waits(clock.now())
    assert "vonk-forge/a" in sweep.controller_wait_holds()
    # Poll 4: absent for a full poll window -> released.
    clock.sleep(sweep.cfg.defer_delay + 1)
    sweep._refresh_controller_waits(clock.now())
    assert "vonk-forge/a" not in sweep.controller_wait_holds()


def test_succeeded_receipt_releases_controller_wait_hold_immediately(
    tmp_path, monkeypatch
) -> None:
    sweep, fleet, clock, _ = waits_behind_applications(
        tmp_path, monkeypatch, RECEIPT, free=False
    )
    app_id = sweep.controller_wait_holds()["vonk-forge/a"].application_id
    fleet.apps[app_id]["state"] = LifecycleState.SUCCEEDED
    clock.sleep(sweep.cfg.defer_delay + 1)
    sweep._refresh_controller_waits(clock.now())
    assert "vonk-forge/a" not in sweep.controller_wait_holds()


def waited_on(sweep, key) -> set[str]:
    hold = sweep.controller_wait_holds()[key]
    assert hold.wait.controller is not None
    identity = hold.wait.controller.identity
    assert identity is not None
    return {operation for _, operation in identity[1]}


def test_a_child_dispatched_again_keeps_the_hold(tmp_path, monkeypatch) -> None:
    # The Controller dispatches a lost child again under a new operation id
    # (switch_observation.py): the same application waits on, so nothing re-plans
    # and no identical intent supersedes it.
    sweep, fleet, clock, _ = waits_behind_applications(
        tmp_path, monkeypatch, RECEIPT, free=False
    )
    application = sweep.controller_wait_holds()["vonk-forge/a"].application_id
    child = str(uuid5(NAMESPACE_URL, f"{application}/dispatched-again"))
    assert child not in waited_on(sweep, "vonk-forge/a")
    fleet.apps[application]["child_operation_id"] = child
    assert not places(sweep, clock, "vonk-forge/a")
    # The hold now names the operation waited on, for matching across recipes.
    assert waited_on(sweep, "vonk-forge/a") == {child}
    assert sweep.state.entry("vonk-forge/a").get("attempts", 0) == 0


def test_a_retry_successor_with_new_children_keeps_the_hold(
    tmp_path, monkeypatch
) -> None:
    # A Controller retry builds its successor's children from scratch
    # (queue_application.py), so the successor waits behind a new child id.
    sweep, fleet, clock, _ = waits_behind_applications(
        tmp_path, monkeypatch, RECEIPT, free=False
    )
    before = waited_on(sweep, "vonk-forge/a")
    first = fleet.apps[sweep.controller_wait_holds()["vonk-forge/a"].application_id]
    fleet._supersede(first, "retry")
    successor = verdict.application_signal(
        fleet._app_doc(fleet.apps[first["superseded_by"]])
    )
    assert successor.wait is not None
    assert successor.wait.controller is not None
    identity = successor.wait.controller.identity
    assert identity is not None
    assert not {op for _, op in identity[1]} & before
    assert not places(sweep, clock, "vonk-forge/a")
    assert "vonk-forge/a" in sweep.controller_wait_holds()
    assert sweep.state.entry("vonk-forge/a").get("attempts", 0) == 0


def test_hold_saved_without_operation_ids_adopts_them_on_its_next_observation(
    tmp_path, monkeypatch
) -> None:
    # State written before the sweep read operation ids survives the upgrade.
    sweep, _, clock, resumed = waits_behind_applications(
        tmp_path, monkeypatch, RECEIPT, free=False
    )
    for entry in sweep.state.recipes.values():
        hold = entry.get("controller_wait")
        for blocker in hold["wait"]["controller"]["blockers"] if hold else []:
            if blocker.get("operation"):  # the stall alarm names no operation
                blocker["operation"].pop("id")
    sweep.state.save()
    sweep.state = State.load(tmp_path / "state.json", clock.now)
    assert sweep.controller_wait_issue() is None
    # The applications still wait for the same reason: the upgrade keeps their
    # holds (re-placing would supersede the Controller's own receipt) and the
    # next observation names the operations they wait on.
    assert not places(sweep, clock, "vonk-forge/a")
    assert waited_on(sweep, "vonk-forge/a") != waited_on(sweep, "vonk-forge/b")
    assert sweep.controller_wait_issue() is None
    # Once the wait goes away the hold releases and a fresh request is admitted.
    resumed.add(sweep.controller_wait_holds()["vonk-forge/a"].application_id)
    clock.sleep(sweep.cfg.defer_delay + 1)
    assert places(sweep, clock, "vonk-forge/a")
    assert "vonk-forge/b" in sweep.controller_wait_holds()
    for key in ("vonk-forge/a", "vonk-forge/b"):
        assert sweep.state.entry(key).get("attempts", 0) == 0


@pytest.mark.parametrize("flip", ["build_key", "image_digest"])
def test_a_hold_survives_a_build_key_flip_of_the_same_image(
    tmp_path, monkeypatch, flip
) -> None:
    sweep, _, clock, _ = prepare(tmp_path, monkeypatch)
    expire(sweep, clock)
    hold = sweep.controller_wait_holds()["vonk-forge/a"]
    image = hold.identity.runtime_image
    assert image is not None
    # The hold was recorded before the catalog moved: the D3 migration republishes
    # the same image digest under a new build key; a rebuild names a new digest.
    value = "f" * 64 if flip == "build_key" else "sha256:" + "f" * 64
    recorded = hold.identity.model_copy(
        update={"runtime_image": image.model_copy(update={flip: value})}
    )
    sweep.state.entry("vonk-forge/a")["controller_wait"] = hold.model_copy(
        update={"identity": recorded}
    ).model_dump(mode="json")
    same_image = flip == "build_key"
    if same_image:  # the live receipt is re-observed, never replaced by a new load
        assert "vonk-forge/a" not in {r.key for r in sweep.ready_candidates()}
    sweep._refresh_controller_waits(clock.now())
    assert ("vonk-forge/a" in sweep.controller_wait_holds()) == same_image


# ----------------------------------------------------------------------------
# All wait reasons share a finite deadline and evidence-bearing lane release.


# Who may write a wait: bounded_wait writes all of it; only progress_verdict renews a
# wait's window (forward movement), so only it may also move the start or drop the deadline.
WAIT_WRITERS = {
    "waiting_on": {"bounded_wait"},
    "wait_started_at": {"bounded_wait", "progress_verdict"},
    "wait_deadline": {"bounded_wait", "progress_verdict"},
}


def _key(node: ast.AST) -> str | None:
    return (
        node.value
        if isinstance(node, ast.Constant) and node.value in WAIT_WRITERS
        else None
    )


def _written_keys(node: ast.AST) -> set[str]:
    """The wait keys a node sets; dropping a start or deadline renews it too."""
    targets = (
        node.targets
        if isinstance(node, (ast.Assign, ast.Delete))
        else [node.target]
        if isinstance(node, (ast.AnnAssign, ast.AugAssign))
        else []
    )
    keys = {
        key
        for t in targets
        if isinstance(t, ast.Subscript) and (key := _key(t.slice)) is not None
    }
    if isinstance(node, ast.Delete):
        keys.discard("waiting_on")  # clearing what a wait names is no renewal
    if isinstance(node, ast.Call):
        keys |= {k.arg for k in node.keywords if k.arg in WAIT_WRITERS}
        method = node.func.attr if isinstance(node.func, ast.Attribute) else None
        if method in {"update", "setdefault", "pop"}:
            keys |= {
                key
                for arg in node.args
                for n in ast.walk(arg)
                if (key := _key(n)) is not None
                and (method != "pop" or key != "waiting_on")
            }
    if isinstance(node, ast.Dict):
        keys |= {
            key
            for k, v in zip(node.keys, node.values, strict=False)
            if k is not None
            and (key := _key(k)) is not None
            and (key != "waiting_on" or isinstance(v, (ast.Constant, ast.JoinedStr)))
        }
    if (
        isinstance(node, ast.Attribute)
        and node.attr == "waiting_on"
        and isinstance(node.ctx, ast.Store)
    ):
        keys.add("waiting_on")
    return keys


def wait_bypasses(source: str, *, primitive: bool = False) -> list[int]:
    bad = []
    for function in ast.walk(ast.parse(source)):
        if not isinstance(function, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        bad.extend(
            getattr(node, "lineno", function.lineno)
            for node in ast.walk(function)
            if any(
                not (primitive and function.name in WAIT_WRITERS[key])
                for key in _written_keys(node)
            )
        )
    return bad


def test_every_waiting_on_producer_uses_the_primitive() -> None:
    assert wait_bypasses("def bad(w):\n    w['waiting_on'] = 'new reason'\n")
    assert wait_bypasses("def bad(w):\n    w.update(waiting_on='new reason')\n")
    assert wait_bypasses("def bad(w):\n    w.update({'waiting_on': 'new reason'})\n")
    assert wait_bypasses("def bad():\n    return {'waiting_on': 'new reason'}\n")
    # A wait's start and deadline are renewed only by the primitive pair.
    for write in (
        "w['wait_started_at'] = now",
        "w['wait_deadline'] = later",
        "w.setdefault('wait_started_at', now)",
        "w.update(wait_deadline=later)",
        "w.pop('wait_deadline', None)",
        "del w['wait_deadline']",
        "return {'wait_started_at': now}",
    ):
        assert wait_bypasses(f"def bad(w, now, later):\n    {write}\n")
        for writer in ("bounded_wait", "progress_verdict"):
            assert not wait_bypasses(
                f"def {writer}(w, now, later):\n    {write}\n", primitive=True
            )
    assert wait_bypasses(
        "def progress_verdict(w):\n    w['waiting_on'] = 'x'\n", primitive=True
    )
    assert not wait_bypasses("def ok(w):\n    return w.get('wait_deadline')\n")
    for path in (ROOT / "spark_sweep").rglob("*.py"):
        assert not wait_bypasses(
            path.read_text(), primitive=path.name == "verdict.py"
        ), str(path)
        # Every reason must be a contract enum member, never an invented string.
        for node in ast.walk(ast.parse(path.read_text())):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == "SweepWait"
            ):
                reason = next(k.value for k in node.keywords if k.arg == "reason")
                assert isinstance(reason, ast.Attribute)
                assert isinstance(reason.value, ast.Name)
                assert reason.value.id == "SweepWaitReason"


@pytest.mark.parametrize("reason", list(SweepWaitReason))
def test_each_wait_releases_lane_and_requeues_after_budget(
    tmp_path: Path, reason: SweepWaitReason
) -> None:
    recipe = FakeRecipe("a", local="cached")
    sweep, _, clock = make_sweep(tmp_path, [recipe], [FakeModel("m1", local="cached")])
    sweep.preflight()
    sweep.refresh_catalog()
    sweep.queue = list(sweep.recipes)
    sweep.cached_models = sweep._cached_models()
    sweep.schedule(clock.now())
    slot = sweep.state.slots[recipe.key]
    start = clock.now()
    slot.update(phase="smoking", ready_at=start, smoke_started_at=start)
    wait = SweepWait(reason=reason, detail="injected dependency hold")
    assert not sweep._wait_slot(recipe.key, slot, wait)
    budget = slot["deadline"] - slot["started_at"]
    # Another reason and apparent progress cannot renew the original deadline.
    clock.sleep(budget / 2)
    assert not sweep._wait_slot(recipe.key, slot, wait)
    clock.sleep(budget / 2 + 1)
    assert sweep._wait_slot(recipe.key, slot, wait)
    sweep.enqueue_finished_cleanup()
    assert recipe.key not in sweep.state.slots
    assert sweep.state.status(recipe.key) == "pending"
    entry = sweep.state.entry(recipe.key)
    assert entry.get("attempts", 0) == 0
    assert entry["not_before"] > clock.now()
    row = list(sweep.log.entries())[-1]
    assert row["code"] == SweepWaitCode.BUDGET_EXHAUSTED
    assert row["evidence"]["wait"]["reason"] == reason
    assert row["evidence"]["observed_at"] > row["evidence"]["deadline"]
    assert row["controller_document"]
    assert not any(build_status(sweep)["lanes"].values())


@pytest.mark.parametrize("reason", list(SweepWaitReason))
def test_wait_reason_changes_do_not_extend_budget(
    reason: SweepWaitReason,
) -> None:
    watch = {}
    assert (
        verdict.progress_verdict(
            verdict.Signal((1,), SweepWait(reason=reason)), watch, window=10, now=0
        )
        is verdict.Progress.WAITING
    )
    assert (
        verdict.progress_verdict(
            verdict.Signal((1,), SweepWait(reason=SweepWaitReason.OBSERVATION)),
            watch,
            window=10,
            now=11,
        )
        is verdict.Progress.WAIT_EXPIRED
    )


def test_sse_heartbeats_cannot_hold_smoking_lane_forever(tmp_path: Path) -> None:
    recipe = FakeRecipe("a", local="cached")
    sweep, _, clock = make_sweep(tmp_path, [recipe], [FakeModel("m1", local="cached")])
    sweep.preflight()
    sweep.refresh_catalog()
    sweep.queue = list(sweep.recipes)
    sweep.cached_models = sweep._cached_models()
    sweep.schedule(clock.now())
    slot = sweep.state.slots[recipe.key]
    slot.update(phase="smoking", ready_at=clock.now())
    # A running worker cannot be stopped by Future.cancel(); the lane must release
    # independently and signal the stream to close cooperatively.

    future = Future()
    future.set_running_or_notify_cancel()
    stop = threading.Event()
    sweep.smoke_stops[recipe.key] = stop
    sweep.futures[recipe.key] = future
    sweep._advance_smoking(recipe.key, slot)
    clock.sleep(slot["deadline"] - slot["started_at"] + 1)
    sweep._advance_smoking(recipe.key, slot)
    sweep.enqueue_finished_cleanup()
    assert recipe.key not in sweep.state.slots
    assert stop.is_set()
    assert not future.cancelled()
    assert (
        sweep.state.entry(recipe.key)["wait_deferral"]["wait"]["reason"]
        == SweepWaitReason.SMOKE_RESPONSE
    )


@pytest.mark.parametrize("reason", list(SweepWaitReason))
def test_loading_consumer_releases_each_expired_signal(
    tmp_path: Path, reason: SweepWaitReason
) -> None:
    recipe = FakeRecipe("held", local="cached", blocked=True)
    sweep, _, clock = make_sweep(tmp_path, [recipe], [FakeModel("m1", local="cached")])
    sweep.preflight()
    sweep.refresh_catalog()
    sweep.queue = list(sweep.recipes)
    sweep.cached_models = sweep._cached_models()
    sweep.schedule(clock.now())
    slot = sweep.state.slots[recipe.key]
    load = sweep.state.data["loads"][slot["request_key"]]
    load["signal"] = {
        "signature": [],
        "wait": SweepWait(reason=reason).model_dump(mode="json"),
    }
    clock.sleep(slot["deadline"] - slot["started_at"] + 1)
    sweep._advance_loading(recipe.key, slot, clock.now())
    sweep.enqueue_finished_cleanup()
    assert recipe.key not in sweep.state.slots
    assert sweep.state.entry(recipe.key)["wait_deferral"]["wait"]["reason"] == reason


def test_unavailable_observation_releases_even_during_a_blind_pass(
    tmp_path: Path,
) -> None:
    recipe = FakeRecipe("held", local="cached", blocked=True)
    sweep, _, clock = make_sweep(tmp_path, [recipe], [FakeModel("m1", local="cached")])
    sweep.preflight()
    sweep.refresh_catalog()
    sweep.queue = list(sweep.recipes)
    sweep.cached_models = sweep._cached_models()
    sweep.schedule(clock.now())
    slot = sweep.state.slots[recipe.key]
    sweep.blind = True
    clock.sleep(slot["deadline"] - slot["started_at"] + 1)
    sweep._advance_loading(recipe.key, slot, clock.now())
    assert slot["phase"] == "finished"
    assert (
        sweep.state.entry(recipe.key)["wait_deferral"]["wait"]["reason"]
        == SweepWaitReason.OBSERVATION
    )


def test_expired_stream_stops_on_the_next_heartbeat(monkeypatch) -> None:

    stopped = threading.Event()
    closed = []

    def heartbeats():
        yield b": heartbeat\n"
        stopped.set()
        yield b": heartbeat\n"
        raise AssertionError("the expired stream was still consumed")

    @contextmanager
    def response(*_args):
        try:
            lines = heartbeats()
            yield SimpleNamespace(read1=lambda _size: next(lines, b""))
        finally:
            closed.append(True)

    monkeypatch.setattr(smoke, "open_with_body", response)
    with pytest.raises(TimeoutError, match="budget exhausted"):
        smoke.stream_probe("http://fake", "alias", smoke.HttpConfig(cancelled=stopped))
    assert closed == [True]


def test_replanned_cases_return_newest_first_after_the_delay(tmp_path: Path) -> None:

    recipes = [
        FakeRecipe("old", local="cached", updated="2026-10-01T00:00:00Z"),
        FakeRecipe("new", local="cached", updated="2026-10-20T00:00:00Z"),
    ]
    sweep, _, clock = make_sweep(tmp_path, recipes, [FakeModel("m1", local="cached")])
    sweep.preflight()
    sweep.refresh_catalog()
    sweep.queue = [r.key for r in recipes]
    sweep.cached_models = sweep._cached_models()
    for recipe in recipes:
        sweep.state.entry(recipe.key).update(
            not_before=clock.now() + sweep.cfg.defer_delay,
            wait_deferral=SweepWaitExpiry(
                wait=SweepWait(reason=SweepWaitReason.ADMISSION),
                started_at=0,
                deadline=1,
                observed_at=2,
            ).model_dump(mode="json"),
        )
    assert not sweep.ready_candidates()
    clock.sleep(sweep.cfg.defer_delay)
    assert [r.key for r in sweep.ready_candidates()] == [
        r.key for r in reversed(recipes)
    ]


def test_same_controller_wait_exhausted_three_times_ends_with_evidence(
    tmp_path: Path,
) -> None:
    """A start that never finishes is bounded like an identical exit, whatever child it waits on."""
    digest = "1" * 64
    recipe = FakeRecipe("a", content="a" * 64, digests=(digest,), local="cached")
    sweep, fleet, clock = make_sweep(
        tmp_path, [recipe], [FakeModel(digest, local="cached")]
    )
    sweep.preflight()
    sweep.refresh_catalog()
    sweep.cached_models = sweep._cached_models()

    def expire(attempt: int) -> None:
        sweep.state.entry(recipe.key)["not_before"] = 0
        sweep.queue = list(sweep.recipes)
        for _ in range(5):  # a re-plan first clears the previous attempt's workload
            sweep.schedule(clock.now())
            if recipe.key in sweep.state.slots:
                break
            clock.sleep(30)
        slot = sweep.state.slots[recipe.key]
        # Each attempt waits on a new child operation with a new stalled timestamp.
        wait = SweepWait(
            reason=SweepWaitReason.CONTROLLER_WAIT,
            controller=ControllerWait(
                reason="receipt-missing",
                blockers=[
                    ControllerWaitBlocker(
                        code="receipt-missing",
                        operation=ControllerWaitOperation(
                            kind="run-switch", id=f"op-{attempt}"
                        ),
                    ),
                    ControllerWaitBlocker(
                        code="progress.stalled", detail=f"no progress since {attempt}"
                    ),
                ],
            ),
        )
        assert not sweep._wait_slot(recipe.key, slot, wait, watch_name="watch")
        clock.sleep(slot["deadline"] - slot["started_at"] + 1)
        assert sweep._wait_slot(recipe.key, slot, wait, watch_name="watch")
        sweep.enqueue_finished_cleanup()

    for attempt in (1, 2):
        expire(attempt)
        assert sweep.state.status(recipe.key) == "pending"
    expire(3)
    entry = sweep.state.entry(recipe.key)
    assert entry["status"] == "deferred"
    assert entry["code"] == SweepWaitCode.BUDGET_EXHAUSTED
    assert entry["evidence"]["identical_exits"] == 3
    assert entry["evidence"]["wait"]["controller"]["reason"] == "receipt-missing"
    assert entry["exit_repeat"]["count"] == 3
    assert entry["evidence"]["evidence_command"].startswith("vonkctl fleet evidence ")
    assert any(c[:2] == ("profile", "cancel") for _, c in fleet.calls)
    assert recipe.key not in [r.key for r in sweep.pending()]


def test_stalled_wait_deferral_reopened_by_release_costs_one_window(
    tmp_path: Path,
) -> None:
    """Keeping exit_repeat across a release reopen avoids repeating 3x stall windows (#4791)."""
    digest = "1" * 64
    recipe = FakeRecipe("a", content="a" * 64, digests=(digest,), local="cached")
    sweep, fleet, clock = make_sweep(
        tmp_path, [recipe], [FakeModel(digest, local="cached")]
    )
    fleet.api_source_sha = "1" * 40
    sweep.observe_platform()
    sweep.preflight()
    sweep.refresh_catalog()
    sweep.cached_models = sweep._cached_models()

    def expire(attempt: int, reason: str = "receipt-missing") -> None:
        sweep.state.entry(recipe.key)["not_before"] = 0
        sweep.queue = list(sweep.recipes)
        for _ in range(5):
            sweep.observe_platform()
            sweep.schedule(clock.now())
            if recipe.key in sweep.state.slots:
                break
            clock.sleep(30)
        slot = sweep.state.slots[recipe.key]
        wait = SweepWait(
            reason=SweepWaitReason.CONTROLLER_WAIT,
            controller=ControllerWait(
                reason=reason,
                blockers=[
                    ControllerWaitBlocker(
                        code=reason,
                        operation=ControllerWaitOperation(
                            kind="run-switch", id=f"op-{attempt}"
                        ),
                    ),
                    ControllerWaitBlocker(
                        code="progress.stalled", detail=f"no progress since {attempt}"
                    ),
                ],
            ),
        )
        assert not sweep._wait_slot(recipe.key, slot, wait, watch_name="watch")
        clock.sleep(slot["deadline"] - slot["started_at"] + 1)
        assert sweep._wait_slot(recipe.key, slot, wait, watch_name="watch")
        sweep.enqueue_finished_cleanup()

    for attempt in (1, 2):
        expire(attempt)
        assert sweep.state.status(recipe.key) == "pending"
    expire(3)
    entry = sweep.state.entry(recipe.key)
    assert entry["status"] == "deferred"
    assert entry["release"] == "1" * 40
    assert entry["exit_repeat"]["count"] == 3

    # Controller ships a new release and reopens the deferral.
    fleet.api_source_sha = "2" * 40
    sweep.observe_platform()
    sweep.requeue_for_changed_owner()
    assert entry["status"] == "pending"
    assert entry["exit_repeat"]["count"] == 3

    # Same stalled wait on the new release defers after a single window (not three).
    expire(4)
    assert entry["status"] == "deferred"
    assert entry["release"] == "2" * 40
    assert entry["evidence"]["identical_exits"] == 4
    assert entry["exit_repeat"]["count"] == 4

    # A different wait reason resets the count; explicit operator retry clears it.
    sweep._requeue_failed(recipe.key, RetestReason.OPERATOR)
    assert "exit_repeat" not in entry
    expire(5, reason="copy-stalled")
    assert entry["status"] == "pending"
    assert entry["exit_repeat"]["count"] == 1


# ----------------------------------------------------------------------------
# No silent waits: ownership of leftovers, bounded clearing, fresh status; a wait never expires.


@pytest.fixture
def gateway():
    gateway = Gateway()
    yield gateway
    gateway.stop()


def _run(alias: str) -> dict[str, Any]:
    return {
        "alias": alias,
        "recipe": "x",
        "run_id": f"run-{alias}",
        "node_ids": ["spk_a"],
        "ready": True,
    }


def test_a_released_lanes_workload_is_ours_not_foreign(
    tmp_path: Path, gateway: Gateway
) -> None:
    sweep, fleet, _ = make_sweep(
        tmp_path, [FakeRecipe("a")], [FakeModel("m1")], gateway=gateway
    )
    sweep.refresh_catalog()
    sweep.state.data["own_aliases"].append(
        "qwen-dual"
    )  # a lane that passed and was released
    fleet.runs += [_run("qwen-dual"), _run("owner-glm")]
    assert sweep._fleet_runs() == (["owner-glm"], ["qwen-dual"])

    fleet.runs[:] = [_run("qwen-dual")]
    assert sweep._foreign_runs() is False


def test_a_review_blocked_by_our_own_finished_workload_clears_it_as_ours(
    tmp_path: Path, gateway: Gateway
) -> None:
    sweep, fleet, clock = make_sweep(
        tmp_path, [FakeRecipe("a")], [FakeModel("m1")], gateway=gateway
    )
    sweep.refresh_catalog()
    sweep.state.data["own_aliases"].append("qwen-dual")
    sweep.state.data["took_over"] = True
    fleet.runs.append(_run("qwen-dual"))
    recipe = next(iter(sweep.recipes.values()))
    placement = policy.Placement(recipe, ("spk_a",))
    sweep._blocked({}, {}, [placement], clock.now())
    messages = [e["message"] for e in sweep.state.data["events"]]
    assert any("our own finished workload qwen-dual: clearing" in m for m in messages)
    assert not any("not ours" in m for m in messages)
    assert sweep.state.data["took_over"] is False  # the next pass clears and retries
    assert sweep.state.status(recipe.key) != "failed"


def test_pending_cleanup_does_not_replace_intent_after_an_aggregate_wait_budget(
    tmp_path: Path,
) -> None:
    sweep, fleet, clock = make_sweep(tmp_path, [FakeRecipe("a")], [FakeModel("m1")])
    fleet.runs.append(_run("stubborn"))
    fleet.cleanup_stop_seconds["stubborn"] = 3600
    sweep.preflight()
    sweep.refresh_catalog()
    start = clock.now()
    assert sweep._take_over(start)
    assert clock.now() == start  # Acceptance/observation returns to the main loop.
    fleet.offline_nodes.add("spk_a")
    sweep._take_over(clock.now())
    key, original = next(iter(sweep.state.data["cleanup_loads"].items()))
    identity = [
        (row["effect_id"], row["operation_id"], row["request_key"])
        for row in original["effects"]
    ]
    for _ in range(4):
        clock.sleep(300)
        sweep.observe_cleanup()
        assert sweep._take_over(clock.now())
    assert original["request_key"] == key
    assert [
        (row["effect_id"], row["operation_id"], row["request_key"])
        for row in original["effects"]
    ] == identity
    assert (
        len(
            [
                command
                for profile, command in fleet.calls
                if profile == sweep.cfg.sweep_profile
                and command[:2] == ("profile", "load")
                and "--review" not in command
            ]
        )
        == 1
    )
    assert not any(command[:2] == ("profile", "cancel") for _, command in fleet.calls)
    assert sweep._cleanup_nodes() == set()
    assert sweep.state.status("vonk-forge/a") != "failed"


def test_status_and_state_stay_fresh_while_original_cleanup_is_pending(
    tmp_path: Path,
) -> None:
    sweep, fleet, clock = make_sweep(
        tmp_path, [FakeRecipe("a")], [FakeModel("m1")], only=("unselected",)
    )
    fleet.runs.append(_run("stubborn"))
    fleet.cleanup_stop_seconds["stubborn"] = 3600
    sweep.preflight()
    sweep.refresh_catalog()
    assert sweep._take_over(clock.now())
    fleet.offline_nodes.add("spk_a")
    sweep._take_over(clock.now())
    key, original = next(iter(sweep.state.data["cleanup_loads"].items()))
    seen: list[float] = []
    for _ in range(4):
        clock.sleep(300)
        sweep.tick()
        saved = json.loads((tmp_path / "state.json").read_text())
        seen.append(saved["updated_at"])
        assert saved["cleanup_loads"][key]["app_id"] == original["app_id"]
        assert saved["cleanup_loads"][key]["effects"][0]["state"] == "pending"
        assert (tmp_path / "status.json").exists()
        assert (tmp_path / "status.md").exists()
    assert len(set(seen)) == 4
    assert all(a < b for a, b in itertools.pairwise(seen))
    assert not any(command[:2] == ("profile", "cancel") for _, command in fleet.calls)


def test_a_wait_is_shown_on_every_poll_and_never_expires(
    tmp_path: Path, gateway: Gateway
) -> None:
    sweep, _, clock = make_sweep(
        tmp_path, [FakeRecipe("a")], [FakeModel("m1")], gateway=gateway
    )
    started = clock.now()
    for _ in range(30):  # 30 hours: no watchdog turns the wait into an abandoned pass
        clock.t += 3600
        sweep.waiting("the Controller's admission", started)
        assert sweep.state.data["waiting"]["at"] == clock.now()
    assert "watchdog" not in sweep.state.data["infra"]
    assert any(
        "waiting for the Controller's admission" in e["message"]
        for e in sweep.state.data["events"]
    )
    sweep.done_waiting()
    assert "waiting" not in sweep.state.data


def test_a_missing_build_beside_another_lanes_disk_blocker_is_a_wait_not_a_verdict(
    tmp_path: Path, gateway: Gateway
) -> None:
    sweep, _, clock = make_sweep(
        tmp_path,
        [FakeRecipe("a"), FakeRecipe("b")],
        [FakeModel("m1")],
        gateway=gateway,
    )
    sweep.refresh_catalog()
    lane_a, lane_b = (
        policy.Placement(r, ("spk_a",)) for r in list(sweep.recipes.values())[:2]
    )
    aliases = {sweep._alias(p.recipe): p for p in (lane_a, lane_b)}
    document = {
        "admission_decisions": [
            {
                "alias": sweep._alias(lane_a.recipe),
                "allowed": False,
                "blockers": [{"code": "run-switch.recipe-build-unavailable"}],
            },
            {
                "alias": sweep._alias(lane_b.recipe),
                "allowed": False,
                "blockers": [{"code": "run-switch.insufficient-disk"}],
            },
        ]
    }
    sweep._blocked(document, aliases, [lane_a, lane_b], clock.now())
    entry_a = sweep.state.entry(lane_a.recipe.key)
    assert sweep.state.status(lane_a.recipe.key) != "failed"
    assert entry_a["defer_until"] > clock.now()
    # a Controller blocker the sweep has no verdict for is a wait too: no attempt spent
    assert sweep.state.entry(lane_b.recipe.key).get("attempts", 0) == 0
    assert sweep.state.status(lane_b.recipe.key) == "pending"
    assert entry_a.get("attempts", 0) == 0


def test_a_blocked_review_keeps_the_controllers_document_on_every_row(
    tmp_path: Path, gateway: Gateway
) -> None:
    # On hardware a review came back not allowed with no blocker the sweep could
    # read: rows said only "the review was not allowed" and the Controller's
    # answer was gone, so a Spark idled with no cause to look at.
    sweep, _, clock = make_sweep(
        tmp_path, [FakeRecipe("a")], [FakeModel("m1")], gateway=gateway
    )
    sweep.refresh_catalog()
    recipe = next(iter(sweep.recipes.values()))
    sweep.state.slots["other"] = {
        "alias": "other",
        "phase": "smoking",
        "node_ids": ["spk_b"],
        "request_key": "k",
    }
    document = {"allowed": False, "unexplained": "the Controller's own words"}
    sweep._blocked(document, {}, [policy.Placement(recipe, ("spk_a",))], clock.now())
    rows = [
        json.loads(line)
        for line in (tmp_path / "results.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    (row,) = [r for r in rows if r.get("step") == "review"]
    assert row["status"] == "waiting"
    assert row["controller_document"]["unexplained"] == "the Controller's own words"


# ----------------------------------------------------------------------------
# Stalled work the Controller reports (``progress.stalled``) is a platform problem.
#
# The lane following a stalled application keeps its receipt and emits an ``observe``
# row. Independent lanes continue. The field is additive: absent means no stall.


HOUR = 3600.0


ALARM = {
    "code": verdict.STALLED_CODE,
    "severity": "error",
    "detail": "No progress across 5 observations since 2026-10-14T00:00:00+00:00: "
    "profile.retry_conflict",
}


def _sweep(
    tmp_path: Path, gateway: Gateway, digest: str = "1" * 64, content: str = "a" * 64
) -> tuple[Any, FakeFleet, Any, FakeRecipe]:
    held = FakeRecipe(
        "big", (digest,), content=content, blocked=True, blocked_for=2 * HOUR
    )
    sweep, fleet, clock = make_sweep(
        tmp_path,
        [held],
        [FakeModel(digest)],
        gateway=gateway,
        timeouts=TimeoutPolicy(
            first_start_seconds=600, floor_seconds=600, cap_seconds=600
        ),
        poll_seconds=60.0,
    )
    return sweep, fleet, clock, held


def _drive(sweep: Any, clock: Any, until: Any, limit: int = 2000) -> None:
    for _ in range(limit):
        sweep.tick()
        if until():
            return
        clock.sleep(sweep.cfg.poll_seconds)
    raise AssertionError("the scenario did not settle")


def _loading(sweep: Any, key: str) -> bool:
    slot = sweep.state.slots.get(key)
    return bool(slot and slot["phase"] == "loading" and slot.get("watch"))


def _followed(sweep: Any, fleet: FakeFleet) -> dict[str, Any]:
    (load,) = sweep.state.data["loads"].values()
    return fleet.apps[load["app_id"]]


def _followed_live(sweep: Any, fleet: FakeFleet) -> dict[str, Any]:
    """The application of the load a live lane rides (released loads linger)."""
    keys = {
        s["request_key"] for s in sweep.state.slots.values() if s["phase"] != "finished"
    }
    (key,) = keys
    return fleet.apps[sweep.state.data["loads"][key]["app_id"]]


def _rows(tmp_path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in (tmp_path / "results.jsonl").read_text().splitlines()
    ]


def _calls(fleet: FakeFleet, *verb: str) -> int:
    return sum(1 for _, args in fleet.calls if args[: len(verb)] == verb)


def test_a_stalled_application_releases_only_its_lane_at_budget(
    tmp_path: Path, gateway: Gateway
) -> None:
    sweep, fleet, clock, held = _sweep(tmp_path, gateway)
    _drive(sweep, clock, lambda: _loading(sweep, held.key))
    app = _followed(sweep, fleet)
    app["blockers"] = [*app.get("blockers", []), ALARM]
    fleet.stalled_applications = [
        {
            "application_id": app["id"],
            "profile_id": "p",
            "state": app["state"],
            "detail": "profile.retry_conflict",
            "repeats": 5,
            "first_seen_at": "2026-10-14T00:00:00+00:00",
        }
    ]
    cancels = _calls(fleet, "profile", "cancel")
    sweep.tick()

    row = _rows(tmp_path)[-1]
    assert (row["disposition"], row["code"]) == ("observe", verdict.STALLED_CODE)
    assert row["failure_class"] == verdict.PLATFORM_STALLED
    assert sweep.state.status(held.key) == "pending"
    assert sweep.state.entry(held.key).get("attempts", 0) == 0
    assert not sweep.paused
    assert held.key in sweep.state.slots

    # The platform alarm cannot hold a local lane past its budget.
    _drive(sweep, clock, lambda: held.key not in sweep.state.slots)
    assert not sweep.paused
    assert sweep.state.entry(held.key).get("attempts", 0) == 0
    # The held application declares its own Controller wait: the lane is released on that
    # wait (``_controller_stalled`` prefers it), not on a synthesized stall wait.
    assert (
        sweep.state.entry(held.key)["wait_deferral"]["wait"]["reason"]
        == SweepWaitReason.CONTROLLER_WAIT
    )
    assert _calls(fleet, "profile", "cancel") == cancels

    # The Controller stops reporting it: the sweep resumes by itself.
    app["blockers"] = [b for b in app["blockers"] if b is not ALARM]
    fleet.stalled_applications = []
    clock.sleep(sweep.cfg.poll_seconds)
    sweep.tick()
    assert not sweep.paused
    _drive(sweep, clock, lambda: sweep.state.status(held.key) == "passed")
    # The original application recovers without cancellation.
    assert _calls(fleet, "profile", "cancel", app["id"]) == 0


def test_a_stall_without_a_controller_wait_releases_on_the_synthesized_stall(
    tmp_path: Path, gateway: Gateway
) -> None:
    # A running application the Controller alarms on declares no wait of its own.
    sweep, fleet, clock, held = _sweep(tmp_path, gateway)
    _drive(sweep, clock, lambda: _loading(sweep, held.key))
    app = _followed(sweep, fleet)
    app["admission_pending"] = False
    app["state"] = "running"
    app["blockers"] = [*app.get("blockers", []), ALARM]
    _drive(sweep, clock, lambda: held.key not in sweep.state.slots)
    assert (
        sweep.state.entry(held.key)["wait_deferral"]["wait"]["reason"]
        == SweepWaitReason.CONTROLLER_STALLED
    )


def test_repeated_stalls_never_spend_an_attempt(
    tmp_path: Path, gateway: Gateway
) -> None:
    sweep, fleet, clock, held = _sweep(tmp_path, gateway)
    for _ in range(5):
        _drive(sweep, clock, lambda: _loading(sweep, held.key))
        app = _followed_live(sweep, fleet)
        app["blockers"] = [*app.get("blockers", []), ALARM]
        sweep.tick()
        assert not sweep.paused
        app["blockers"] = [b for b in app["blockers"] if b is not ALARM]
        clock.sleep(sweep.cfg.poll_seconds)
        sweep.tick()
        # Each fresh stall episode is visible without replacing the receipt.
    entry = sweep.state.entry(held.key)
    assert entry.get("attempts", 0) == 0
    assert entry["status"] != "deferred"
    stalls = [r for r in _rows(tmp_path) if r.get("code") == verdict.STALLED_CODE]
    assert len(stalls) == 5


def test_an_owner_pause_holds_the_re_plan_of_a_preparing_recipe(
    tmp_path: Path, gateway: Gateway
) -> None:
    recipes = [
        FakeRecipe(
            "bad",
            ("m1",),
            local="cached",
            blocked=True,
            blocker_code="profile.preparation_unavailable",
            blocked_for=3000,
        ),
        FakeRecipe("good1", ("m1",), local="cached"),
    ]
    sweep, fleet, clock = make_sweep(
        tmp_path,
        recipes,
        [FakeModel("m1", local="cached")],
        gateway=gateway,
        timeouts=TimeoutPolicy(
            first_start_seconds=600, floor_seconds=600, cap_seconds=600
        ),
        blocked_release_seconds=60,
    )
    _drive(
        sweep,
        clock,
        lambda: any(s.get("blocked_since") for s in sweep.state.slots.values()),
    )
    fleet.owner_load(2, duration=3000)
    loads, removes = (
        _calls(fleet, "profile", "load"),
        _calls(fleet, "profile", "remove"),
    )
    for _ in range(20):
        clock.sleep(sweep.cfg.poll_seconds)
        sweep.tick()
    assert sweep.paused
    assert _calls(fleet, "profile", "load") == loads
    assert _calls(fleet, "profile", "remove") == removes


def test_the_platform_list_alerts_without_holding_the_fleet(
    tmp_path: Path, gateway: Gateway
) -> None:
    sweep, fleet, clock, held = _sweep(tmp_path, gateway)
    fleet.stalled_applications = [
        {"application_id": "app_other", "detail": "DistributionUnknown manifest"}
    ]
    sweep.tick()
    assert sweep.stall_reason == (
        "Controller reports stalled work: app_other DistributionUnknown manifest"
    )
    assert not sweep.paused
    fleet.stalled_applications = []
    _drive(sweep, clock, lambda: sweep.state.status(held.key) == "passed")


def test_without_the_field_nothing_changes(tmp_path: Path, gateway: Gateway) -> None:
    sweep, fleet, clock, held = _sweep(tmp_path, gateway)
    assert fleet.stalled_applications is None  # an older Controller
    _drive(sweep, clock, lambda: sweep.state.status(held.key) == "passed")
    assert not any(r.get("code") == "platform.stalled" for r in _rows(tmp_path))
    assert not sweep.paused


def test_stalled_detail_reads_the_alarm_and_never_waits_on_it() -> None:
    document = {
        "state": "running",
        "blockers": [
            {"code": "profile.retry_conflict", "severity": "warning"},
            ALARM,
        ],
    }
    assert verdict.stalled_detail(document) == ALARM["detail"]
    assert verdict.application_signal(document).waiting_on is None
    assert verdict.stalled_detail({"state": "running", "blockers": []}) is None
    assert verdict.stalled_detail({"state": "running"}) is None


def test_a_stalled_engine_start_waits_for_the_controllers_deadline(
    tmp_path: Path, gateway: Gateway, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Inside the start deadline the alarm is no verdict; past it the failure is the recipe's."""
    # A real content identity: a wait that ends records it (a fake one crashed the tick).
    sweep, fleet, clock, held = _sweep(tmp_path, gateway)
    _drive(sweep, clock, lambda: _loading(sweep, held.key))
    app = _followed(sweep, fleet)
    app["blockers"] = [*app.get("blockers", []), ALARM]
    deadline = clock.now() + 1200
    shown = fleet._app_doc

    def starting(item: dict[str, Any]) -> dict[str, Any]:
        document = shown(item)
        child = document["progress"]["child_progress"]
        child["phase"] = "start"
        child["start_deadline"] = datetime.fromtimestamp(deadline, UTC).isoformat()
        return document

    monkeypatch.setattr(fleet, "_app_doc", starting)
    while clock.now() < deadline - 120:
        sweep.tick()
        clock.sleep(sweep.cfg.poll_seconds)
        assert held.key in sweep.state.slots
        assert not (tmp_path / "results.jsonl").exists()
    # The Controller rules after the deadline, not on it: Ling's start (2026-12-08) was
    # still running at the sweep's tick 21 s past it and failed 55 s past it.
    clock.sleep(deadline + 21 - clock.now())
    sweep.tick()
    assert held.key in sweep.state.slots
    assert not (tmp_path / "results.jsonl").exists()
    clock.sleep(34)
    app["state"] = "failed"
    app["reason"] = "workload did not become ready before its deadline"
    _drive(sweep, clock, lambda: held.key not in sweep.state.slots)
    entry = sweep.state.entry(held.key)
    row = _rows(tmp_path)[-1]
    assert (row["disposition"], row["failure_class"]) == ("fail", "start")
    assert row["code"] == "application.failed"
    assert entry["attempts"] == 1
    assert "did not become ready" in entry["error"]


#: Ling's application as the sweep recorded it at 2026-12-08T19:56:23.696060Z (trimmed): still
#: running 21 s past its start deadline, under the Controller's stall alarm. It failed at
#: 19:56:57 with "workload did not become ready before its deadline".
LING_START = {
    "state": "running",
    "blockers": [
        {"code": "receipt-missing", "severity": "info"},
        {
            "code": verdict.STALLED_CODE,
            "severity": "error",
            "detail": "No progress since 2026-12-08T18:56:08.258725+00:00",
        },
    ],
    "progress": {
        "child_progress": {
            "phase": "start",
            "start_deadline": "2026-12-08T19:56:02.337712Z",
            "startup_budget_seconds": 3600,
            "operation": {
                "activity": "waiting",
                "last_progress_at": "2026-12-08T18:56:54.065509+00:00",
                "phase": "preparing",
            },
        },
    },
}


def test_a_stalled_start_past_its_deadline_waits_for_the_controllers_ruling() -> None:
    deadline = datetime.fromisoformat("2026-12-08T19:56:02.337712Z").timestamp()
    ticked = datetime.fromisoformat("2026-12-08T19:56:23.696060Z").timestamp()
    assert verdict.stalled_detail(LING_START)
    assert policy.engine_starting(LING_START)
    assert policy.start_window_open(LING_START, ticked)
    late = deadline + policy.START_VERDICT_GRACE_SECONDS + 1
    assert not policy.start_window_open(LING_START, late)


# ----------------------------------------------------------------------------
# Unanswered canonical reviews re-plan without a recipe verdict or idle lanes.


REVIEW_OBSERVATION = CliObservationReply(
    observation=CliObservation(
        status=CliObservationStatus.TIMED_OUT,
        error="control API connection was lost",
    ),
    result={},
).model_dump(mode="json")


TRANSPORT = json.loads(
    (FIXTURES / "sweep-verdicts/cli-transport-timeout.json").read_text()
)


@pytest.mark.parametrize("reply", [REVIEW_OBSERVATION, TRANSPORT, None])
def test_dual_review_outage_fills_both_single_lanes_and_recovers_after_restart(
    tmp_path: Path, reply: object
) -> None:
    duals = [
        FakeRecipe(f"dual-{i}", node_count=2, local="cached")
        for i in reversed(range(2))
    ]
    singles = [FakeRecipe(f"single-{i}", local="cached") for i in range(2)]
    recipes = duals + singles
    models = [FakeModel("m1", local="cached")]
    gateway = Gateway()
    sweep, fleet, clock = make_sweep(
        tmp_path, recipes, models, gateway=gateway, boost=tuple(r.slug for r in duals)
    )
    # Reproduce the refreshed platform-blocked priority that put duals first.
    for recipe in duals:
        sweep.state.entry(recipe.key)["requeued_because"] = (
            RetestReason.DEFERRED_OLDER_REVISION
        )
    original = fleet.runner
    failed: list[str] = []
    recovering = False

    def preview_outage(argv: Sequence[str], timeout: float) -> tuple[int, str, str]:
        assignments = fleet.profiles.get(sweep.cfg.sweep_profile, {}).get(
            "assignments", []
        )
        if (
            not recovering
            and "--review" in argv
            and any(
                fleet.recipes[a["recipe_selector"]].node_count == 2 for a in assignments
            )
        ):
            failed.extend(a["recipe_selector"] for a in assignments)
            clock.sleep(30)  # real preview's bounded observation timeout
            return 2, json.dumps(reply), "control API connection was lost"
        return original(argv, timeout)

    sweep.vk.runner = preview_outage
    try:
        sweep.preflight()
        sweep.tick()
        assert failed == [duals[0].key]  # one probe per failed topology
        assert set(sweep.state.slots) == {r.key for r in singles}
        assert {tuple(s["node_ids"]) for s in sweep.state.slots.values()} == {
            ("spk_a",),
            ("spk_b",),
        }
        for recipe in duals:
            assert sweep.state.status(recipe.key) == RecipeStatus.PENDING
            assert sweep.state.entry(recipe.key).get("attempts", 0) == 0
        assert not (tmp_path / "results.jsonl").exists()
        sweep.state.save()
        restarted, _, _ = make_sweep(
            tmp_path, recipes, models, fleet=fleet, boost=tuple(r.slug for r in duals)
        )
        restarted.vk.runner = preview_outage
        # Singles remain owned; no re-review can replace their accepted effects.
        before = dict(sweep.state.slots)
        restarted.tick()
        assert set(restarted.state.slots) == set(before)
        assert failed == [duals[0].key]
        recovering = True
        assert restarted.run() == 0
        assert all(
            restarted.state.status(r.key) == RecipeStatus.PASSED for r in recipes
        )
        assert not restarted.state.data["infra"]
        assert "review.blocked" not in (tmp_path / "results.jsonl").read_text()
    finally:
        gateway.stop()


def test_review_condition_backoff_grows_is_durable_and_does_not_blame_recipe(
    tmp_path: Path,
) -> None:
    recipe = FakeRecipe("dual", node_count=2, local="cached")
    models = [FakeModel("m1", local="cached")]
    sweep, fleet, clock = make_sweep(tmp_path, [recipe], models, retry_delay=300)
    source: str | None = None
    for attempt in range(1, 4):
        fleet.observations.append(
            (("profile", "load", "--review"), 2, REVIEW_OBSERVATION)
        )
        sweep.tick()
        source = sweep._review_transport_source(sweep.recipes[recipe.key])
        incident = InfrastructureIncident.model_validate(
            sweep.state.data["infra"][source]
        )
        assert incident.count == attempt
        assert incident.until - clock.now() == 30 * 2 ** (attempt - 1)
        assert sweep.state.status(recipe.key) == RecipeStatus.PENDING
        assert sweep.state.entry(recipe.key).get("attempts", 0) == 0
        sweep.state.save()
        sweep, _, _ = make_sweep(
            tmp_path, [recipe], models, fleet=fleet, retry_delay=300
        )
        sweep.tick()  # restart and polling cannot renew or bypass the deadline
        assert sweep.state.data["infra"][source]["count"] == attempt
        assert not sweep.state.slots
        clock.sleep(incident.until - clock.now())
    # A fresh allowed canonical review clears exactly this incident.
    assert source is not None
    sweep.tick()
    assert recipe.key in sweep.state.slots
    assert source not in sweep.state.data["infra"]
    assert (
        not (tmp_path / "results.jsonl").exists()
        or "review.blocked" not in (tmp_path / "results.jsonl").read_text()
    )

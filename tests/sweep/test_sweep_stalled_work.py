"""Stalled work the Controller reports (``progress.stalled``) is a platform problem.

The lane following a stalled application keeps its receipt and emits an ``observe``
row. Independent lanes continue. The field is additive: absent means no stall.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from sweep_fakes import FakeFleet, FakeModel, FakeRecipe, Gateway, make_sweep

from spark_sweep import policy, verdict
from spark_sweep.policy import TimeoutPolicy
from spark_sweep.sweep_contract import SweepWaitReason

HOUR = 3600.0
ALARM = {
    "code": verdict.STALLED_CODE,
    "severity": "error",
    "detail": "No progress across 5 observations since 2026-10-14T00:00:00+00:00: "
    "profile.retry_conflict",
}


@pytest.fixture
def gateway():
    gateway = Gateway()
    yield gateway
    gateway.stop()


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

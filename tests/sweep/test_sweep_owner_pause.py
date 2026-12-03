"""Owner observation outages expire locally; pauses never retain finished lanes."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import pytest
from sweep_fakes import FakeModel, FakeRecipe, make_sweep

from spark_sweep.lifecycle import LifecycleState
from spark_sweep.owner import OwnerGuard
from spark_sweep.state import State
from spark_sweep.sweep_contract import (
    InfrastructureIncident,
    SweepWaitCode,
    SweepWaitExpiry,
    SweepWaitReason,
)
from spark_sweep.vonkctl import Vonkctl, VonkctlTimeout


def unreadable_owner(sweep, monkeypatch, *, timeout: bool = False) -> list[int]:
    runner = sweep.vk.runner
    reads: list[int] = []

    def run(argv: Sequence[str], limit: float) -> tuple[int, str, str]:
        if "--profile" in argv and tuple(argv[-2:]) == ("profile", "progress"):
            profile = int(argv[argv.index("--profile") + 1])
            if profile in (2, 3):
                reads.append(profile)
                if timeout:
                    raise VonkctlTimeout(argv, None, "injected Controller restart")
                return 2, "", "HTTP 502: injected Controller restart"
        return runner(argv, limit)

    monkeypatch.setattr(sweep.vk, "runner", run)
    return reads


@pytest.mark.parametrize("timeout", [False, True])
@pytest.mark.parametrize("wave", [False, True])
def test_two_hour_owner_outage_does_not_stop_scheduling(
    tmp_path: Path, monkeypatch, timeout: bool, wave: bool
) -> None:
    # A recipe the Controller holds for ever is planned again through the outage;
    # bound loads passing in waves keep the lanes placing.
    recipes = (
        [FakeRecipe(f"r{i}", local="cached", load_seconds=3500) for i in range(4)]
        if wave
        else [
            FakeRecipe("a", ("1" * 64,), content="a" * 64, local="cached", blocked=True)
        ]
    )
    sweep, fleet, clock = make_sweep(
        tmp_path, recipes, [FakeModel("m1" if wave else "1" * 64, local="cached")]
    )
    reads = unreadable_owner(sweep, monkeypatch, timeout=timeout)
    sweep.preflight()
    sweep.refresh_catalog()
    start = clock.now()
    sweep._tick()
    assert sweep.paused
    assert not sweep.state.slots
    initial_reason = sweep.pause_reason
    # Watch history survives a restart; transport failures cannot renew it.
    sweep.state.save()
    sweep.state = State.load(sweep.state.path, clock.now)
    sweep.guard = OwnerGuard(sweep.vk, sweep.state, sweep.cfg.owner_hold_seconds)
    for _ in range(120):
        clock.sleep(60)
        sweep._tick()
        if clock.now() - start >= 180:
            assert not sweep.paused
    assert "until" in initial_reason
    assert clock.now() - start == 7200
    assert reads.count(2) > 120
    assert reads.count(3) > 120
    submissions = [
        at
        for (_, args), at in zip(fleet.calls, fleet.call_times, strict=False)
        if args[:2] == ("profile", "load") and "--yes" in args
    ]
    assert submissions
    assert min(submissions) <= start + 180
    assert max(submissions) > start + 3600
    for number in (2, 3):
        watch = sweep.guard.state.data["owner"]["unreadable"][str(number)]
        expiry = SweepWaitExpiry.model_validate(watch["expiry"])
        assert expiry.code is SweepWaitCode.BUDGET_EXHAUSTED
        assert expiry.wait.reason is SweepWaitReason.OBSERVATION
        assert expiry.started_at == start
        assert expiry.deadline < start + 180
        incident = InfrastructureIncident.model_validate(
            sweep.guard.state.data["infra"][f"owner-profile-{number}"]
        )
        assert SweepWaitCode.BUDGET_EXHAUSTED in incident.message


def test_over_budget_lane_released_and_download_observed_during_pause(
    tmp_path: Path, monkeypatch
) -> None:
    # A held admission's wait is the Controller's: its expiry records the content identity.
    held = FakeRecipe(
        "held", ("1" * 64,), content="b" * 64, local="cached", blocked=True
    )
    downloading = FakeRecipe("downloading", ("m2",))
    sweep, fleet, clock = make_sweep(
        tmp_path,
        [held, downloading],
        [FakeModel("1" * 64, local="cached"), FakeModel("m2")],
    )
    sweep.preflight()
    sweep.refresh_catalog()
    sweep._tick()
    slot = sweep.state.slots[held.key]
    unreadable_owner(sweep, monkeypatch)
    clock.sleep(slot["deadline"] - slot["started_at"] + 1)
    sweep._tick()
    assert sweep.paused
    assert held.key not in sweep.state.slots
    row = next(
        r
        for r in sweep.log.entries()
        if r.get("code") == SweepWaitCode.BUDGET_EXHAUSTED
    )
    assert row["evidence"]["observed_at"] > row["evidence"]["deadline"]
    assert sweep.state.entry(held.key)["not_before"] > clock.now()
    assert downloading.key in sweep.state.downloads
    assert fleet.models["m2"].local == "cached"


def test_readable_active_owner_still_pauses_after_observation_budget(
    tmp_path: Path,
) -> None:
    sweep, fleet, clock = make_sweep(
        tmp_path,
        [FakeRecipe("pending", local="cached")],
        [FakeModel("m1", local="cached")],
    )
    fleet.owner_load(2, 3 * 3600)
    sweep.preflight()
    for _ in range(120):
        clock.sleep(60)
        sweep._tick()
        assert sweep.paused
        assert not sweep.state.slots
    assert sweep.state.data["owner"]["baseline"]["2"]["state"] == LifecycleState.RUNNING


def test_profile_budgets_are_independent_and_recovery_clears_the_incident(
    tmp_path: Path, monkeypatch
) -> None:
    sweep, _, clock = make_sweep(tmp_path, [], [])
    start = clock.now()
    guard = OwnerGuard(sweep.vk, sweep.state, 1800, profiles=[2])
    with monkeypatch.context() as faults:
        unreadable_owner(sweep, faults)
        assert guard.check(start).paused
        assert not guard.check(start + 121).paused
        guard.profiles.append(3)
        assert guard.check(start + 121).paused
        assert not guard.check(start + 242).paused
        first = sweep.state.data["owner"]["unreadable"]["2"]["expiry"]
        second = sweep.state.data["owner"]["unreadable"]["3"]["expiry"]
        assert first["started_at"] == start
        assert second["started_at"] == start + 121
    # The real fake CLI returns declared 404s for these idle drafts.
    assert not guard.check(start + 243).paused
    assert not sweep.state.data["owner"]["unreadable"]
    assert not sweep.state.data["infra"]
    with monkeypatch.context() as faults:
        unreadable_owner(sweep, faults, timeout=True)
        assert guard.check(start + 244).paused
        assert (
            sweep.state.data["owner"]["unreadable"]["2"]["wait_started_at"]
            == start + 244
        )


def _watched_owner(tmp_path: Path, listed: list[int], apps: dict[int, dict[str, str]]):
    """A guard over a Controller that lists ``listed`` and answers ``apps`` per profile."""
    state = State.load(tmp_path / "state.json")
    answers = {"listed": listed, "list_fails": False}

    def run(argv: Sequence[str], timeout: float) -> tuple[int, str, str]:
        if list(argv[-2:]) == ["profile", "list"]:
            if answers["list_fails"]:
                return 2, "", "HTTP 502: injected Controller restart"
            profiles = [{"number": n, "definition": None} for n in answers["listed"]]
            return 0, json.dumps({"profiles": profiles}), ""
        number = int(argv[argv.index("--profile") + 1])
        return 0, json.dumps(apps[number]), ""

    guard = OwnerGuard(Vonkctl("vonkctl", runner=run), state, hold_seconds=1800)
    return guard, state, answers


def _pass(guard: OwnerGuard, now: float):
    guard.refresh_listing()
    return guard.check(now)


FINISHED = {"id": "old", "state": "completed", "request_key": "k"}


def test_one_502_on_the_first_pass_is_not_a_preemption(tmp_path: Path) -> None:
    guard, state, answers = _watched_owner(tmp_path, [1], {1: FINISHED})
    answers["list_fails"] = True
    _pass(guard, 100.0)
    answers["list_fails"] = False
    status = _pass(guard, 200.0)
    assert not status.new_activity
    assert state.data["owner"]["hold_until"] == 0  # an old finished load is not news


def test_a_profile_created_mid_run_is_new_owner_activity(tmp_path: Path) -> None:
    guard, state, answers = _watched_owner(tmp_path, [1], {1: FINISHED, 2: FINISHED})
    _pass(guard, 100.0)
    answers["listed"] = [1, 2]
    _pass(guard, 200.0)
    assert state.data["owner"]["hold_until"] > 0


def test_an_unreadable_list_is_one_incident_and_one_event(tmp_path: Path) -> None:
    guard, state, answers = _watched_owner(tmp_path, [1, 2, 3], {})
    answers["list_fails"] = True
    for step in range(5):
        _pass(guard, 100.0 + step)
    assert list(state.data["infra"]) == ["owner-profiles"]
    assert len([e for e in state.data["events"] if "profile list" in e["message"]]) == 1

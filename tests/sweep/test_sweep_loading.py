"""Loading: progress is judged by the Controller, copies are not load time, a start is cold."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from sweep_fakes import GB, FakeModel, FakeRecipe, Gateway, _locked, make_sweep

from spark_sweep import policy, verdict
from spark_sweep.lifecycle import LifecycleState
from spark_sweep.policy import TimeoutPolicy
from spark_sweep.report import build_status
from spark_sweep.source_serving import (
    SourceEvent,
    SourceServing,
    Unserved,
    advance,
    unserved,
)
from spark_sweep.sweep_contract import ControllerWait, SweepWait, SweepWaitReason
from spark_sweep.verdict import Disposition, Progress, reply_disposition
from spark_sweep.vonkctl import Reply

# ----------------------------------------------------------------------------
# A load is judged by its progress, not by the clock; a load the sweep gives up is released first.


WINDOW = 600.0


@pytest.fixture
def gateway():
    gateway = Gateway()
    yield gateway
    gateway.stop()


def _entry(sweep, slug: str) -> dict[str, Any]:
    return sweep.state.recipes[f"vonk-forge/{slug}"]


def _timeouts() -> TimeoutPolicy:
    return TimeoutPolicy(
        first_start_seconds=WINDOW, floor_seconds=WINDOW, cap_seconds=WINDOW
    )


def _loads(fleet) -> list[float]:
    return [
        t
        for t, (profile, call) in zip(fleet.call_times, fleet.calls, strict=True)
        if profile == 90 and call[:3] == ("profile", "load", "--yes")
    ]


def test_a_load_that_keeps_progressing_past_the_stall_window_is_not_given_up(
    tmp_path: Path, gateway: Gateway
) -> None:
    slow = FakeRecipe("slow", load_seconds=4 * WINDOW, start_progress=True)
    sweep, fleet, _ = make_sweep(
        tmp_path, [slow], [FakeModel("m1")], gateway=gateway, timeouts=_timeouts()
    )
    assert sweep.run() == 0
    assert _entry(sweep, "slow")["status"] == "passed"
    assert not any(c[:2] == ("profile", "cancel") for _, c in fleet.calls)


def test_a_load_without_progress_for_the_stall_window_is_given_up(
    tmp_path: Path, gateway: Gateway
) -> None:
    stuck = FakeRecipe("stuck", load_seconds=10**6)
    sweep, fleet, _ = make_sweep(
        tmp_path, [stuck], [FakeModel("m1")], gateway=gateway, timeouts=_timeouts()
    )
    sweep.run()
    entry = _entry(sweep, "stuck")
    assert (entry["status"], entry["failure_class"]) == ("deferred", "timeout")
    assert 2 * WINDOW > entry["finished_at"] - _loads(fleet)[0] >= WINDOW
    assert any(c[:2] == ("profile", "cancel") for _, c in fleet.calls)


def test_a_given_up_lane_is_not_reused_until_its_workload_is_gone(
    tmp_path: Path, gateway: Gateway
) -> None:
    orphan = 400.0
    stuck = FakeRecipe(
        "a-stuck", load_seconds=10**6, memory=90 * GB, orphan_seconds=orphan
    )
    good = FakeRecipe("b-good", load_seconds=60, memory=90 * GB)
    sweep, fleet, _ = make_sweep(
        tmp_path,
        [stuck, good],
        [FakeModel("m1")],
        gateway=gateway,
        timeouts=_timeouts(),
    )
    fleet.sparks = fleet.sparks[:1]  # one lane: the next load needs the held Spark
    sweep.run()
    gave_up = _entry(sweep, "a-stuck")["finished_at"]
    assert _entry(sweep, "b-good")["status"] == "passed"
    assert _loads(fleet)[1] >= gave_up + orphan


def test_progress_is_what_the_controller_shows_moving_not_when_it_was_asked() -> None:

    def application(**progress):
        return {"state": "running", "progress": progress}

    base = application(
        child_progress={"phase": "start", "operation": {"observed_at": "t1"}}
    )
    later = application(
        child_progress={"phase": "start", "operation": {"observed_at": "t2"}}
    )
    moved = application(
        child_progress={"phase": "start", "operation": {"completed_items": 3}}
    )
    assert policy.activity(base) == policy.activity(later)
    assert policy.activity(base) != policy.activity(moved)

    def waiting(document):
        return verdict.application_signal(document).waiting_on is not None

    assert waiting(application(admission_pending=True))
    assert waiting({"state": "queued"})
    assert waiting({"state": "backoff"})
    assert not waiting(base)


def test_retries_and_timestamps_are_not_progress_but_bytes_are() -> None:

    def application(attempt, **operation):
        return {
            "state": "backoff" if attempt % 2 else "running",
            "updated_at": f"t{attempt}",
            "status_text": f"workload preparation is temporarily unavailable ({attempt})",
            "progress": {
                "attempt": attempt,
                "admission_attempt": attempt,
                "retry_due_at": f"t{attempt}",
                "current_label": f"retry {attempt}",
                "child_progress": {
                    "phase": "start",
                    "operation": {"last_progress_at": "t0", **operation},
                },
            },
        }

    stuck = {policy.activity(application(n)) for n in range(1, 35)}
    assert len(stuck) == 1  # 34 retries: the stall window runs out
    moving = {policy.activity(application(n, completed_bytes=n)) for n in range(1, 4)}
    assert len(moving) == 3  # bytes advance: the clock keeps restarting


def test_controller_last_progress_time_counts_as_progress() -> None:

    def application(stamp):
        return {
            "progress": {"child_progress": {"operation": {"last_progress_at": stamp}}}
        }

    assert policy.activity(application("t1")) != policy.activity(application("t2"))


# ----------------------------------------------------------------------------
# Time the sweep cannot observe the Controller is never load time.


def _blind_timeouts(seconds: float) -> TimeoutPolicy:
    return TimeoutPolicy(
        first_start_seconds=seconds, floor_seconds=seconds, cap_seconds=seconds
    )


def _outage(fleet, clock, code: str, detail: str, start: float, length: float):
    """Between start and start+length after now, every call but `update` fails."""
    begin = clock.now() + start
    real = fleet.runner

    def runner(argv, timeout):
        if begin <= clock.now() < begin + length and "update" not in argv:
            fleet.calls.append((None, tuple(argv[1:])))
            _, document = fleet._error(code, detail)
            return 2, json.dumps(document), ""
        return real(argv, timeout)

    fleet.runner = runner
    return fleet


def _make(tmp_path, gateway, recipe, limit):
    sweep, fleet, clock = make_sweep(
        tmp_path,
        [recipe],
        [FakeModel("m1")],
        gateway=gateway,
        timeouts=_blind_timeouts(limit),
    )
    return sweep, fleet, clock


def _run(sweep, fleet):
    sweep.vk.runner = _locked(fleet.runner)
    sweep.run()
    return sweep.state.recipes["vonk-forge/a"]


@pytest.mark.parametrize("code", ["http.502", "http.503", "http.504"])
def test_the_real_http_gateway_error_shape_is_a_wait(code: str) -> None:
    reply = Reply(
        (),
        2,
        {
            "error_type": "control_api",
            "code": code,
            "detail": "control API request failed",
            "http_status": int(code[-3:]),
            "source": "remote_rejection",
        },
        "",
    )
    assert reply_disposition(reply) is Disposition.WAIT


def test_http_502_and_503_are_infrastructure() -> None:
    for status in (502, 503):
        reply = Reply(
            (), 2, {"error_type": "control_api", "code": "x", "status": status}, ""
        )
        assert reply_disposition(reply) is Disposition.WAIT


@pytest.mark.parametrize(
    ("code", "detail"),
    [
        ("controller.transport_unavailable", "connection refused"),
        ("controller.unavailable", "HTTP 503"),
        (
            "controller.protocol_invalid",
            "control API response does not match the OpenAPI schema: 'install_partial' was unexpected",
        ),
    ],
)
def test_an_outage_during_a_load_does_not_fail_the_recipe(
    tmp_path: Path, gateway: Gateway, code: str, detail: str
) -> None:
    sweep, fleet, clock = _make(
        tmp_path, gateway, FakeRecipe("a", load_seconds=300), 600
    )
    _outage(fleet, clock, code, detail, start=100, length=3000)  # five times the limit
    entry = _run(sweep, fleet)
    assert entry["status"] == "passed", entry
    if code == "controller.protocol_invalid":
        assert any(
            "CLIENT MUST BE UPDATED" in e["message"] for e in sweep.state.data["events"]
        )
        assert any(c == ("update",) for _, c in fleet.calls)
        assert not any("--apply" in c for _, c in fleet.calls)


def test_a_genuine_not_serving_for_the_full_observed_limit_still_fails(
    tmp_path: Path, gateway: Gateway
) -> None:
    sweep, fleet, clock = _make(
        tmp_path, gateway, FakeRecipe("a", load_seconds=10**6), 600
    )
    # an outage in the middle does not excuse the rest: the limit still runs while observed
    _outage(
        fleet, clock, "controller.transport_unavailable", "down", start=100, length=2000
    )
    entry = _run(sweep, fleet)
    assert (entry["status"], entry["failure_class"]) == ("deferred", "timeout")
    assert entry["phase"] == "timeout"


# ----------------------------------------------------------------------------
# A load that copies and then waits learns a positive engine load time.
#
# A copying tick that also reported a wait was counted in both ``copy_seconds`` and
# ``waited_seconds``; ``learn()`` subtracts both, so every learned vLLM load time was 0.0
# and every no-progress window stayed at the floor.


def test_copy_ticks_are_not_also_counted_as_waited(tmp_path: Path) -> None:
    sweep, _, clock = make_sweep(tmp_path, [FakeRecipe("copy")], [FakeModel("m1")])
    key = "owned-copy"
    slot = {
        "request_key": key,
        "phase": "loading",
        "alias": "copy",
        "node_ids": [],
        "started_at": clock.now(),
        "last_tick": clock.now(),
        "deadline": clock.now() + 10_000,
    }
    wait = SweepWait(
        reason=SweepWaitReason.CONTROLLER_RETRY,
        controller=ControllerWait(reason="receipt-missing"),
    ).model_dump(mode="json")
    load = {
        "copying": True,
        "state": LifecycleState.RUNNING,
        "signal": {"signature": [1], "wait": wait},
    }
    sweep.state.data["loads"][key] = load
    clock.sleep(300)
    sweep._observe_load(slot, clock.now())  # 300 s of copying that also reports a wait
    load["copying"] = False
    load["signal"] = {"signature": [2], "wait": wait}
    clock.sleep(100)
    sweep._observe_load(slot, clock.now())  # 100 s of waiting only
    load["signal"] = {"signature": [3], "wait": None}
    clock.sleep(50)
    sweep._observe_load(slot, clock.now())  # 50 s of the engine itself starting
    assert slot["copy_seconds"] == 300
    assert slot["waited_seconds"] == 100
    # The engine's own load time, as the sweep learns it, is positive.
    assert sweep._engine_load_seconds(slot, clock.now()) == 50


def test_a_note_while_the_engine_starts_is_engine_load_time(tmp_path: Path) -> None:
    # The Controller's receipt-missing note rides the engine start; it holds nothing,
    # so a 510 GB load must not learn a few seconds.
    sweep, _, clock = make_sweep(tmp_path, [FakeRecipe("run")], [FakeModel("m1")])
    key = "owned-run"
    slot = {
        "request_key": key,
        "phase": "loading",
        "alias": "run",
        "node_ids": [],
        "started_at": clock.now(),
        "last_tick": clock.now(),
        "deadline": clock.now() + 10_000,
    }
    note = SweepWait(
        reason=SweepWaitReason.CONTROLLER_WAIT,
        controller=ControllerWait(reason="receipt-missing"),
    ).model_dump(mode="json")
    sweep.state.data["loads"][key] = {
        "state": LifecycleState.RUNNING,
        "signal": {"signature": [1], "wait": note},
    }
    sweep.documents[key] = {"progress": {"child_progress": {"phase": "start"}}}
    clock.sleep(900)
    sweep._observe_load(slot, clock.now())
    assert slot.get("waited_seconds", 0) == 0
    assert sweep._engine_load_seconds(slot, clock.now()) == 900


# ----------------------------------------------------------------------------
# Copying bytes to a Spark is not load time; a copy that stops is; a killed sweep adopts its load.


def _copy_entry(sweep, slug: str = "big") -> dict[str, Any]:
    return sweep.state.recipes[f"vonk-forge/{slug}"]


def _copy_timeouts(seconds: float = 600.0) -> TimeoutPolicy:
    return TimeoutPolicy(
        first_start_seconds=seconds, floor_seconds=seconds, cap_seconds=seconds
    )


# -- reading the progress document ----------------------------------------------------------
def test_copying_is_recognised_from_moving_bytes_or_the_operation_phase() -> None:
    copying = policy.distribution(
        {
            "progress": {
                "child_progress": {
                    "phase": "target-copy",
                    "bytes": 5,
                    "operation": {"completed_bytes": 9, "last_progress_at": "t1"},
                }
            }
        },
        previous_bytes=8,
    )
    assert copying.copying
    assert copying.phase == "target-copy"
    assert copying.signature == (9, "t1")
    by_operation = policy.distribution(
        {
            "progress": {
                "child_progress": {
                    "phase": "prepare",
                    "operation": {"phase": "copying", "completed_bytes": 4},
                }
            }
        }
    )
    assert by_operation.copying
    for phase in ("runtime-install", "start", "final-verify", "container-build"):
        moving = policy.distribution(
            {
                "progress": {
                    "child_progress": {
                        "phase": phase,
                        "operation": {"phase": "prepare"},
                    }
                }
            }
        )
        assert not moving.copying, phase
        assert moving.signature is None, phase
    assert not policy.distribution({}).copying


# -- the load timeout does not run while copying -----------------------------------------------
def test_a_healthy_copy_longer_than_the_load_timeout_is_not_failed(
    tmp_path: Path, gateway: Gateway
) -> None:
    big = FakeRecipe("big", copy_seconds=3000, load_seconds=200)
    sweep, _, _ = make_sweep(
        tmp_path,
        [big],
        [FakeModel("m1")],
        gateway=gateway,
        timeouts=_copy_timeouts(600),
    )
    assert sweep.run() == 0
    assert _copy_entry(sweep)["status"] == "passed"
    assert _copy_entry(sweep)["timings"]["load_s"] >= 3200  # it did take that long


def test_learned_timings_exclude_the_copy(tmp_path: Path, gateway: Gateway) -> None:
    big = FakeRecipe("big", copy_seconds=3000, load_seconds=200)
    sweep, _, _ = make_sweep(
        tmp_path,
        [big],
        [FakeModel("m1")],
        gateway=gateway,
        timeouts=_copy_timeouts(600),
    )
    sweep.run()
    ((_, seconds),) = sweep.state.data["learned"]["vllm"]
    assert 200 <= seconds < 400  # install and start only, not the 3000 s of copying


def test_the_limit_still_applies_once_the_bytes_are_in_place(
    tmp_path: Path, gateway: Gateway
) -> None:
    slow = FakeRecipe("big", copy_seconds=1000, load_seconds=10**6)
    sweep, fleet, _ = make_sweep(
        tmp_path,
        [slow],
        [FakeModel("m1")],
        gateway=gateway,
        timeouts=_copy_timeouts(600),
    )
    sweep.run()
    entry = _copy_entry(sweep)
    assert (entry["status"], entry["phase"], entry["failure_class"]) == (
        "deferred",
        "timeout",
        "timeout",
    )
    assert (
        "1000s of copying not counted" in entry["error"]
        or "of copying not counted" in entry["error"]
    )
    started = min(
        t
        for t, (p, c) in zip(fleet.call_times, fleet.calls, strict=True)
        if p == 90 and c[:3] == ("profile", "load", "--yes")
    )
    assert (
        entry["finished_at"] - started >= 1000 + 600
    )  # the copy first, then the 600 s limit


def test_a_copy_stall_keeps_retrying_until_copy_recovery(
    tmp_path: Path, gateway: Gateway
) -> None:
    stuck = FakeRecipe("big", copy_seconds=1000, copy_stalls=True)
    sweep, fleet, clock = make_sweep(
        tmp_path,
        [stuck],
        [FakeModel("m1")],
        gateway=gateway,
        timeouts=_copy_timeouts(600),
        copy_stall_seconds=600,
    )

    def recover(_now):
        if sweep.state.recipes.get(stuck.key, {}).get("attempts", 0) >= 4:
            fleet.recipes[stuck.key].copy_stalls = False

    clock.hooks.append(recover)
    sweep.run()
    entry = _copy_entry(sweep)
    assert entry["status"] == "passed"
    assert entry["attempts"] >= 4


def test_an_application_the_controller_holds_back_is_waited_for_not_a_load_timeout(
    tmp_path: Path, gateway: Gateway
) -> None:
    # Held for five load windows: a wait on the Controller never ages into a verdict.
    digest = "1" * 64
    held = FakeRecipe(
        "big", (digest,), content="a" * 64, blocked=True, blocked_for=3000
    )
    sweep, _, _ = make_sweep(
        tmp_path,
        [held],
        [FakeModel(digest)],
        gateway=gateway,
        timeouts=_copy_timeouts(600),
    )
    sweep.run()
    entry = _copy_entry(sweep)
    assert entry["status"] == "passed"
    assert not entry.get("failure_class")
    assert entry["attempts"] == 1  # the pass; the wait spent nothing


def test_blocked_seconds_are_not_load_time() -> None:
    document = {
        "progress": {
            "blockers": [
                {
                    "code": "run-switch.phase-retry",
                    "detail": "run.capacity_busy",
                    "severity": "warning",
                },
                {
                    "code": "run-switch.inventory-stale",
                    "detail": "old",
                    "severity": "error",
                },
                {
                    "code": "run-switch.something",
                    "detail": "brief hold",
                    "severity": "warning",
                },
            ]
        }
    }
    assert [b["code"] for b in policy.admission_blockers(document)] == [
        "run-switch.phase-retry",
        "run-switch.inventory-stale",
    ]
    assert policy.admission_blockers({"progress": {"blockers": []}}) == []
    assert policy.admission_blockers({}) == []


def test_a_copy_that_keeps_moving_is_never_stalled(
    tmp_path: Path, gateway: Gateway
) -> None:
    sweep, _, _ = make_sweep(
        tmp_path,
        [FakeRecipe("big", copy_seconds=5000)],
        [FakeModel("m1")],
        gateway=gateway,
        timeouts=_copy_timeouts(600),
        copy_stall_seconds=300,
    )
    sweep.run()
    assert _copy_entry(sweep)["status"] == "passed"


# -- results from the old rules ------------------------------------------------------------------
def test_a_load_timeout_recorded_under_the_old_rules_is_retried_once(
    tmp_path: Path, gateway: Gateway
) -> None:
    recipe = FakeRecipe("big", copy_seconds=1000, load_seconds=120)
    sweep, fleet, _ = make_sweep(
        tmp_path,
        [recipe],
        [FakeModel("m1")],
        gateway=gateway,
        timeouts=_copy_timeouts(600),
    )
    sweep.run()
    assert _copy_entry(sweep)["status"] == "passed"
    # As the old sweep left it: failed on a wall-clock timeout during the copy, no rules recorded.
    entry = _copy_entry(sweep)
    entry.update(
        status="failed",
        phase="timeout",
        failure_class="timeout",
        error="not serving after 3600s",
    )
    entry.pop("rules", None)
    sweep.state.data["schema"] = 1
    sweep.state.save()
    again, _, _ = make_sweep(
        tmp_path, [recipe], [FakeModel("m1")], fleet=fleet, timeouts=_copy_timeouts(600)
    )
    assert again.run() == 0
    assert _copy_entry(again)["status"] == "passed"
    assert any(
        "adopted " in row["message"]
        and "load-timeout rules changed: copying no longer counts" in row["message"]
        for row in again.state.data["events"]
    )
    rows = [row for row in again.log.entries() if row.get("step") == "requeue"]
    assert len(rows) == 1
    assert rows[0]["previous"]["status"] == "failed"


def test_a_timeout_under_the_new_rules_is_not_requeued_again(
    tmp_path: Path, gateway: Gateway
) -> None:
    slow = FakeRecipe("big", copy_seconds=0, load_seconds=10**6)
    sweep, fleet, _ = make_sweep(
        tmp_path,
        [slow],
        [FakeModel("m1")],
        gateway=gateway,
        timeouts=_copy_timeouts(300),
    )
    sweep.run()
    assert _copy_entry(sweep)["rules"] == policy.LOAD_RULES
    again, _, _ = make_sweep(
        tmp_path, [slow], [FakeModel("m1")], fleet=fleet, timeouts=_copy_timeouts(300)
    )
    again.run()
    assert not [
        x
        for x in (tmp_path / "results.jsonl").read_text().splitlines()
        if '"requeue"' in x
    ]


# -- killed mid-copy, restarted ----------------------------------------------------------------------
def test_a_sweep_killed_mid_copy_adopts_its_load_on_restart_and_passes(
    tmp_path: Path, gateway: Gateway
) -> None:
    big = FakeRecipe("big", copy_seconds=3000, load_seconds=200)
    sweep, fleet, clock = make_sweep(
        tmp_path,
        [big],
        [FakeModel("m1")],
        gateway=gateway,
        timeouts=_copy_timeouts(600),
    )
    start = clock.now()

    def sigkill(
        now: float,
    ) -> None:  # no cleanup runs: the state file is whatever the last pass saved
        if now - start >= 700:
            raise RuntimeError("SIGKILL")

    clock.hooks.append(sigkill)
    with pytest.raises(RuntimeError):
        sweep.run()
    saved = json.loads((tmp_path / "state.json").read_text())
    assert saved["slots"]["vonk-forge/big"]["phase"] == "loading"
    assert next(iter(saved["loads"].values()))["app_id"]
    application = next(iter(saved["loads"].values()))["app_id"]
    assert (
        fleet.apps[application]["state"] == "running"
    )  # still copying on the Controller

    clock.hooks.clear()
    clock.t += 1800  # the sweep is down for half an hour, longer than its load timeout
    calls_before = len(fleet.calls)
    again, _, _ = make_sweep(
        tmp_path, [big], [FakeModel("m1")], fleet=fleet, timeouts=_copy_timeouts(600)
    )
    assert again.run() == 0
    assert _copy_entry(again)["status"] == "passed"
    assert _copy_entry(again)["attempts"] == 1
    later = [c for _, c in fleet.calls[calls_before:]]
    assert not [
        c for c in later if c[:2] == ("profile", "cancel")
    ]  # it did not cancel the load
    assert not [
        c for c in later if c[:2] == ("profile", "add")
    ]  # nor place the recipe again
    loads = [c for c in later if c[:3] == ("profile", "load", "--yes")]
    assert len(loads) == 1  # only the final stop; no clearing load, no second placement
    assert any(
        "adopted an in-flight load of vonk-forge/big" in e["message"]
        for e in again.state.data["events"]
    )
    assert fleet.apps[application]["state"] == "succeeded"


# ----------------------------------------------------------------------------
# A Controller retry cannot conceal a copy that stopped moving.


@pytest.mark.parametrize("state", [LifecycleState.RUNNING, LifecycleState.BACKOFF])
def test_copy_retry_ages_by_real_progress_across_restart(
    tmp_path: Path, state: LifecycleState
) -> None:
    sweep, _, clock = make_sweep(tmp_path, [FakeRecipe("copy")], [FakeModel("m1")])
    key = "owned-copy"
    slot = {
        "request_key": key,
        "phase": "loading",
        "alias": "copy",
        "node_ids": [],
        "started_at": clock.now(),
        "deadline": clock.now() + 100,
    }
    load = {
        "copying": True,
        "state": state,
        "signal": {
            "signature": [123, "target-copy"],
            "wait": SweepWait(reason=SweepWaitReason.CONTROLLER_RETRY).model_dump(
                mode="json"
            ),
        },
    }
    sweep.state.data["loads"][key] = load
    assert sweep._observe_load(slot, clock.now()) is Progress.PROGRESSING
    clock.sleep(sweep.cfg.copy_stall_seconds + 1)
    # The persisted watch survives a resumed sweep; neither retry timing nor
    # resetting last_tick is evidence that another byte was transferred.
    sweep.state.slots["vonk-forge/copy"] = slot
    sweep.state.save()
    resumed, _, _ = make_sweep(tmp_path, [], [])
    restored = resumed.state.slots["vonk-forge/copy"]
    assert resumed._observe_load(restored, clock.now()) is Progress.STALLED
    load = resumed.state.data["loads"][key]
    load["signal"]["signature"][0] += 1
    assert resumed._observe_load(restored, clock.now()) is Progress.PROGRESSING


def test_stalled_copy_retry_releases_and_requeues_instead_of_holding_lane(
    tmp_path: Path,
) -> None:

    # Real content identities: the held-receipt check compares them.
    stuck = FakeRecipe(
        "copy",
        ("1" * 64,),
        content="a" * 64,
        copy_seconds=2000,
        copy_stalls=True,
    )
    sweep, fleet, clock = make_sweep(tmp_path, [stuck], [FakeModel("1" * 64)])
    original = sweep.vk.runner

    def retrying(argv, timeout):
        code, out, err = original(argv, timeout)
        document = json.loads(out)
        if (
            isinstance(document, dict)
            and document.get("progress", {}).get("child_progress", {}).get("phase")
            == "target-copy"
        ):
            document["next_attempt_at"] = "2026-10-20T15:49:17Z"
        return code, json.dumps(document), err

    sweep.vk.runner = retrying
    for _ in range(200):
        sweep.tick()
        if any(c[:2] == ("profile", "cancel") for _, c in fleet.calls):
            break
        clock.sleep(sweep.cfg.poll_seconds)
    else:
        raise AssertionError("the retried copy held its lane beyond the stall window")
    rows = [
        json.loads(line)
        for line in (tmp_path / "results.jsonl").read_text().splitlines()
    ]
    assert any(row.get("failure_class") == "copy-stalled" for row in rows)
    assert sweep.state.entry(stuck.key)["status"] != LifecycleState.FAILED


def test_copy_status_shows_the_enforced_inactivity_window(tmp_path: Path) -> None:

    job = FakeRecipe("copy", copy_seconds=3000)
    sweep, _, clock = make_sweep(tmp_path, [job], [FakeModel("m1")])
    sweep.refresh_catalog()
    for _ in range(100):
        sweep.tick()
        slot = sweep.state.slots.get(job.key)
        if slot is not None and slot.get("copying"):
            break
        clock.sleep(sweep.cfg.poll_seconds)
    else:
        raise AssertionError("never observed the copy")
    clock.sleep(123)
    lanes = [
        item
        for items in build_status(sweep)["lanes"].values()
        for item in items
        if item["recipe"] == job.key
    ]
    assert lanes
    assert all(lane["limit_s"] == sweep.cfg.copy_stall_seconds for lane in lanes)
    assert all(lane["elapsed_s"] == 123 for lane in lanes)


# ----------------------------------------------------------------------------
# A test load is a cold start: an identical running run is cleared first, never kept and renamed.
#
# vonk-forge #2112 makes a profile load keep a run whose execution identity matches an
# assignment and only rename it. A kept run has no startup peak and no real load, so the
# sweep clears it (its existing clearing load) before loading the recipe it tests.


OWNER_GLM = {
    "alias": "owner-glm",
    "recipe": "vonk-forge/glm",
    "run_id": "run-owner",
    "node_ids": ["spk_a"],
    "ready": True,
}


def test_an_identical_running_run_is_cleared_and_the_recipe_starts_cold(
    tmp_path: Path, gateway: Gateway
) -> None:
    recipes = [FakeRecipe("glm", local="cached", memory=20 * GB)]
    sweep, fleet, clock = make_sweep(
        tmp_path, recipes, [FakeModel("m1", local="cached")], gateway=gateway
    )
    # The sweep already took the fleet over; the owner then brought the same recipe up.
    sweep.state.data["took_over"] = True
    fleet.runs.append(dict(OWNER_GLM))
    renamed: list[str] = []
    clock.hooks.append(
        lambda _now: renamed.extend(
            r["alias"]
            for r in fleet.runs
            if r["run_id"] == "run-owner" and r["alias"] != "owner-glm"
        )
    )

    _tick_until_done(sweep, clock)

    assert sweep.state.recipes["vonk-forge/glm"]["status"] == "passed"
    assert not any(r["run_id"] == "run-owner" for r in fleet.runs)
    assert any("review would keep a running" in e for e in _events(sweep))
    assert not renamed  # the owner's run was never kept under the sweep's name


def _rows(tmp_path: Path) -> list[dict[str, Any]]:
    path = tmp_path / "results.jsonl"
    lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
    return [json.loads(line) for line in lines]


def test_a_run_that_outlives_the_clearing_is_waited_for_and_others_proceed(
    tmp_path: Path, gateway: Gateway
) -> None:
    recipes = [
        FakeRecipe("glm", local="cached", memory=20 * GB),
        FakeRecipe("other", local="cached", memory=20 * GB),
    ]
    sweep, fleet, clock = make_sweep(
        tmp_path,
        recipes,
        [FakeModel("m1", local="cached")],
        gateway=gateway,
        only=("glm", "other"),
    )
    # The fleet was taken over and the owner's run was cleared once: the clearing was
    # submitted for exactly this run (decided for its run id), and the run is still there.
    sweep.state.data.update(
        took_over=True, cleared_for=["run-owner"], cleared_by="submitted-clearing"
    )
    fleet.runs.append(dict(OWNER_GLM))
    sweep.preflight()
    sweep.refresh_catalog()

    for _ in range(40):  # run()'s own ticks, until the lanes and the wait are in place
        sweep.tick()
        if "vonk-forge/other" in sweep.state.slots:
            break
        clock.sleep(sweep.cfg.poll_seconds)

    rows = {r["recipe"]: r for r in _rows(tmp_path)}
    waited = rows["vonk-forge/glm"]
    assert waited["disposition"] == "wait"
    assert "outlived a clearing: owner-glm" in waited["reason"]
    glm = sweep.state.recipes["vonk-forge/glm"]
    assert glm.get("attempts", 0) == 0
    assert glm["defer_until"] > clock.now()
    assert "vonk-forge/glm" not in sweep.state.slots
    assert "vonk-forge/other" in sweep.state.slots  # an independent recipe is admitted
    assert not any(r["alias"] == "glm" for r in fleet.runs)  # never kept under its name


def test_a_later_run_of_the_same_recipe_is_a_new_holder_and_is_cleared_again(
    tmp_path: Path, gateway: Gateway
) -> None:
    recipes = [FakeRecipe("glm", local="cached", memory=20 * GB)]
    sweep, fleet, clock = make_sweep(
        tmp_path, recipes, [FakeModel("m1", local="cached")], gateway=gateway
    )
    # An earlier clearing was for another run; this run (a new id) was never cleared.
    sweep.state.data.update(
        took_over=True, cleared_for=["run-earlier"], cleared_by="old-clearing"
    )
    fleet.runs.append(dict(OWNER_GLM))
    sweep.preflight()
    sweep.refresh_catalog()

    for _ in range(3):
        sweep.tick()
        clock.sleep(sweep.cfg.poll_seconds)

    assert any("review would keep" in e for e in _events(sweep))
    assert sweep.state.data["cleared_for"] == ["run-owner"]
    assert not any("outlived" in str(r.get("reason")) for r in _rows(tmp_path))


def test_another_recipes_run_on_the_lanes_sparks_does_not_trigger_the_clearing(
    tmp_path: Path, gateway: Gateway
) -> None:
    recipes = [
        FakeRecipe("glm", local="cached", memory=20 * GB),
        FakeRecipe("other", local="cached", memory=20 * GB),
    ]
    sweep, fleet, clock = make_sweep(
        tmp_path, recipes, [FakeModel("m1", local="cached")], gateway=gateway
    )
    sweep.state.data["took_over"] = True
    fleet.runs.append(dict(OWNER_GLM, recipe="vonk-forge/other", alias="owner-x"))

    _tick_until_done(sweep, clock)

    assert not any("review would keep" in e for e in _events(sweep))
    assert {e["status"] for e in sweep.state.recipes.values()} == {"passed"}


def _tick_until_done(sweep, clock) -> None:
    """run()'s own ticks without its startup, so the test's took_over setup stands."""
    sweep.preflight()
    sweep.refresh_catalog()
    for _ in range(200):
        sweep.tick()
        if sweep.done():
            return
        clock.sleep(sweep.cfg.poll_seconds)


def _events(sweep) -> list[str]:
    return [str(e) for e in sweep.state.data.get("events", [])]


# ----------------------------------------------------------------------------
# A route the platform is still publishing is waited for, not failed.


def _smoking(tmp_path: Path):
    sweep, fleet, clock = make_sweep(
        tmp_path,
        [FakeRecipe("a", local="cached", copy_seconds=9000)],
        [FakeModel("m1", local="cached")],
    )
    sweep.preflight()
    sweep.refresh_catalog()
    sweep.queue = list(sweep.recipes)
    sweep.cached_models = sweep._cached_models()
    sweep.schedule(clock.now())
    key = next(iter(sweep.state.slots))
    slot = sweep.state.slots[key]
    slot.update(phase="smoking", run_id="run-1", ready_at=clock.now())
    return sweep, fleet, clock, key, slot


def _unpublished(slot) -> dict[str, Any]:
    return {"assignments": [{"alias": slot["alias"], "state": "unavailable"}]}


def test_endpoint_published_later_proceeds_to_smoke(tmp_path: Path) -> None:
    sweep, fleet, clock, key, slot = _smoking(tmp_path)
    fleet.observations.append((("profile", "endpoint"), 0, _unpublished(slot)))
    sweep._submit_smoke(key, slot)
    assert key not in sweep.futures
    assert slot["phase"] == "smoking"
    assert slot["smoke_not_before"] > clock.now()
    sweep._advance_smoking(key, slot)  # too early: not asked again
    assert key not in sweep.futures
    clock.t = slot["smoke_not_before"]
    sweep._advance_smoking(key, slot)
    assert key in sweep.futures
    assert slot["phase"] == "smoking"


def test_an_endpoint_the_controller_has_not_published_is_waited_for_not_failed(
    tmp_path: Path,
) -> None:
    sweep, fleet, clock, key, slot = _smoking(tmp_path)
    clock.t += 24 * 3600.0  # past the old 1800 s publication cap
    fleet.observations.append((("profile", "endpoint"), 0, _unpublished(slot)))
    sweep._submit_smoke(key, slot)
    assert key not in sweep.futures
    assert slot["phase"] == "finished"
    assert not sweep.state.entry(key).get("attempts")
    assert sweep.state.entry(key)["not_before"] > clock.now()
    assert "unavailable" in sweep.state.entry(key)["wait_deferral"]["wait"]["detail"]


# ----------------------------------------------------------------------------
# A sweep started before the Controller serves its source waits for it, then tests it.
#
# Recorded 2026-11-08: recipes main refreshed three proven recipes in place. A run
# started after the publish workflow succeeded but before the Controller imported the
# release read the old catalog, found every recipe Working and exited 0 having tested
# nothing.


KEY = "vonk-forge/good"


OLD = "c" * 64


NEW = "d" * 64


def _serving_rows(tmp_path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in (tmp_path / "results.jsonl").read_text().splitlines()
    ]


def test_a_refreshed_proven_recipe_waits_for_the_catalog_then_is_retested(
    tmp_path: Path, gateway: Gateway
) -> None:
    recipes = [FakeRecipe("good", ("1" * 64,), content=OLD)]
    models = [FakeModel("1" * 64)]
    first, fleet, _ = make_sweep(tmp_path, recipes, models, gateway=gateway)
    assert first.run() == 0
    assert first.state.recipes[KEY]["status"] == "passed"
    adds_before = len([c for p, c in fleet.calls if c[:2] == ("profile", "add")])

    # The source refreshed the recipe in place; the Controller still serves the old content.
    sweep, _, clock = make_sweep(
        tmp_path, recipes, models, fleet=fleet, authored={KEY: NEW}
    )
    start = clock.now()
    before_import: list[tuple[bool, int, tuple[Unserved, ...]]] = []

    def import_release(now: float) -> None:
        if now - start >= 600 and not before_import:
            adds = len([c for p, c in fleet.calls if c[:2] == ("profile", "add")])
            before_import.append((sweep.done(), adds, sweep.unserved_recipes))
            fleet.recipes[KEY].content = NEW
        if now - start >= 20_000:
            raise AssertionError("the sweep never finished after the import")

    clock.hooks.append(import_release)
    assert sweep.run() == 0

    # Before the import: not done, nothing loaded, and the wait names the recipe.
    assert before_import, "the run ended before the catalog served its source"
    done, adds, waiting = before_import[0]
    assert not done
    assert adds == adds_before
    assert waiting == (Unserved(KEY, OLD, NEW),)
    # After the import: the proven recipe moved, so it is re-checked on the new content.
    entry = sweep.state.recipes[KEY]
    assert entry["status"] == "passed"
    assert entry["content_sha256"] == NEW
    rows = _serving_rows(tmp_path)
    catalog = [
        r["status"] for r in rows if r["step"] == "catalog" and "recipe" not in r
    ]
    assert catalog == ["waiting", "served"]
    requeue = [r for r in rows if r.get("recipe") == KEY and r["step"] == "requeue"]
    assert requeue
    assert requeue[-1]["reason"] == "passed-on-older-revision"
    assert sweep.source_serving is SourceServing.SERVED


def _first_load_at(fleet) -> float:
    return next(
        t
        for t, (_, c) in zip(fleet.call_times, fleet.calls, strict=False)
        if c[:2] == ("profile", "add")
    )


def _guard(clock, start: float) -> None:
    def hang(now: float) -> None:
        if now - start >= 20_000:
            raise AssertionError("the sweep never finished")

    clock.hooks.append(hang)


def test_a_source_the_catalog_never_serves_is_waited_for_within_the_bound_only(
    tmp_path: Path, gateway: Gateway
) -> None:
    sweep, fleet, clock = make_sweep(
        tmp_path,
        [FakeRecipe("good", ("1" * 64,), content=OLD)],
        [FakeModel("1" * 64)],
        gateway=gateway,
        authored={KEY: NEW},
        restore_owner=2,
    )
    start = clock.now()
    _guard(clock, start)
    assert sweep.run() == 0

    # Nothing loaded within the bound; after it, the served content was tested.
    assert _first_load_at(fleet) >= start + sweep.cfg.source_wait_seconds
    entry = sweep.state.recipes[KEY]
    assert entry["status"] == "passed"
    assert entry["content_sha256"] == OLD
    rows = [
        r
        for r in _serving_rows(tmp_path)
        if r["step"] == "catalog" and "recipe" not in r
    ]
    assert [r["status"] for r in rows] == ["waiting", "wait-expired"]
    expired = rows[-1]
    assert expired["code"] == "sweep.wait_budget_exhausted"
    assert expired["unserved"] == [{"recipe": KEY, "served": OLD, "authored": NEW}]
    assert expired["wait_expiry"]["wait"]["reason"] == "catalog source"
    assert "CATALOG DOES NOT SERVE THE SOURCE" in sweep.source_alert
    # The run finished as usual: the owner's profile was loaded back last.
    last = [(p, c) for p, c in fleet.calls if c[:2] == ("profile", "load")][-1]
    assert last[0] == 2


def test_a_new_library_that_leaves_the_recipe_unchanged_keeps_it_waiting(
    tmp_path: Path, gateway: Gateway
) -> None:
    sweep, fleet, clock = make_sweep(
        tmp_path,
        [FakeRecipe("good", ("1" * 64,), content=OLD)],
        [FakeModel("1" * 64)],
        gateway=gateway,
        authored={KEY: NEW},
    )
    start = clock.now()
    seen: list[tuple[bool, int]] = []

    def releases(now: float) -> None:
        if now - start >= 120 and fleet.library_commit == "lib-commit-1":
            fleet.library_commit = "lib-commit-2"  # an unrelated release: same digest
        if now - start >= 600 and not seen:
            adds = len([c for _, c in fleet.calls if c[:2] == ("profile", "add")])
            seen.append((sweep.done(), adds))
            fleet.recipes[KEY].content = NEW  # the release with the source arrives
            fleet.library_commit = "lib-commit-3"

    clock.hooks.append(releases)
    _guard(clock, start)
    assert sweep.run() == 0

    assert seen == [(False, 0)]  # still waiting across the unrelated release
    entry = sweep.state.recipes[KEY]
    assert entry["status"] == "passed"
    assert entry["content_sha256"] == NEW
    rows = [
        r
        for r in _serving_rows(tmp_path)
        if r["step"] == "catalog" and "recipe" not in r
    ]
    assert [r["status"] for r in rows] == ["waiting", "served"]
    assert not sweep.source_alert


def test_the_source_state_machine_and_what_is_judged() -> None:
    states, events = SourceServing, SourceEvent
    assert advance(states.UNREAD, events.UNSERVED_PASS) is states.UNSERVED
    assert advance(states.UNREAD, events.SERVED_PASS) is states.SERVED
    assert advance(states.UNSERVED, events.UNSERVED_PASS) is states.UNSERVED
    for ending in (events.SERVED_PASS, events.WAIT_EXPIRED):
        assert advance(states.UNSERVED, ending) is states.SERVED
    # Once following the catalog, newer library content is tested, never awaited.
    for event in events:
        assert advance(states.SERVED, event) is states.SERVED
    # A recipe on one side only, or outside --only, is not a difference.
    assert unserved(
        {KEY: OLD, "vonk-forge/listed-only": OLD, "vonk-forge/other": OLD},
        {KEY: NEW, "vonk-forge/source-only": NEW, "vonk-forge/other": NEW},
        lambda key: key != "vonk-forge/other",
    ) == (Unserved(KEY, OLD, NEW),)


def test_a_restart_continues_the_source_wait_budget(
    tmp_path: Path, gateway: Gateway
) -> None:
    recipes = [FakeRecipe("good", ("1" * 64,), content=OLD)]
    models = [FakeModel("1" * 64)]
    sweep, fleet, clock = make_sweep(
        tmp_path, recipes, models, gateway=gateway, authored={KEY: NEW}
    )
    sweep.preflight()
    for _ in range(5):
        sweep.tick()
        sweep.observe_source_wait()
        clock.sleep(10)
    assert sweep.source_serving is SourceServing.UNSERVED
    started = sweep.source_watch["wait_started_at"]
    sweep.state.save()

    again, _, _ = make_sweep(
        tmp_path, recipes, models, fleet=fleet, authored={KEY: NEW}
    )
    assert again.source_watch["wait_started_at"] == started


def test_only_that_matches_no_recipe_is_an_error_not_a_clean_exit(
    tmp_path: Path, gateway: Gateway
) -> None:
    recipes = [FakeRecipe("good", ("1" * 64,), content=OLD)]
    sweep, _, _ = make_sweep(
        tmp_path, recipes, [FakeModel("1" * 64)], gateway=gateway, only=("typo",)
    )
    with pytest.raises(RuntimeError, match="--only typo matches no recipe"):
        sweep.run()


def test_a_restart_with_other_authored_content_waits_again(
    tmp_path: Path, gateway: Gateway
) -> None:
    recipes = [FakeRecipe("good", ("1" * 64,), content=OLD)]
    models = [FakeModel("1" * 64)]
    sweep, fleet, clock = make_sweep(
        tmp_path, recipes, models, gateway=gateway, authored={KEY: NEW}
    )
    sweep.preflight()
    for _ in range(5):
        sweep.tick()
        sweep.observe_source_wait()
        clock.sleep(10)
    assert "wait_started_at" in sweep.source_watch
    sweep.state.save()

    newer = "e" * 64  # the source checkout moved on while the sweep was down
    again, _, _ = make_sweep(
        tmp_path, recipes, models, fleet=fleet, authored={KEY: newer}
    )
    again.preflight()
    again.tick()
    assert again.source_serving is SourceServing.UNSERVED
    assert again.source_watch.get("wait_started_at") != sweep.source_watch.get(
        "wait_started_at"
    )


def test_watch_mode_keeps_polling_when_only_matches_nothing_yet(
    tmp_path: Path, gateway: Gateway
) -> None:
    recipes = [FakeRecipe("good", ("1" * 64,), content=OLD)]
    sweep, _, clock = make_sweep(
        tmp_path,
        recipes,
        [FakeModel("1" * 64)],
        gateway=gateway,
        only=("not-yet-published",),
        watch_seconds=60.0,
    )
    start = clock.now()

    def stop_later(now: float) -> None:
        if now - start >= 600:
            raise KeyboardInterrupt

    clock.hooks.append(stop_later)
    assert sweep.run() == 130  # interrupted while still watching, no --only error


def test_a_recipe_the_older_source_lacks_is_held_per_row_on_any_pass(
    tmp_path: Path, gateway: Gateway
) -> None:
    newer = "vonk-forge/newer"
    sweep, _, _ = make_sweep(
        tmp_path,
        [FakeRecipe("good", ("1" * 64,), content=OLD)],
        [FakeModel("1" * 64)],
        gateway=gateway,
    )
    assert sweep.run() == 0
    assert sweep.catalog_loaded
    # A later pass lists a recipe merged since this sweep's source was taken.
    sweep.recipes[newer] = replace(sweep.recipes[KEY], key=newer)
    sweep.state.recipes[newer] = {"status": "pending"}
    assert [r.key for r in sweep.pending()] == []
    assert not sweep._open(newer)
    authored = {**sweep.authored, newer: NEW}
    sweep.authored = authored  # a restart from a newer source authors it
    assert [r.key for r in sweep.pending()] == [newer]


def test_the_status_page_names_recipes_the_older_source_lacks(
    tmp_path: Path, gateway: Gateway
) -> None:
    newer = "vonk-forge/newer"
    sweep, _, _ = make_sweep(
        tmp_path,
        [FakeRecipe("good", ("1" * 64,), content=OLD)],
        [FakeModel("1" * 64)],
        gateway=gateway,
    )
    assert sweep.run() == 0
    # A recipe merged after this sweep's source was taken: pending, never planned.
    sweep.recipes[newer] = replace(sweep.recipes[KEY], key=newer)
    sweep.state.recipes[newer] = {"status": "pending"}
    sweep._observe_source_behind()  # what each complete library pass runs
    assert any(newer in alert for alert in build_status(sweep)["alerts"])

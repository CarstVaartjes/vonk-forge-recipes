"""Recovery: platform observations release lanes without blame; saved-state fault injection."""

from __future__ import annotations

import importlib
import importlib.util
import io
import itertools
import json
import sys
import threading
import time
import urllib
import urllib.error
from concurrent.futures import Future
from contextlib import AbstractContextManager
from dataclasses import replace
from email.message import Message
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from urllib.error import HTTPError

import pytest
from repo_root import FIXTURES, ROOT
from sweep_fakes import FakeModel, FakeRecipe, Gateway, make_sweep

from spark_sweep import policy, verdict
from spark_sweep.auth_contract import SmokeAuthClass
from spark_sweep.fanout import DaemonExecutor
from spark_sweep.identity import content_identity
from spark_sweep.lifecycle import ACTIVE, LifecycleState
from spark_sweep.owner import OwnerStatus
from spark_sweep.policy import RECIPE_FAILURE_CODES
from spark_sweep.prefetch import DOWNLOAD_STALL_SECONDS
from spark_sweep.record_contract import RecipeVerdict
from spark_sweep.report import build_status
from spark_sweep.smoke import HttpConfig, SmokeResult, _transport_failure, stream_probe
from spark_sweep.state import ResultsLog, State
from spark_sweep.sweep_contract import (
    SweepSlotPhase,
    SweepStorageCode,
    SweepStorageWait,
    SweepWait,
    SweepWaitCode,
    SweepWaitReason,
)
from spark_sweep.sweep_support import RETEST_SECONDS
from spark_sweep.verdict import (
    REQUEST_REFUSAL_HTTP,
    STALLED_CODE,
    TEMPORARY_HTTP,
    Disposition,
    disposition,
    reply_disposition,
)
from spark_sweep.vonkctl import Reply, VonkctlError

# ----------------------------------------------------------------------------
# Platform observations release lanes without blame and admit fresh requests.


# One status of each class the sweep branches on (verdict.py's sets, 401) and the rest.
@pytest.mark.parametrize(
    "status", sorted({100, 200, 401, 404, 500, *REQUEST_REFUSAL_HTTP, *TEMPORARY_HTTP})
)
def test_every_http_error_preserves_the_request_until_canonical_recovery(
    tmp_path: Path, status: int
) -> None:
    sweep, fleet, clock = make_sweep(tmp_path, [FakeRecipe("a")], [FakeModel("m1")])
    sweep.refresh_catalog()
    recipe = next(iter(sweep.recipes.values()))
    document = {
        "error_type": "control_api",
        "code": f"http.{status}",
        "status": status,
        "detail": "Controller response",
    }
    fleet.observations.append((("recipe", "download"), 2, document))
    sweep.prefetcher._request(recipe, "model")
    assert sweep.state.status(recipe.key) == "pending"
    assert not sweep.state.entry(recipe.key).get("attempts")
    original = dict(sweep.state.downloads[recipe.key])
    assert original["state"] == "observing"
    assert not original.get("operation_id")
    fleet.observations.append((("recipe", "progress"), 2, document))
    sweep.prefetcher._poll()
    assert sweep.state.downloads[recipe.key]["request_key"] == original["request_key"]
    assert not [call for _, call in fleet.calls if call[:2] == ("recipe", "download")][
        1:
    ]
    clock.sleep(60)
    sweep.prefetcher._poll()  # actual native absence authorizes only same-key replay
    record = sweep.state.downloads[recipe.key]
    assert record["state"] == "running"
    assert record["request_key"] == original["request_key"]
    assert record["attempt"] == original["attempt"] == 1
    assert record["started_at"] == original["started_at"]
    assert not sweep.state.entry(recipe.key).get("attempts")
    requests = [
        call[-1] for _, call in fleet.calls if call[:2] == ("recipe", "download")
    ]
    assert requests == [original["request_key"], original["request_key"]]


@pytest.mark.parametrize("field", ["status", "status_code", "http_status"])
@pytest.mark.parametrize("status", [401, 403, 404, 409, 429, 500, 502, 503, 504])
def test_http_status_overrides_recipe_code(field: str, status: int) -> None:
    for code in RECIPE_FAILURE_CODES:
        assert (
            reply_disposition(Reply((), 2, {"code": code, field: str(status)}, ""))
            is Disposition.WAIT
        )


@pytest.mark.parametrize(
    "code",
    [
        "controller.unavailable",
        "controller.invalid_request",
        "controller.protocol_invalid",
        "controller.transport_timeout",
        "profile.busy",
        "unknown",
    ],
)
def test_platform_codes_do_not_become_recipe_faults(code: str) -> None:
    reply = Reply(
        (), 2, {"code": code, "detail": "dockerfile.heredoc_forbidden: prose"}, ""
    )
    assert reply_disposition(reply) is Disposition.WAIT


def test_legacy_load_adopted_without_changing_request_identity(tmp_path: Path) -> None:
    path = tmp_path / "state.json"
    original = State(path)
    original.data["schema"] = 1
    original.data["load"] = {
        "request_key": "old",
        "app_id": "app-old",
        "state": "observing",
    }
    original.save()
    adopted = State.load(path)
    assert adopted.data["loads"] == {"old": original.data["load"]}
    adopted.save()
    assert "load" not in json.loads(path.read_text())


@pytest.mark.parametrize("word", sorted(ACTIVE | {"unexpected-state"}))
def test_all_active_download_states_keep_polling(tmp_path: Path, word: str) -> None:
    sweep, fleet, clock = make_sweep(tmp_path, [FakeRecipe("a")], [FakeModel("m1")])
    sweep.refresh_catalog()
    recipe = next(iter(sweep.recipes.values()))
    sweep.prefetcher._request(recipe, "model")
    record = sweep.state.downloads[recipe.key]
    record["state"] = word
    op = record["operation_id"]
    fleet.observations.append(
        (("recipe", "progress"), 0, {"id": op, "state": "succeeded", "progress": {}})
    )
    sweep.prefetcher._poll()
    assert record["state"] == "succeeded"
    assert record["observed_at"] == clock.now()


@pytest.mark.parametrize("reason", ["needs-operator", "unreadable"])
def test_download_wait_preserves_owned_request_without_cancellation(
    tmp_path: Path, reason: str
) -> None:
    sweep, fleet, clock = make_sweep(tmp_path, [FakeRecipe("a")], [FakeModel("m1")])
    sweep.refresh_catalog()
    recipe = next(iter(sweep.recipes.values()))
    sweep.prefetcher._request(recipe, "model")
    record = sweep.state.downloads[recipe.key]
    old_key = record["request_key"]
    if reason == "needs-operator":
        waits = {"id": record["operation_id"], "state": reason, "progress": {}}
        for _ in range(3):
            fleet.observations.append((("recipe", "progress"), 0, dict(waits)))
            sweep.prefetcher._poll()
            clock.t += sweep.prefetcher.config.retry_cooldown
        # The typed state stays, holds no slot, survives a restart and is logged once.
        assert sweep.prefetcher._in_flight(sweep.recipes, {}) == (0, 0)
        record["kind"] = "image"
        assert sweep.prefetcher._in_flight(sweep.recipes, {}) == (0, 0)
        sweep.state.save()
        assert State.load(sweep.state.path).downloads[recipe.key]["state"] == reason
        events = [e["message"] for e in sweep.state.data["events"]]
        assert sum("download.needs-operator" in message for message in events) == 1
        assert not sweep.done()
    else:
        # The same progress twice, a whole stall window apart: the work itself is silent.
        stuck = {
            "id": record["operation_id"],
            "state": "running",
            "progress": {"completed_bytes": 7},
        }
        fleet.observations.append((("recipe", "progress"), 0, dict(stuck)))
        sweep.prefetcher._poll()
        clock.t += DOWNLOAD_STALL_SECONDS + 1
        record["next_check"] = 0
        fleet.observations.append((("recipe", "progress"), 0, dict(stuck)))
        sweep.prefetcher._poll()
    assert record["state"] == (
        reason if reason == "needs-operator" else LifecycleState.OBSERVING
    )
    assert sweep.state.status(recipe.key) == "pending"
    clock.t += sweep.prefetcher.config.retry_cooldown
    sweep.prefetcher.pause_until = 0
    assert not sweep.prefetcher._can_request(recipe, clock.now())
    fleet.observations.append(
        (("recipe", "progress"), 0, {"id": record["operation_id"], "state": "running"})
    )
    sweep.prefetcher._poll()
    assert record["state"] == "running"
    assert record["request_key"] == old_key
    assert not any(call[:2] == ("recipe", "cancel") for _, call in fleet.calls)


def _loading(tmp_path: Path):
    sweep, fleet, clock = make_sweep(
        tmp_path,
        # Real content identities: the held-receipt check compares them.
        [
            FakeRecipe(
                "a", ("1" * 64,), content="a" * 64, local="cached", copy_seconds=9000
            )
        ],
        [FakeModel("1" * 64, local="cached")],
    )
    sweep.preflight()
    sweep.refresh_catalog()
    sweep.queue = list(sweep.recipes)
    sweep.cached_models = sweep._cached_models()
    sweep.observe_platform()  # a load starts on a known Controller release
    sweep.schedule(clock.now())
    return sweep, fleet, clock


@pytest.mark.parametrize("reason", ["needs-operator", "queued", "gate"])
def test_a_controller_hold_releases_the_local_lane_without_ending_remote_work(
    tmp_path: Path, reason: str
) -> None:
    sweep, fleet, clock = _loading(tmp_path)
    # The lane window and the Controller's alarm are under test, not the sweep's own
    # no-progress bound (test_sweep_receipts.py): no observation spans the window.
    sweep.cfg.held_stall_seconds = 10**9
    load = next(iter(sweep.state.data["loads"].values()))
    _hold(fleet, load)
    held = {
        "needs-operator": {"state": "needs-operator", "status_reason": "operator"},
        "queued": {"state": "queued", "next_attempt_at": "2026-10-13T00:00:00Z"},
        "gate": {
            "state": "backoff",
            "blockers": [
                {
                    "code": "model.deletion_in_progress",
                    "severity": "error",
                    "detail": "gate held",
                }
            ],
        },
    }[reason]
    clock.t = sweep.state.slots["vonk-forge/a"]["deadline"] + 1
    fleet.observations.append(
        (("profile", "progress"), 0, {"id": load["app_id"], **held})
    )
    sweep.advance_slots(clock.now())
    if reason != "needs-operator":
        # The Controller still works the bound receipt behind its own wait: the
        # local window alone keeps the lane; its stall alarm releases it.
        assert sweep.state.slots["vonk-forge/a"]["phase"] == "loading"
        alarm = {"code": STALLED_CODE, "severity": "error", "detail": "x"}
        held = {**held, "blockers": [*held.get("blockers", []), alarm]}
        fleet.observations.append(
            (("profile", "progress"), 0, {"id": load["app_id"], **held})
        )
        sweep.advance_slots(clock.now())
    assert load["request_key"] in sweep.state.data["loads"]
    sweep.enqueue_finished_cleanup()
    assert "vonk-forge/a" not in sweep.state.slots
    assert sweep.state.status("vonk-forge/a") == "pending"
    assert sweep.state.entry("vonk-forge/a")["not_before"] > clock.now()
    assert not any(c[:2] == ("profile", "cancel") for _, c in fleet.calls)
    rows = [r for r in sweep.log.entries() if r["recipe"] == "vonk-forge/a"]
    assert rows[-1]["code"] == SweepWaitCode.BUDGET_EXHAUSTED
    assert rows[-1]["controller_document"]["id"] == load["app_id"]


def _hold(fleet, load) -> None:
    """The Controller keeps the application's assignments from resolving."""
    for item in fleet.apps[load["app_id"]]["assign"]:
        item["at"] = 10**12


def test_pending_work_does_not_exit_after_thirty_idle_ticks(tmp_path: Path) -> None:
    sweep, _, clock = make_sweep(tmp_path, [FakeRecipe("a")], [FakeModel("m1")])
    start = clock.now()

    def tick() -> None:
        if clock.now() - start > 400:
            raise KeyboardInterrupt

    sweep.tick = tick
    sweep.done = lambda: False
    sweep._nothing_moves = lambda: True
    assert sweep.run() == 130
    assert any(
        "IDLE: pending work" in event["message"] for event in sweep.state.data["events"]
    )


def test_external_download_is_waited_for_and_lands_without_cancelling_it(
    tmp_path: Path,
) -> None:
    sweep, fleet, clock = make_sweep(tmp_path, [FakeRecipe("a")], [FakeModel("m1")])
    sweep.refresh_catalog()
    recipe = next(iter(sweep.recipes.values()))

    recipes = {recipe.key: replace(recipe, local="preparing")}
    sweep.prefetcher._track_external(recipes, clock.now())
    clock.t += 48 * 3600.0  # someone else's download: its owner decides, never a clock
    sweep.prefetcher._track_external(recipes, clock.now())
    assert sweep.state.downloads[recipe.key]["state"] == "external"
    assert not [c for _, c in fleet.calls if c[:2] == ("recipe", "cancel")]
    sweep.prefetcher._track_external(
        {recipe.key: replace(recipe, local="cached")}, clock.now()
    )
    assert sweep.state.downloads[recipe.key]["state"] == "succeeded"


def test_cleanup_error_never_retains_busy_lane_and_is_retried(tmp_path: Path) -> None:
    sweep, fleet, clock = _loading(tmp_path)
    load = next(iter(sweep.state.data["loads"].values()))
    sweep._cancel_load(load)
    sweep.requeue("vonk-forge/a", "operator intent replaced the load")
    fleet.observations.append(
        (("profile", "remove"), 2, {"code": "http.503", "error_type": "control_api"})
    )
    sweep.cleanup_finished()
    assert not sweep.state.slots
    assert sweep.state.data["cleanup"]
    assert sweep.state.status("vonk-forge/a") == "pending"
    clock.t += sweep.cfg.retry_delay * 2
    sweep.cleanup_finished()
    assert not sweep.state.data["cleanup"]
    sweep.schedule(clock.now())
    assert sweep.state.data["loads"]


def test_application_history_is_bounded_and_keeps_live_requests(tmp_path: Path) -> None:
    state = State(tmp_path / "state.json")
    state.data["apps"] = {str(i): {"state": "succeeded"} for i in range(10000)}
    state.slots["live"] = {"request_key": "7", "phase": "loading"}
    state.data["release_history"] = list(range(10000))
    state.save()
    assert state.data["apps"] == {"7": {"state": "succeeded"}}
    assert len(state.data["release_history"]) == 60


def test_dual_does_not_use_a_busy_spark_and_singles_get_distinct_sparks(
    tmp_path: Path,
) -> None:

    recipes = [
        FakeRecipe("a", local="cached", port=8000),
        FakeRecipe("b", local="cached", port=8001),
        FakeRecipe("dual", local="cached", node_count=2),
    ]
    sweep, _, clock = make_sweep(tmp_path, recipes, [FakeModel("m1", local="cached")])
    sweep.preflight()
    sweep.refresh_catalog()
    singles = [recipe for recipe in sweep.recipes.values() if recipe.node_count == 1]
    sweep._apply(
        policy.place_singles(singles, sweep._bins(), lambda r: r.slug),
        clock.now(),
    )
    assert len(sweep.state.slots) == 2
    assert len({slot["node_ids"][0] for slot in sweep.state.slots.values()}) == 2
    assert sweep._bins() == []
    assert policy.place_dual(list(sweep.recipes.values()), sweep._bins()) is None


def test_a_running_smoke_expires_and_its_late_result_cannot_pass_the_case(
    tmp_path: Path,
) -> None:

    sweep, _, clock = _loading(tmp_path)
    key = next(iter(sweep.state.slots))
    slot = sweep.state.slots[key]
    slot.update(phase="smoking", ready_at=clock.now(), run_id="run-1")
    future: Future[SmokeResult] = Future()
    future.set_running_or_notify_cancel()
    sweep.futures[key] = future
    clock.t += 30 * 3600.0  # heartbeats can defeat a socket inactivity bound
    sweep._advance_smoking(key, slot)
    assert slot["phase"] == "finished"
    assert key not in sweep.futures
    future.set_result(SmokeResult(ok=True, kind="readiness"))
    assert sweep.state.status(key) == "pending"
    assert sweep.log.entries()[-1]["code"] == SweepWaitCode.BUDGET_EXHAUSTED


def test_request_map_observes_each_lane_independently(tmp_path: Path) -> None:
    sweep, fleet, _ = make_sweep(tmp_path, [FakeRecipe("a")], [FakeModel("m1")])
    sweep.state.data["loads"] = {
        "slow": {"request_key": "slow", "app_id": "slow-app"},
        "fast": {"request_key": "fast", "app_id": "fast-app"},
    }
    fleet.observations.extend(
        [
            (
                ("profile", "progress", "--load", "slow-app"),
                0,
                {"id": "slow-app", "state": "observing"},
            ),
            (
                ("profile", "progress", "--load", "fast-app"),
                0,
                {"id": "fast-app", "state": "succeeded"},
            ),
        ]
    )
    assert sweep.poll_application()
    assert list(sweep.state.data["loads"]) == ["slow"]
    assert sweep.state.data["apps"]["fast"]["state"] == "succeeded"


def test_unknown_load_receipt_is_observed_without_rolling_back_accepted_work(
    tmp_path: Path,
) -> None:

    gateway = Gateway()
    gateway.start()
    try:
        sweep, fleet, _ = make_sweep(
            tmp_path, [FakeRecipe("a")], [FakeModel("m1")], gateway=gateway
        )
        real = fleet.runner
        lost = False

        def runner(argv, timeout):
            nonlocal lost
            reply = real(argv, timeout)
            if not lost and "load" in argv and "--yes" in argv:
                lost = True
                return (
                    2,
                    json.dumps({"error_type": "control_api", "code": "http.503"}),
                    "",
                )
            return reply

        sweep.vk.runner = runner
        assert sweep.run() == 0
        assert sweep.state.recipes["vonk-forge/a"]["status"] == "passed"
        assert sweep.state.recipes["vonk-forge/a"]["attempts"] == 1
        assert not sweep.state.data["loads"]
        assert not sweep.state.data["dirty"]
        placements = [
            item
            for item in sweep.state.data["own_loads"]
            if item["kind"] == "placement"
        ]
        assert len(placements) == 1
    finally:
        gateway.stop()


@pytest.mark.parametrize(
    "contents",
    [
        "{broken",
        "[]",
        '{"schema": 1, "slots": []}',
        '{"schema": 1, "slots": {"bad": "broken"}}',
        '{"schema": 1, "load": "broken"}',
        '{"schema": 1, "owner": {"baseline": []}}',
    ],
)
def test_unreadable_state_is_preserved_and_fresh_request_can_be_recorded(
    tmp_path: Path, contents: str
) -> None:
    path = tmp_path / "state.json"
    path.write_text(contents)
    state = State.load(path)
    assert next(tmp_path.glob("state.json.unreadable-*")).read_text() == contents
    state.data["loads"]["fresh"] = {"request_key": "fresh", "state": "queued"}
    state.save()
    assert State.load(path).data["loads"]["fresh"]["state"] == "queued"


def test_unknown_platform_failure_ends_without_recipe_blame_and_releases_lane(
    tmp_path: Path,
) -> None:

    sweep, _, clock = _loading(tmp_path)
    key = next(iter(sweep.state.slots))
    sweep._record_failure(
        key,
        policy.classify("start", "application.failed", "network timeout out of memory"),
        None,
    )
    assert sweep.state.status(key) == "deferred"
    assert sweep.state.entry(key)["failure_class"] == "start"
    sweep.cleanup_finished()
    sweep.release_orphan_load()
    assert not sweep.state.slots
    assert not sweep.state.data["loads"]
    sweep._requeue_failed(key, "fresh-request")
    sweep.schedule(clock.now())
    assert sweep.state.data["loads"]


def test_watch_keeps_platform_blocked_without_an_observed_fix(tmp_path: Path) -> None:

    sweep, _, clock = _loading(tmp_path)
    key = next(iter(sweep.state.slots))
    original = sweep.state.slots[key]["request_key"]
    sweep._record_failure(
        key, policy.classify("start", "application.failed", "unknown"), None
    )
    sweep.cleanup_finished()
    sweep.release_orphan_load()
    sweep.cfg.watch_seconds = 60
    clock.t += RETEST_SECONDS
    sweep.tick()
    assert sweep.state.status(key) == "deferred"
    assert not sweep.state.data["loads"]
    assert all(
        record.get("request_key") != original for record in sweep.state.slots.values()
    )
    assert not sweep.state.entry(key).get("recovery_history")


def test_unreadable_owner_never_looks_like_absent_owner(tmp_path: Path) -> None:
    sweep, fleet, clock = _loading(tmp_path)
    fleet.observations.append((("profile", "progress"), 2, {"code": "http.503"}))
    status = sweep.guard.check(clock.now())
    assert status.paused
    assert "unreadable" in status.reason


def test_an_owner_load_is_waited_for_and_never_ends_the_sweep(
    tmp_path: Path, monkeypatch
) -> None:

    # This owner-recovery scenario has no HTTP server; supply a successful smoke
    # instead of relying on the former count-exhaustion of connection refusals.
    monkeypatch.setattr(
        "spark_sweep.sweep_smoke.smoke_service",
        lambda *_args: SmokeResult(ok=True, kind="service"),
    )
    sweep, _, clock = _loading(tmp_path)
    sweep.owner_status = OwnerStatus(True, "owner intent is running")
    sweep.guard.check = lambda now: sweep.owner_status
    for _ in range(12):  # six hours of an owner load (or unreadable ownership)
        clock.t += 1800
        sweep.tick()
    assert "end" not in sweep.state.data
    assert "paused_at" in sweep.state.data["owner"]
    sweep.owner_status = OwnerStatus()
    assert sweep.run() == 0
    assert sweep.state.status("vonk-forge/a") != "pending"


def test_removed_catalog_recipe_releases_lane_and_fresh_recipe_is_admitted(
    tmp_path: Path,
) -> None:
    sweep, fleet, clock = _loading(tmp_path)
    key = next(iter(sweep.state.slots))
    fleet.recipes.clear()
    sweep.refresh_catalog()
    assert sweep.state.status(key) == "skipped"
    sweep.cleanup_finished()
    sweep.release_orphan_load()
    assert not sweep.state.slots
    assert not sweep.state.data["loads"]
    fresh = FakeRecipe("fresh", ("1" * 64,), content="f" * 64, local="cached")
    fleet.recipes[fresh.key] = fresh
    sweep.refresh_catalog()
    sweep.queue = list(sweep.recipes)
    sweep.schedule(clock.now())
    assert sweep.state.slots
    assert sweep.state.data["loads"]


def test_results_log_rotates_and_keeps_every_outcome(
    tmp_path: Path,
) -> None:

    path = tmp_path / "results.jsonl"
    line = json.dumps({"authority_id": "auth", "recipe": "old", "padding": "x" * 5000})
    path.write_text((line + "\n") * 1000)
    log = ResultsLog(path, "auth")
    log.append(recipe="fresh", status="passed")
    log.append(recipe="newest", status="passed")
    assert path.stat().st_size <= 4 * 1024 * 1024
    rotated = list(tmp_path.glob("results.jsonl.*"))
    assert len(rotated) == 1
    entries = log.entries()
    assert len(entries) == 1002  # appended, never trimmed
    assert [e["recipe"] for e in entries[-2:]] == ["fresh", "newest"]


@pytest.mark.parametrize(
    ("fields", "reason"),
    [
        (
            {"error": "Automatically reconciled by profile retry app-next"},
            "load-superseded: not a recipe failure",
        ),
        (
            {"failure_class": "timeout", "rules": 1},
            "load-timeout rules changed: copying no longer counts",
        ),
        (
            {"failure_class": "smoke-assertion", "phase": "smoke", "smoke_rules": 1},
            "smoke rules changed: answer quality no longer fails a recipe",
        ),
        (
            {"failure_class": "capacity", "phase": "review", "evidence": {}},
            "review capacity refusal: the fleet was not cleared first",
        ),
    ],
)
def test_saved_obsolete_verdict_is_adopted_once_at_load(tmp_path, fields, reason):
    path = tmp_path / "state.json"
    state = State(path)
    state.data["schema"] = 1
    state.entry("recipe").update(status="failed", attempts=7, **fields)
    state.data["downloads"]["recipe"] = {"request_key": "accepted", "deadline": 123}
    state.save()

    adopted = State.load(path)
    entry = adopted.entry("recipe")
    assert entry["status"] == "pending"
    assert entry["requeued_because"] == reason
    assert entry["previous"]["status"] == "failed"
    assert entry["previous"]["attempts"] == 7
    assert adopted.downloads == state.downloads
    adopted.save()
    reloaded = State.load(path)
    assert reloaded.entry("recipe") == entry
    assert reloaded.data["events"] == adopted.data["events"]
    assert len(adopted.adoptions) == 1
    assert adopted.adoptions[0].reason == reason
    assert adopted.adoptions[0].previous["attempts"] == 7
    assert not reloaded.adoptions


def test_saved_provenance_skip_and_evidence_have_one_runtime_shape(tmp_path):
    path = tmp_path / "state.json"
    path.write_text(
        json.dumps(
            {
                "schema": 1,
                "release": {"sha": "publication-sha"},
                "recipes": {
                    "a": {
                        "status": "skipped",
                        "reason": "not testable on this fleet: needs 2 Sparks",
                        "release": "publication-sha",
                        "evidence": "bundle.json",
                    }
                },
                "apps": {
                    "key": {
                        "state": "failed",
                        "reason": "Automatically reconciled by profile retry successor",
                    }
                },
            }
        )
    )
    state = State.load(path)
    assert not state.data["release"]
    assert state.data["release_history"] == [
        {"sha": "publication-sha", "authority": None}
    ]
    assert state.entry("a")["release_authority"] is None
    assert state.entry("a")["reason_kind"] == "fleet"
    assert state.entry("a")["evidence_bundle"] == "bundle.json"
    assert "evidence" not in state.entry("a")
    assert state.data["apps"]["key"]["state"] == "superseded"


def test_current_failure_is_not_repaired_by_saved_rule_adoption(tmp_path):

    path = tmp_path / "state.json"
    state = State(path)
    state.entry("capacity").update(
        status="failed",
        phase="review",
        failure_class="capacity",
        evidence={"freeing_attempts": 2},
    )
    state.entry("timeout").update(
        status="failed", failure_class="timeout", rules=policy.LOAD_RULES
    )
    state.entry("smoke").update(
        status="failed",
        phase="smoke",
        failure_class="smoke-assertion",
        smoke_rules=policy.SMOKE_RULES,
    )
    state.save()
    assert State.load(path).recipes == state.recipes


@pytest.mark.parametrize("parent", [None, "parent-operation"])
def test_saved_download_intent_is_adopted_from_original_arguments(tmp_path, parent):
    path = tmp_path / "state.json"
    state = State(path)
    state.data["schema"] = 1
    state.downloads["saved"] = {
        "operation_id": "operation",
        "request_key": "original-uuid",
        "accepted_content": {"request_key": "original-uuid", "recipe": {}},
        "request_intent": {"recipe_key": "saved", "content_sha256": "original-content"},
        "retry_of_operation_id": parent,
    }
    state.save()
    adopted = State.load(path)
    intent = adopted.downloads["saved"]["accepted_intent"]
    assert intent == (
        {"kind": "retry", "operation_id": parent}
        if parent
        else {"kind": "selector", "selector": "saved", "force": False}
    )
    assert adopted.downloads["saved"]["request_key"] == "original-uuid"
    adopted.save()
    assert State.load(path).downloads == adopted.downloads


def test_read_only_adoption_leaves_state_and_logs_unchanged(tmp_path):
    path = tmp_path / "state.json"
    original = json.dumps(
        {
            "schema": 1,
            "recipes": {"a": {"status": "failed", "failure_class": "timeout"}},
        }
    )
    path.write_text(original)
    adopted = State.load(path)
    assert adopted.entry("a")["status"] == "pending"
    assert len(adopted.adoptions) == 1
    assert path.read_text() == original
    assert not (tmp_path / "results.jsonl").exists()


def test_adoption_log_failure_prevents_state_save_and_remote_work(
    tmp_path, monkeypatch
):

    path = tmp_path / "state.json"
    original = json.dumps(
        {
            "schema": 1,
            "recipes": {"a": {"status": "failed", "failure_class": "timeout"}},
        }
    )
    path.write_text(original)
    sweep, fleet, _ = make_sweep(tmp_path, [FakeRecipe("a")], [FakeModel("m1")])

    def full_disk(*args, **kwargs):
        raise OSError("injected full disk")

    monkeypatch.setattr(ResultsLog, "append", full_disk)
    assert sweep.run() == 1
    assert path.read_text() == original
    assert not fleet.calls


def test_current_state_never_interprets_failure_prose_as_supersession(tmp_path):
    path = tmp_path / "state.json"
    state = State(path)
    state.entry("a").update(status="failed", error="changed during admission")
    state.save()
    loaded = State.load(path)
    assert loaded.entry("a")["status"] == "failed"
    assert not loaded.adoptions


# ----------------------------------------------------------------------------
# S3 fault injection: retained owners, semantic progress and saved-state recovery.


SAVED = json.loads((ROOT / "tests/fixtures/sweep-s3-recovery.json").read_text())


class Stream(AbstractContextManager[Any]):
    """A byte stream that bounds an otherwise infinite heartbeat reproducer."""

    def __init__(self, chunks, clock):
        self.chunks, self.clock = iter(chunks), clock
        self.reads = 0

    def read1(self, _size=0):
        self.reads += 1
        assert self.reads < 30, (
            "the reader kept consuming bytes without semantic output"
        )
        self.clock[0] += 0.25
        return next(self.chunks, b"")

    def __iter__(self):
        while data := self.read1():
            yield data

    def __exit__(self, *_args):
        return False


@pytest.mark.parametrize("chunk", [b": heartbeat\n", b"data: ", b"x"])
def test_heartbeat_and_partial_line_streams_end_on_semantic_inactivity(
    monkeypatch, chunk
):
    clock = [0.0]
    response = Stream(itertools.repeat(chunk), clock)
    monkeypatch.setattr("spark_sweep.smoke.time.monotonic", lambda: clock[0])
    monkeypatch.setattr("spark_sweep.smoke.open_with_body", lambda *_args: response)
    with pytest.raises(TimeoutError, match="semantic output"):
        stream_probe("http://fixture/v1", "a", HttpConfig(case_timeout=1))
    assert response.reads <= 4


def test_a_slow_useful_stream_outlives_many_inactivity_windows(monkeypatch):
    clock = [0.0]
    token = b'data: {"choices":[{"delta":{"content":"a"}}]}\n'
    response = Stream([token] * 12 + [b"data: [DONE]\n"], clock)
    progress = []
    monkeypatch.setattr("spark_sweep.smoke.time.monotonic", lambda: clock[0])
    monkeypatch.setattr("spark_sweep.smoke.open_with_body", lambda *_args: response)
    result = stream_probe(
        "http://fixture/v1",
        "a",
        HttpConfig(case_timeout=1, on_progress=lambda: progress.append(clock[0])),
    )
    assert result["tokens"] == len(progress) == 12
    assert result["total_ms"] >= 3000


def test_typed_download_rejection_is_not_replayed_after_saved_state_reload(tmp_path):
    recipe = FakeRecipe("a", digests=("d" * 64,), content="c" * 64)
    sweep, fleet, clock = make_sweep(tmp_path, [recipe], [FakeModel("d" * 64)])
    sweep.refresh_catalog()
    fleet.observations.append((("recipe", "download"), 2, SAVED["refusal"]))
    sweep.prefetcher._request(sweep.recipes[recipe.key], "model")
    sweep.state.save()
    restored, _, _ = make_sweep(tmp_path, [recipe], [FakeModel("d" * 64)], fleet=fleet)
    restored.refresh_catalog()
    for _ in range(5):
        clock.sleep(600)
        restored.prefetcher._poll()
        assert not restored.prefetcher._can_request(
            restored.recipes[recipe.key], clock.now()
        )
    assert restored.state.status(recipe.key) == LifecycleState.FAILED
    record = restored.state.downloads[recipe.key]
    assert record["refusal"] == SAVED["refusal"]
    assert (
        len([call for _, call in fleet.calls if call[:2] == ("recipe", "download")])
        == 1
    )
    old_request = record["request_key"]
    restored.requeue_failed()  # a new explicit owner request authorizes one fresh retest
    assert restored.prefetcher._can_request(restored.recipes[recipe.key], clock.now())
    restored.prefetcher._request(restored.recipes[recipe.key], "model")
    assert restored.state.downloads[recipe.key]["request_key"] != old_request


def test_uncertain_recipe_recovery_after_the_old_attempt_limit_and_restart(tmp_path):
    recipe = FakeRecipe("a")
    sweep, fleet, clock = make_sweep(tmp_path, [recipe], [FakeModel("m1")])
    sweep.refresh_catalog()
    sweep.state.entry(recipe.key).update(SAVED["uncertain_recipe"])
    sweep.state.save()
    restored, _, _ = make_sweep(tmp_path, [recipe], [FakeModel("m1")], fleet=fleet)
    restored.refresh_catalog()
    for _ in range(5):
        restored._record_failure(
            recipe.key,
            policy.classify("load", "controller.transport_timeout", "connection reset"),
            None,
        )
        entry = restored.state.entry(recipe.key)
        assert entry["status"] == "pending"
        assert restored._open(recipe.key)
        assert clock.now() < entry["not_before"] <= clock.now() + 600
        clock.sleep(600)
    # A definite later outcome is still recorded, even after the former limit.
    restored._record_failure(
        recipe.key, policy.classify("start", "recipe.runtime_oom", "OOM"), None
    )
    assert restored.state.status(recipe.key) == LifecycleState.FAILED


def test_missing_cache_recovery_is_evidence_based_after_many_rerequests(tmp_path):
    recipe = FakeRecipe("a")
    sweep, _, clock = make_sweep(tmp_path, [recipe], [FakeModel("m1")])
    sweep.refresh_catalog()
    sweep.state.downloads[recipe.key] = dict(SAVED["cache_recovery"])
    sweep.state.save()
    sweep.prefetcher.state = State.load(tmp_path / "state.json", clock.now)
    sweep.prefetcher.library_fresh_since = clock.now()
    assert sweep.prefetcher._can_request(sweep.recipes[recipe.key], clock.now())


def test_prefetch_uncertainty_remains_retryable_beyond_old_limit(tmp_path):
    recipe = FakeRecipe("a")
    sweep, _, clock = make_sweep(tmp_path, [recipe], [FakeModel("m1")])
    sweep.refresh_catalog()
    sweep.prefetcher._request(sweep.recipes[recipe.key], "model")
    record = sweep.state.downloads[recipe.key]
    document = {
        "id": record["operation_id"],
        "state": LifecycleState.FAILED,
        "failure": {
            "code": "controller.transport_timeout",
            "detail": "connection reset",
        },
    }
    for _ in range(8):
        sweep.prefetcher._failed(recipe.key, record, document)
        assert record["retry_at"] > clock.now()
        assert sweep.state.status(recipe.key) == "pending"
        clock.sleep(600)


def test_catalog_read_timeout_does_not_hold_live_observation_or_status(
    tmp_path, monkeypatch
):
    recipe = FakeRecipe("a", local="cached")
    sweep, _, _ = make_sweep(tmp_path, [recipe], [FakeModel("m1", local="cached")])
    sweep.refresh_catalog()

    sweep.catalog_executor = DaemonExecutor()
    entered, release = threading.Event(), threading.Event()
    original = sweep.vk.runner

    def page(argv, timeout):
        if "recipe" in argv and "library" in argv:
            entered.set()
            if not release.wait(3):
                return 124, "", "fixture catalog page timed out"
        return original(argv, timeout)

    observed, statuses = [], []
    monkeypatch.setattr(sweep.vk, "runner", page)
    monkeypatch.setattr(sweep, "observe_lanes", lambda: observed.append(True))
    for module in ("tick", "failure", "exit"):
        monkeypatch.setattr(
            f"spark_sweep.sweep_{module}.write_status",
            lambda *_a, **_k: statuses.append(True),
        )
    sweep.recipe_list.pass_done_at = -1e18
    started = time.monotonic()
    try:
        sweep.tick()
        # The fixture page blocks for 3 s; staying well under that proves tick() never waited on it.
        assert time.monotonic() - started < 2
        assert entered.wait(1)
        future = sweep.catalog_future
        for _ in range(5):
            sweep.tick()
            assert sweep.catalog_future is future  # one owner, no thread fan-out
        assert observed
        assert statuses
        assert time.monotonic() - started < 2
    finally:
        release.set()
        future = getattr(sweep, "catalog_future", None)
        if future is not None:
            future.result(timeout=2)


def test_held_wait_age_and_deadline_survive_json_roundtrips():
    signal = verdict.application_signal(SAVED["held_application"])
    assert signal.wait is not None
    watch = {}
    for now in (0, 300, 600, 601, 48 * 3600):
        progress = verdict.progress_verdict(signal, watch, window=600, now=now)
        assert progress is (
            verdict.Progress.WAITING if now <= 600 else verdict.Progress.WAIT_EXPIRED
        )
        watch = json.loads(json.dumps(watch))
        assert watch["wait_started_at"] == 0
        assert watch["wait_deadline"] == 600
        assert watch["observed_at"] == now
        assert SweepWait.model_validate(watch["wait"]).reason is signal.wait.reason


ADAPTERS = [
    *sorted((ROOT / "adapters/media").glob("comfyui-*/comfyui_job.py")),
    ROOT / "adapters/video/drowzeys-fasth3-tensorfold/comfyui_job.py",
    ROOT / "adapters/video/drowzeys-keys-heretic-h3/comfyui_job.py",
]


@pytest.fixture(params=ADAPTERS, ids=lambda path: path.parent.name)
def adapter(request):
    path = request.param
    wheel = next(path.parent.glob("*.whl"), None)
    if wheel is not None:
        sys.path.insert(0, str(wheel))
    try:
        spec = importlib.util.spec_from_file_location("s3_comfy_job", path)
        assert spec
        assert spec.loader
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        yield module
    finally:
        if wheel is not None:
            sys.path.remove(str(wheel))


@pytest.mark.parametrize("status", [500, 503])
def test_transient_history_read_recovers_the_same_accepted_prompt(
    adapter, monkeypatch, status
):
    clock = [0.0]
    reads = []

    def request(path):
        reads.append(path)
        if len(reads) <= 4:
            raise HTTPError(path, status, "unavailable", Message(), io.BytesIO())
        return SAVED["history_complete"]

    monkeypatch.setattr(adapter, "request_json", request)
    monkeypatch.setattr(adapter.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(
        adapter.time, "sleep", lambda delay: clock.__setitem__(0, clock[0] + delay)
    )
    adapter.wait_for_prompt("accepted-prompt", SimpleNamespace(poll=lambda: None), 60)
    assert reads == ["/history/accepted-prompt"] * 5
    assert clock[0] > 0


@pytest.mark.parametrize("status", [401, 422])
def test_deterministic_history_rejection_is_prompt(adapter, monkeypatch, status):
    def request(path):
        raise HTTPError(path, status, "refused", Message(), io.BytesIO())

    monkeypatch.setattr(adapter, "request_json", request)
    with pytest.raises(HTTPError):
        adapter.wait_for_prompt(
            "accepted-prompt", SimpleNamespace(poll=lambda: None), 60
        )


@pytest.mark.parametrize("restore", [None, 2])
@pytest.mark.parametrize("accepted", [False, True])
def test_final_fleet_intent_keeps_one_request_across_loss_and_restart(
    tmp_path, restore, accepted
):
    recipe = FakeRecipe("a", local="cached")
    sweep, fleet, clock = make_sweep(
        tmp_path, [recipe], [FakeModel("m1", local="cached")], restore_owner=restore
    )
    sweep.preflight()
    sweep.refresh_catalog()
    sweep.state.data["dirty"] = True
    native = fleet.runner
    attempts = []

    def runner(argv, timeout):
        if "load" in argv and "--yes" in argv:
            attempts.append(argv[argv.index("--request-key") + 1])
            if len(attempts) == 1:
                if accepted:
                    native(argv, timeout)
                return (
                    2,
                    json.dumps(
                        {"code": "controller.transport_timeout", "retryable": True}
                    ),
                    "lost reply",
                )
        return native(argv, timeout)

    def crash(_now):
        raise KeyboardInterrupt

    sweep.vk.runner = runner
    clock.hooks.append(crash)
    with pytest.raises(KeyboardInterrupt):
        sweep._leave_fleet()
    assert sweep.state.data["dirty"]
    saved = json.loads((tmp_path / "state.json").read_text())
    assert saved["finalization"]["request_key"] == attempts[0]
    clock.hooks.clear()
    resumed, _, _ = make_sweep(
        tmp_path,
        [recipe],
        [FakeModel("m1", local="cached")],
        fleet=fleet,
        restore_owner=restore,
    )
    resumed.vk.runner = runner
    resumed.refresh_catalog()
    resumed._leave_fleet()
    assert not resumed.state.data["dirty"]
    assert "finalization" not in resumed.state.data
    assert len(attempts) == (1 if accepted else 2)
    assert set(attempts) == {saved["finalization"]["request_key"]}
    assert any(
        event["message"].startswith("confirmed final")
        for event in resumed.state.data["events"]
    )


def test_canonical_acceptance_outranks_a_refusal_shaped_lost_reply(tmp_path):
    recipe = FakeRecipe("a")
    sweep, fleet, _ = make_sweep(tmp_path, [recipe], [FakeModel("m1")])
    sweep.refresh_catalog()
    native = fleet.runner

    def runner(argv, timeout):
        reply = native(argv, timeout)
        if "download" in argv:
            return 2, json.dumps(SAVED["refusal"]), "lost acceptance reply"
        return reply

    sweep.vk.runner = runner
    sweep.prefetcher._request(sweep.recipes[recipe.key], "model")
    assert sweep.state.status(recipe.key) == "pending"
    sweep.prefetcher._poll()
    record = sweep.state.downloads[recipe.key]
    assert record["operation_id"]
    assert record["state"] == LifecycleState.RUNNING
    assert "refusal" not in record
    assert sweep.state.status(recipe.key) == "pending"


def test_lane_supervision_releases_a_stuck_stream_with_the_shared_budget(tmp_path):

    recipe = FakeRecipe("a", local="cached")
    sweep, _, clock = make_sweep(tmp_path, [recipe], [FakeModel("m1", local="cached")])
    sweep.preflight()
    sweep.refresh_catalog()
    sweep.queue = list(sweep.recipes)
    sweep.cached_models = sweep._cached_models()
    sweep.schedule(clock.now())
    slot = sweep.state.slots[recipe.key]
    slot["phase"] = "smoking"
    sweep.futures[recipe.key] = Future()
    stop = threading.Event()
    sweep.smoke_stops[recipe.key] = stop
    sweep._advance_smoking(recipe.key, slot)
    assert slot["smoke_watch"]["wait"]["reason"] == SweepWaitReason.SMOKE_RESPONSE
    clock.sleep(slot["deadline"] - clock.now() + 1)
    sweep._advance_smoking(recipe.key, slot)
    assert slot["phase"] == "finished"
    assert sweep.state.status(recipe.key) == "pending"
    assert recipe.key not in sweep.futures
    assert stop.is_set()


def test_an_unchanged_held_lane_preserves_its_request_and_publishes_its_age(tmp_path):

    recipe = FakeRecipe("a", local="cached")
    sweep, _, clock = make_sweep(tmp_path, [recipe], [FakeModel("m1", local="cached")])
    sweep.preflight()
    sweep.refresh_catalog()
    sweep.queue = list(sweep.recipes)
    sweep.cached_models = sweep._cached_models()
    sweep.schedule(clock.now())
    slot = sweep.state.slots[recipe.key]
    request = slot["request_key"]
    sweep.state.data["loads"][request]["signal"] = {
        "signature": ["held"],
        "wait": SweepWait(
            reason=SweepWaitReason.BLOCKER, detail="dependency"
        ).model_dump(mode="json"),
    }
    first_seen = clock.now()
    sweep._observe_load(slot, first_seen)
    clock.sleep(sweep._load_window(slot) + 1)
    assert sweep._observe_load(slot, clock.now()) is verdict.Progress.WAIT_EXPIRED
    watch = slot["watch"]
    assert watch["wait_started_at"] == first_seen
    assert watch["wait_deadline"] < clock.now()
    sweep.state.save()
    saved = State.load(tmp_path / "state.json", clock.now)
    assert saved.slots[recipe.key]["watch"] == watch
    lanes = [lane for items in build_status(sweep)["lanes"].values() for lane in items]
    assert lanes
    assert all(lane["wait"] == watch["wait"] for lane in lanes)
    assert slot["request_key"] == request
    slot["ready_watch"] = json.loads(json.dumps(watch))
    clock.sleep(sweep.cfg.poll_seconds)
    sweep.blind = True
    sweep._observe_load(slot, clock.now())
    lanes = [lane for items in build_status(sweep)["lanes"].values() for lane in items]
    assert all(lane["wait"]["reason"] == SweepWaitReason.OBSERVATION for lane in lanes)
    assert watch["wait_started_at"] == first_seen
    clock.sleep(sweep.cfg.poll_seconds)
    verdict.progress_verdict(
        verdict.Signal(("resumed",)), watch, window=600, now=clock.now()
    )
    lanes = [lane for items in build_status(sweep)["lanes"].values() for lane in items]
    assert all(lane["waiting_on"] is None and lane["wait"] is None for lane in lanes)


@pytest.mark.parametrize("ending", ["budget", "process", "workflow"])
def test_history_retry_respects_the_job_owner_and_actual_workflow_failure(
    adapter, monkeypatch, ending
):
    clock = [0.0]
    reads = []

    def request(path):
        reads.append(path)
        if ending == "workflow":
            return {
                "accepted-prompt": {
                    "status": {"status_str": "error", "messages": ["bad workflow"]}
                }
            }
        raise HTTPError(path, 503, "unavailable", Message(), io.BytesIO())

    def poll():
        return 7 if ending == "process" and reads else None

    monkeypatch.setattr(adapter, "request_json", request)
    monkeypatch.setattr(adapter.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(
        adapter.time, "sleep", lambda delay: clock.__setitem__(0, clock[0] + delay)
    )
    expected = TimeoutError if ending == "budget" else RuntimeError
    with pytest.raises(expected):
        adapter.wait_for_prompt(
            "accepted-prompt", SimpleNamespace(poll=poll, returncode=7), 10
        )
    assert 1 <= len(reads) <= 4
    assert all(path == "/history/accepted-prompt" for path in reads)


def test_a_previously_exhausted_uncertainty_resumes_automatically_from_saved_state(
    tmp_path,
):
    recipe = FakeRecipe("a")
    sweep, fleet, clock = make_sweep(tmp_path, [recipe], [FakeModel("m1")])
    sweep.refresh_catalog()
    sweep.prefetcher._request(sweep.recipes[recipe.key], "model")
    sweep.state.downloads[recipe.key].update(
        state=LifecycleState.FAILED, observe_failures=17
    )
    sweep.state.entry(recipe.key).update(SAVED["deferred_uncertain"])
    # Exercise uncertainty recovery for unchanged content, independently of the
    # legacy unknown-image migration (which deliberately starts a fresh test).
    sweep.state.entry(recipe.key)["verdict_identity"] = content_identity(
        sweep.recipes[recipe.key]
    ).model_dump(mode="json")
    sweep.state.save()
    resumed, _, _ = make_sweep(tmp_path, [recipe], [FakeModel("m1")], fleet=fleet)
    resumed.refresh_catalog()
    original_key = resumed.state.downloads[recipe.key]["request_key"]
    resumed.requeue_uncertain()
    assert resumed._open(recipe.key)
    assert resumed.state.entry(recipe.key)["attempts"] == 17
    assert resumed.state.downloads[recipe.key]["request_key"] == original_key
    assert (
        clock.now()
        < resumed.state.downloads[recipe.key]["retry_at"]
        <= clock.now() + 600
    )


@pytest.mark.parametrize("bad_receipt", ["wrong-id", "missing-id", "absent"])
def test_finalization_needs_its_exact_receipt_after_acceptance(tmp_path, bad_receipt):
    recipe = FakeRecipe("a", local="cached")
    sweep, fleet, _ = make_sweep(tmp_path, [recipe], [FakeModel("m1", local="cached")])
    sweep.preflight()
    sweep.refresh_catalog()
    sweep.state.data["dirty"] = True
    native = fleet.runner
    submissions, observations = [], []

    def runner(argv, timeout):
        reply = native(argv, timeout)
        if "load" in argv and "--yes" in argv:
            submissions.append(argv[-1])
        if "progress" in argv and "--request-key" in argv:
            observations.append(argv[-1])
            if len(observations) == 1:
                if bad_receipt == "absent":
                    return 2, json.dumps({"code": "controller.not_found"}), ""
                document = json.loads(reply[1])
                if bad_receipt == "missing-id":
                    document.pop("id")
                else:
                    document["id"] = "another-application"
                document["state"] = LifecycleState.SUCCEEDED
                return 0, json.dumps(document), ""
        return reply

    sweep.vk.runner = runner
    sweep._leave_fleet()
    assert len(submissions) == 1
    assert len(observations) >= 2
    assert set(observations) == set(submissions)
    assert not sweep.state.data["dirty"]


def test_a_new_owner_load_supersedes_final_stop_without_another_write(
    tmp_path, monkeypatch
):

    recipe = FakeRecipe("a", local="cached")
    sweep, fleet, _ = make_sweep(tmp_path, [recipe], [FakeModel("m1", local="cached")])
    sweep.preflight()
    sweep.refresh_catalog()
    sweep.state.data["dirty"] = True
    monkeypatch.setattr(
        sweep.guard, "check", lambda _now: OwnerStatus(new_activity=True)
    )
    sweep._leave_fleet()
    assert not sweep.state.data["dirty"]
    assert not any(call[:3] == ("profile", "load", "--yes") for _, call in fleet.calls)


def test_final_stop_keeps_owning_a_queued_offline_effect_until_recovery(tmp_path):
    recipe = FakeRecipe("a", local="cached")
    sweep, fleet, clock = make_sweep(
        tmp_path, [recipe], [FakeModel("m1", local="cached")]
    )
    sweep.preflight()
    sweep.refresh_catalog()
    fleet.runs.append(
        {
            "alias": "external",
            "recipe": "external",
            "run_id": "offline-run",
            "node_ids": ["spk_b"],
            "ready": True,
        }
    )
    fleet.offline_nodes.add("spk_b")
    sweep.state.data["dirty"] = True
    waiting = []

    def recover(_now):
        final = sweep.state.data.get("finalization")
        if final:
            assert sweep.state.data["dirty"]
            waiting.append(final["request_key"])
            if len(waiting) >= 3:
                fleet.offline_nodes.clear()

    clock.hooks.append(recover)
    sweep._leave_fleet()
    assert len(waiting) >= 3
    assert len(set(waiting)) == 1
    assert not sweep.state.data["dirty"]
    assert not any(run["run_id"] == "offline-run" for run in fleet.runs)
    submissions = [
        call for _, call in fleet.calls if call[:3] == ("profile", "load", "--yes")
    ]
    assert len(submissions) == 1


def test_a_refusal_of_sweep_owned_input_settles_without_recipe_blame(tmp_path):
    recipe = FakeRecipe("a")
    sweep, fleet, _ = make_sweep(tmp_path, [recipe], [FakeModel("m1")])
    sweep.refresh_catalog()
    refusal = {**SAVED["refusal"], "detail": "request is invalid: $.force"}
    fleet.observations.append((("recipe", "download"), 2, refusal))
    sweep.prefetcher._request(sweep.recipes[recipe.key], "model")
    sweep.prefetcher._poll()  # canonical absence proves rejection before acceptance
    entry = sweep.state.entry(recipe.key)
    assert entry["status"] == "deferred"
    assert entry["code"] == verdict.RecoveryReason.REQUEST_REFUSED
    assert entry["evidence"]["refusal"] == refusal
    assert not sweep.prefetcher._can_request(
        sweep.recipes[recipe.key], sweep.clock.now()
    )


# ----------------------------------------------------------------------------
# Saved-state fault injection: an item's wait cannot reserve the other lane.


FIXTURE = FIXTURES / "sweep-noblock.json"


TRANSPORT_TIMEOUT = json.loads(
    (FIXTURE.parent / "sweep-verdicts/cli-transport-timeout.json").read_text()
)


def test_new_single_lanes_have_independent_application_receipts(tmp_path: Path) -> None:
    """Catches batching two independently placeable lanes into one admission wait."""
    recipes = [FakeRecipe("a", local="cached"), FakeRecipe("b", local="cached")]
    sweep, fleet, clock = make_sweep(
        tmp_path, recipes, [FakeModel("m1", local="cached")]
    )
    sweep.preflight()
    sweep.refresh_catalog()
    sweep._apply(
        [
            policy.Placement(sweep.recipes[recipes[0].key], ("spk_a",)),
            policy.Placement(sweep.recipes[recipes[1].key], ("spk_b",)),
        ],
        clock.now(),
    )
    requests = {slot["request_key"] for slot in sweep.state.slots.values()}
    assert len(requests) == 2
    assert len(sweep.state.slots) == 2
    assert all(
        len([s for s in sweep.state.slots.values() if s["request_key"] == request]) == 1
        for request in requests
    )
    assert not any(args[:2] == ("profile", "cancel") for _, args in fleet.calls)


@pytest.mark.parametrize(
    ("admitted", "reclaimable"), [(False, 0), (False, 300_000_000_000), (True, 0)]
)
def test_saved_unadmitted_storage_wait_keeps_the_same_load(
    tmp_path: Path, admitted: bool, reclaimable: int
) -> None:
    """Pending storage is not a final capacity decision, including after restart."""
    recipe = FakeRecipe("a", node_count=2, local="cached", load_seconds=600)
    sweep, fleet, clock = make_sweep(
        tmp_path, [recipe], [FakeModel("m1", local="cached")]
    )
    sweep.preflight()
    sweep.refresh_catalog()
    sweep._apply(
        [policy.Placement(sweep.recipes[recipe.key], ("spk_a", "spk_b"))],
        clock.now(),
    )
    request = sweep.state.slots[recipe.key]["request_key"]
    application = sweep.state.data["loads"][request]["app_id"]
    document = json.loads((FIXTURE.parent / "sweep-pending-storage.json").read_text())
    document["id"] = application
    document["progress"]["blockers"][0]["storage"]["reclaimable_bytes"] = reclaimable
    if admitted:
        document["progress"]["effects"] = [{"effect_id": "accepted-child"}]
    deadline = sweep.state.slots[recipe.key]["deadline"]
    submissions = sum(
        args[:2] == ("profile", "load") and "--review" not in args
        for _, args in fleet.calls
    )
    for cycle in range(4):
        fleet.observations.append(
            (("profile", "progress", "--load", application), 0, document)
        )
        sweep.tick()
        slot = sweep.state.slots[recipe.key]
        assert slot["phase"] == SweepSlotPhase.LOADING
        assert slot["request_key"] == request
        assert slot["deadline"] == deadline
        wait = SweepWait.model_validate(slot["watch"]["wait"])
        assert wait.reason == SweepWaitReason.ADMISSION
        assert wait.detail == document["progress"]["blockers"][0]["code"]
        if cycle == 1:
            sweep.state.save()
            sweep, _, _ = make_sweep(
                tmp_path, [recipe], list(fleet.models.values()), fleet=fleet
            )
            sweep.refresh_catalog()
        clock.sleep(10)
    # Admission begins the NAS -> Spark copy under the original receipt.
    copying = fleet._app_doc(fleet.apps[application])
    copying["progress"]["child_progress"] = {"phase": "target-copy", "bytes": 100}
    fleet.observations.append(
        (("profile", "progress", "--load", application), 0, copying)
    )
    sweep.tick()
    assert sweep.state.slots[recipe.key]["copying"]
    assert sweep.state.slots[recipe.key]["request_key"] == request
    assert sweep.state.data["loads"][request]["app_id"] == application
    assert (
        sum(
            args[:2] == ("profile", "load") and "--review" not in args
            for _, args in fleet.calls
        )
        == submissions
    )
    assert not list(sweep.log.entries())
    assert not any(args[:2] == ("profile", "cancel") for _, args in fleet.calls)


def test_pending_storage_expires_with_evidence_without_recipe_attempt(
    tmp_path: Path,
) -> None:
    recipe = FakeRecipe("a", node_count=2, local="cached", load_seconds=10000)
    sweep, fleet, clock = make_sweep(
        tmp_path, [recipe], [FakeModel("m1", local="cached")]
    )
    sweep.preflight()
    sweep.refresh_catalog()
    sweep._apply(
        [policy.Placement(sweep.recipes[recipe.key], ("spk_a", "spk_b"))], clock.now()
    )
    slot = sweep.state.slots[recipe.key]
    request = slot["request_key"]
    application = sweep.state.data["loads"][request]["app_id"]
    document = json.loads((FIXTURE.parent / "sweep-pending-storage.json").read_text())
    document["id"] = application
    for expired in (False, True):
        fleet.observations.append(
            (("profile", "progress", "--load", application), 0, document)
        )
        sweep.advance_slots(clock.now())
        if not expired:
            assert slot["watch"]["wait_deadline"] <= slot["deadline"]
            clock.sleep(slot["deadline"] - clock.now() + 1)
    assert slot["phase"] == SweepSlotPhase.FINISHED
    assert request in sweep.state.data["loads"]
    assert sweep.state.entry(recipe.key).get("attempts", 0) == 0
    row = list(sweep.log.entries())[-1]
    assert row["code"] == SweepWaitCode.BUDGET_EXHAUSTED
    assert row["controller_document"]["id"] == application
    assert not any(args[:2] == ("profile", "cancel") for _, args in fleet.calls)


def test_owner_request_between_lane_submissions_steers_the_next_snapshot(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recipes = [FakeRecipe("a", local="cached"), FakeRecipe("b", local="cached")]
    sweep, fleet, clock = make_sweep(
        tmp_path, recipes, [FakeModel("m1", local="cached")]
    )
    sweep.preflight()
    sweep.refresh_catalog()
    submit = sweep._submit_load

    def owner_after_first(*args, **kwargs):
        document = submit(*args, **kwargs)
        fleet.owner_load(1, duration=300)
        return document

    monkeypatch.setattr(sweep, "_submit_load", owner_after_first)
    sweep._apply(
        [
            policy.Placement(sweep.recipes[recipes[0].key], ("spk_a",)),
            policy.Placement(sweep.recipes[recipes[1].key], ("spk_b",)),
        ],
        clock.now(),
    )
    assert sweep.owner_status.paused
    assert not any(
        args[:2] == ("profile", "add") and recipes[1].key in args
        for _, args in fleet.calls
    )
    assert not any(args[:2] == ("profile", "cancel") for _, args in fleet.calls)


@pytest.mark.parametrize(
    "source",
    [
        "review",
        "clearing",
        "startup",
        "profile-edit",
        "load-submit",
        "observe",
        "endpoint",
        "smoke-tool",
        "client-key",
        "client-update",
        "download",
        "tick",
        "loop",
        "state-save",
        "results-log",
        "status",
    ],
)
def test_saved_incidents_do_not_back_off_unrelated_cached_work(
    tmp_path: Path, source: str
) -> None:
    (tmp_path / "state.json").write_text(FIXTURE.read_text())
    recipe = FakeRecipe("ready", local="cached")
    sweep, _, _ = make_sweep(tmp_path, [recipe], [FakeModel("m1", local="cached")])
    sweep.note_infra(source, "one operation is unavailable")
    sweep.tick()
    assert recipe.key in sweep.state.slots
    assert not sweep.paused
    assert "paused_at" not in sweep.state.data["owner"]


@pytest.mark.parametrize("alarm", ["application", "platform", "unreadable"])
def test_stuck_receipt_keeps_only_its_lane_after_restart(
    tmp_path: Path, alarm: str
) -> None:
    # Admitted (bound), its child holds: a profile save carries it by adoption.
    held = FakeRecipe("held", local="cached", load_seconds=3600)
    ready = FakeRecipe("ready", local="cached")
    gang = FakeRecipe("00-gang", node_count=2, local="cached")
    recipes = [held, ready, gang]
    models = [FakeModel("m1", local="cached")]
    sweep, fleet, clock = make_sweep(tmp_path, recipes, models, boost=(gang.slug,))
    sweep.preflight()
    sweep.refresh_catalog()
    sweep._apply([policy.Placement(sweep.recipes[held.key], ("spk_a",))], clock.now())
    request = sweep.state.slots[held.key]["request_key"]
    application = sweep.state.data["loads"][request]["app_id"]
    if alarm == "application":
        fleet.apps[application]["blockers"] = [
            {"code": verdict.STALLED_CODE, "severity": "error", "detail": "held child"}
        ]
    elif alarm == "platform":
        fleet.stalled_applications = [
            {"application_id": application, "detail": "held child"}
        ]
    else:
        fleet.observations.append(
            (
                ("profile", "progress", "--load", application),
                2,
                TRANSPORT_TIMEOUT,
            )
        )
    sweep.state.data["infra"].update(json.loads(FIXTURE.read_text())["infra"])
    sweep.state.save()
    restarted, _, _ = make_sweep(
        tmp_path, recipes, models, fleet=fleet, boost=(gang.slug,)
    )
    restarted.tick()
    assert ready.key in restarted.state.slots
    assert restarted.state.slots[ready.key]["node_ids"] == ["spk_b"]
    assert restarted.state.slots[held.key]["request_key"] == request
    assert restarted.state.entry(held.key).get("attempts", 0) == 0
    assert not restarted.paused
    assert not any(args[:2] == ("profile", "cancel") for _, args in fleet.calls)
    if alarm != "unreadable":
        assert application in " ".join(build_status(restarted)["alerts"])


def test_a_failed_profile_edit_replans_the_other_lane_in_the_same_tick(
    tmp_path: Path,
) -> None:
    (tmp_path / "state.json").write_text(FIXTURE.read_text())
    recipes = [FakeRecipe("a", local="cached"), FakeRecipe("b", local="cached")]
    sweep, fleet, _ = make_sweep(tmp_path, recipes, [FakeModel("m1", local="cached")])
    fleet.faults = [(("profile", "add"), TRANSPORT_TIMEOUT["code"], "one edit failed")]
    sweep.tick()
    assert recipes[1].key in sweep.state.slots
    assert recipes[0].key not in sweep.state.slots
    assert sweep.state.entry(recipes[0].key)["not_before"] > sweep.clock.now()


@pytest.mark.parametrize(
    "fault", ["pending", "unreadable", "unknown-projection", "ended"]
)
def test_saved_cleanup_on_one_spark_admits_the_other_in_one_tick(
    tmp_path: Path, fault: str
) -> None:
    recipe = FakeRecipe("ready", local="cached")
    models = [FakeModel("m1", local="cached")]
    sweep, fleet, clock = make_sweep(tmp_path, [recipe], models)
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
    sweep.refresh_catalog()
    assert sweep._take_over(clock.now())
    (load,) = sweep.state.data["cleanup_loads"].values()
    application = load["app_id"]
    if fault == "unreadable":
        fleet.observations.append(
            (
                ("profile", "progress", "--load", application),
                2,
                TRANSPORT_TIMEOUT,
            )
        )
    elif fault == "unknown-projection":
        load.pop("projection_known", None)
        fleet.cleanup_projection = False
    elif fault == "ended":
        fleet.apps[application]["state"] = LifecycleState.CANCELLED
        fleet.apps[application]["effects"][0]["state"] = LifecycleState.CANCELLED
        sweep.observe_cleanup()
        fleet.cleanup_adoption = False
    sweep.state.data["infra"].update(json.loads(FIXTURE.read_text())["infra"])
    sweep.state.save()
    restarted, _, _ = make_sweep(tmp_path, [recipe], models, fleet=fleet)
    restarted.tick()
    assert recipe.key in restarted.state.slots
    assert restarted.state.slots[recipe.key]["node_ids"] == ["spk_b"]


def test_fresh_owner_observation_clears_a_global_pause_without_waiting_for_poll(
    tmp_path: Path,
) -> None:
    (tmp_path / "state.json").write_text(FIXTURE.read_text())
    recipe = FakeRecipe("ready", local="cached")
    sweep, fleet, _ = make_sweep(
        tmp_path, [recipe], [FakeModel("m1", local="cached")], owner_poll_seconds=600
    )
    fleet.faults = [
        (("profile", "progress"), TRANSPORT_TIMEOUT["code"], "owner unknown")
    ]
    sweep.tick()
    assert sweep.paused
    assert recipe.key not in sweep.state.slots
    sweep.tick()  # same clock; a fresh success clears the failure
    assert not sweep.paused
    assert recipe.key in sweep.state.slots


def test_an_active_owner_load_stays_global_and_names_its_application(
    tmp_path: Path,
) -> None:
    recipe = FakeRecipe("ready", local="cached")
    sweep, fleet, _ = make_sweep(tmp_path, [recipe], [FakeModel("m1", local="cached")])
    fleet.owner_load(2, duration=300)
    sweep.tick()
    assert sweep.paused
    assert "profile 2" in sweep.pause_reason
    assert not sweep.state.slots


def test_a_stale_global_pause_is_replaced_by_a_fresh_success(tmp_path: Path) -> None:
    (tmp_path / "state.json").write_text(FIXTURE.read_text())
    recipe = FakeRecipe("ready", local="cached")
    sweep, _, _ = make_sweep(tmp_path, [recipe], [FakeModel("m1", local="cached")])
    sweep.owner_status = OwnerStatus(True, "old ownership observation failed")
    sweep.tick()
    assert not sweep.paused
    assert recipe.key in sweep.state.slots
    assert LifecycleState.OBSERVING not in {
        e["status"] for e in sweep.state.recipes.values()
    }


def test_one_smoke_crash_does_not_delay_the_other_lane(tmp_path: Path) -> None:
    (tmp_path / "state.json").write_text(FIXTURE.read_text())
    held = FakeRecipe("held", local="cached")
    ready = FakeRecipe("ready", local="cached")
    sweep, fleet, clock = make_sweep(
        tmp_path, [held, ready], [FakeModel("m1", local="cached")]
    )
    sweep.refresh_catalog()
    sweep._apply([policy.Placement(sweep.recipes[held.key], ("spk_a",))], clock.now())
    sweep.state.slots[held.key]["phase"] = "smoking"
    sweep.state.save()
    restarted, _, _ = make_sweep(
        tmp_path, [held, ready], [FakeModel("m1", local="cached")], fleet=fleet
    )
    future: Future[SmokeResult] = Future()
    future.set_exception(FileNotFoundError("one smoke fixture disappeared"))
    restarted.futures[held.key] = future
    restarted.tick()
    assert ready.key in restarted.state.slots
    assert restarted.state.entry(held.key)["not_before"] > clock.now()


def test_startup_reobserves_after_one_poll_and_reports_the_exact_wait(
    tmp_path: Path,
) -> None:
    (tmp_path / "state.json").write_text(FIXTURE.read_text())
    sweep, _, clock = make_sweep(tmp_path, [], [])

    def unavailable() -> None:
        raise VonkctlError(("fleet",), None, "fleet is unreadable")

    before = clock.now()
    assert not sweep._startup(unavailable)
    assert clock.now() - before == sweep.cfg.poll_seconds
    assert "startup" in sweep.state.data["infra"]
    assert sweep._startup(lambda: None)
    assert "startup" not in sweep.state.data["infra"]


def test_fleet_outage_blocks_submission_only_until_the_next_fresh_tick(
    tmp_path: Path,
) -> None:
    (tmp_path / "state.json").write_text(FIXTURE.read_text())
    recipe = FakeRecipe("ready", local="cached")
    sweep, fleet, _ = make_sweep(tmp_path, [recipe], [FakeModel("m1", local="cached")])
    sweep.preflight()
    sweep.refresh_catalog()
    original = fleet.runner

    def unavailable(argv, timeout):
        if "fleet" in argv:
            return (
                2,
                json.dumps(TRANSPORT_TIMEOUT),
                "",
            )
        return original(argv, timeout)

    sweep.vk.runner = unavailable
    sweep.tick()
    assert not sweep.state.slots
    assert "fleet observation" in sweep.state.data["clearing_reason"]
    sweep.vk.runner = original
    sweep.tick()
    assert recipe.key in sweep.state.slots


def test_storage_shortfall_never_submits_an_impossible_lane(tmp_path: Path) -> None:
    """A waitable batch must not admit a Spark whose free plus evictable disk is short."""

    (tmp_path / "state.json").write_text(FIXTURE.read_text())
    recipes = [FakeRecipe("a", local="cached"), FakeRecipe("b", local="cached")]
    sweep, fleet, clock = make_sweep(
        tmp_path, recipes, [FakeModel("m1", local="cached")]
    )
    sweep.preflight()
    sweep.refresh_catalog()
    blocked_review = json.loads(
        (FIXTURE.parent / "sweep-storage-shortfall.json").read_text()
    )
    # Like every preview, it resolves the revision each assignment would load.
    blocked_review["resolved_assignments"] = [
        {
            "id": f"id-{recipe.slug}",
            "alias": sweep._alias(sweep.recipes[recipe.key]),
            "desired_state": "running",
            "recipe_revision_id": f"rev-{recipe.content}",
        }
        for recipe in recipes
    ]
    fleet.observations.append((("profile", "load", "--review"), 0, blocked_review))
    sweep._apply(
        [
            policy.Placement(sweep.recipes[recipes[0].key], ("spk_a",)),
            policy.Placement(sweep.recipes[recipes[1].key], ("spk_b",)),
        ],
        clock.now(),
    )
    assert recipes[0].key not in sweep.state.slots
    assert recipes[1].key in sweep.state.slots
    wait = SweepStorageWait.model_validate(
        sweep.state.entry(recipes[0].key)["storage_wait"]
    )
    assert wait.reasons[0].code == SweepStorageCode.INSUFFICIENT_DISK
    assert wait.node_ids == {"spk_a"}
    assert sweep.state.entry(recipes[0].key).get("attempts", 0) == 0
    # The saved decision constrains the fallback too, but a new observation
    # after the check interval can reconsider that Spark without manual edits.
    sweep.state.save()
    restarted, _, _ = make_sweep(
        tmp_path, recipes, list(fleet.models.values()), fleet=fleet
    )
    restarted.refresh_catalog()
    blocked_bin = next(b for b in restarted._bins() if b.id == "spk_a")
    assert recipes[0].key in blocked_bin.disk_blocked_recipes
    clock.sleep(sweep.cfg.defer_delay + 1)
    assert not next(
        b for b in restarted._bins() if b.id == "spk_a"
    ).disk_blocked_recipes


def test_cached_recipe_is_ready_while_its_native_model_stays_not_cached(
    tmp_path: Path,
) -> None:
    """Catches readiness read per whole model: a recipe using a few files of a larger
    model is cached by its own row, yet its model row stays not_cached forever."""
    fake = FakeRecipe("partial", ("m1",), local="cached")
    other = FakeRecipe("cold", ("m2",), local="not_cached")
    sweep, _, clock = make_sweep(
        tmp_path, [fake, other], [FakeModel("m1"), FakeModel("m2")]
    )
    sweep.preflight()
    sweep.refresh_catalog()
    recipe = sweep.recipes[fake.key]
    cold = sweep.recipes[other.key]
    sweep.state.downloads[fake.key] = {
        "state": "succeeded",
        "kind": "model",
        "done_at": clock.now(),
        "operation_id": "d1",
    }
    sweep.model_list.complete_started_at = clock.now() + 60  # a later complete pass
    assert sweep.models["m1"].local == "not_cached"
    assert "m1" not in sweep._cached_models()
    assert sweep.ready(recipe)
    assert not sweep.ready(cold)
    sweep.queue = [cold.key, recipe.key]
    assert sweep.ready_candidates() == [recipe]
    plans = [
        policy.GroupPlan(cold.model_set, (cold.key,), 0),
        policy.GroupPlan(recipe.model_set, (recipe.key,), 0),
    ]
    ready = {k for k, r in sweep.recipes.items() if sweep.ready(r)}
    assert policy.order_queue(plans, sweep.recipes, ready=ready, sizes={}) == [
        recipe.key,
        cold.key,
    ]


# ----------------------------------------------------------------------------
# Replay the D3 saved renewal wait without touching a production sweep.


AUTH_REFUSAL = FIXTURES / "sweep-d3-route-refusal.json"


def _failure(status: int, body: object):
    error = urllib.error.HTTPError(
        "https://gateway/v1/systemone",
        status,
        "refused",
        Message(),
        io.BytesIO(json.dumps(body).encode()),
    )
    return _transport_failure(error, "D3_TEXT")


def _resumed(tmp_path: Path):
    recipe = FakeRecipe("d3-edge-vllm-single", local="cached")
    models = [FakeModel("m1", local="cached")]
    sweep, fleet, clock = make_sweep(tmp_path, [recipe], models)
    sweep.refresh_catalog()
    sweep._open_slot(
        policy.Placement(sweep.recipes[recipe.key], ("spk_a",)), "original", clock.now()
    )
    saved = json.loads(AUTH_REFUSAL.read_text())
    saved.pop("response")
    sweep.state.slots[recipe.key].update(saved)
    sweep.state.save()
    resumed, _, _ = make_sweep(tmp_path, [recipe], models, fleet=fleet)
    resumed.refresh_catalog()
    return resumed, recipe, clock, fleet


def test_saved_d3_refusal_is_recorded_immediately_with_case_body_and_releases_lane(
    tmp_path: Path,
):
    sweep, recipe, _, _ = _resumed(tmp_path)
    sweep.note_infra("client-key", "saved renewal incident")
    failure = _failure(403, json.loads(AUTH_REFUSAL.read_text())["response"])
    future: Future[SmokeResult] = Future()
    future.set_result(SmokeResult(ok=False, kind="service", failure=failure))
    sweep.futures[recipe.key] = future
    sweep._advance_smoking(recipe.key, sweep.state.slots[recipe.key])
    sweep.enqueue_finished_cleanup()
    assert recipe.key not in sweep.state.slots
    entry = sweep.state.entry(recipe.key)
    # Recorded now, but a gateway refusal is platform evidence, never the recipe's failure.
    assert entry["status"] == RecipeVerdict.DEFERRED
    assert entry["attempts"] == 1
    assert entry["evidence"]["case"] == "D3_TEXT"
    assert entry["evidence"]["http_status"] == 403
    assert "/vllm/systemone" in entry["evidence"]["body"]
    assert "client-key" not in sweep.state.data["infra"]


@pytest.mark.parametrize("status", [401, 403])
@pytest.mark.parametrize(
    "body",
    [
        {"detail": "Forbidden"},
        {"error": {"type": "auth_error", "message": "policy denied"}},
        "expired_key",
    ],
)
def test_untyped_or_policy_auth_denials_cannot_authorize_renewal(
    status: int, body: object
):
    assert disposition(_failure(status, body)) == Disposition.FAIL


@pytest.mark.parametrize("kind", ["expired_key", "token_not_found_in_db"])
def test_typed_key_failure_wait_is_visible_durable_and_releases_lane_at_deadline(
    tmp_path: Path, kind: str
):
    sweep, recipe, clock, fleet = _resumed(tmp_path)
    slot = sweep.state.slots[recipe.key]
    # A fresh auth failure gets one full lane window, not a fresh window on restart.
    slot.pop("smoke_watch")
    slot["ready_at"] = clock.now()
    failure = _failure(401, {"error": {"type": kind, "message": "key unusable"}})
    assert failure.klass == SmokeAuthClass.CREDENTIAL
    sweep._smoke_wait(recipe.key, slot, failure)
    deadline = slot["smoke_watch"]["wait_deadline"]
    (lane,) = [
        item for items in build_status(sweep)["lanes"].values() for item in items
    ]
    assert lane["waiting_on"].startswith(SweepWaitReason.CLIENT_KEY)
    assert lane["elapsed_s"] == 0
    assert lane["limit_s"] == 1200
    sweep.state.save()
    resumed, _, _ = make_sweep(
        tmp_path,
        [recipe],
        [FakeModel("m1", local="cached")],
        fleet=fleet,
    )
    # Use the saved state, and expire at its persisted boundary without another HTTP call.
    clock.sleep(deadline - clock.now() + 1)
    resumed._advance_smoking(recipe.key, resumed.state.slots[recipe.key])
    resumed.enqueue_finished_cleanup()
    assert recipe.key not in resumed.state.slots
    assert resumed.state.entry(recipe.key).get("attempts", 0) == 0
    assert resumed.state.status(recipe.key) == RecipeVerdict.PENDING
    assert resumed.log.entries()[-1]["code"] == SweepWaitCode.BUDGET_EXHAUSTED


def test_saved_legacy_renewal_wait_cannot_gain_another_window(tmp_path: Path):
    sweep, recipe, _, _ = _resumed(tmp_path)
    slot = sweep.state.slots[recipe.key]
    failure = _failure(401, {"error": {"type": "expired_key", "message": "expired"}})
    sweep._smoke_wait(recipe.key, slot, failure)
    sweep._advance_smoking(recipe.key, slot)
    sweep.enqueue_finished_cleanup()
    assert recipe.key not in sweep.state.slots
    assert sweep.state.entry(recipe.key).get("attempts", 0) == 0

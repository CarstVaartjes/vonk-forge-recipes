"""Verdicts: the sweep follows the Controller's verdicts; cancels and supersessions are no recipe verdict."""

from __future__ import annotations

import json
from concurrent.futures import Future
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from repo_root import FIXTURES
from sweep_fakes import FakeModel, FakeRecipe, Gateway, make_sweep

from spark_sweep import policy, recovery, verdict
from spark_sweep.identity import AcceptedRequest, content_identity
from spark_sweep.lifecycle import (
    LifecycleState,
    RecipeStatus,
    ReconciliationStatus,
    RetestReason,
)
from spark_sweep.policy import Placement, TimeoutPolicy
from spark_sweep.prefetch import PIN_RETRY_MAX_SECONDS, PrefetchConfig, Prefetcher
from spark_sweep.report import build_status
from spark_sweep.smoke import SmokeResult
from spark_sweep.sweep_contract import SweepSlotPhase, SweepWaitCode, SweepWaitReason
from spark_sweep.sweep_support import MAX_REVIEW_FREEING
from spark_sweep.verdict import Disposition, Progress
from spark_sweep.vonkctl import Reply

# ----------------------------------------------------------------------------
# The sweep follows the Controller's verdicts: waits expire into a re-plan, never a recipe failure.
#
# Unit cases drive ``progress_verdict`` and ``disposition`` on vonkctl JSON in the published
# shapes (``tests/fixtures/sweep-verdicts``: ``FleetProfileApplicationView`` and the CLI's
# error document); behaviour cases run the whole sweep on a fake clock.


VERDICTS = FIXTURES / "sweep-verdicts"


HOUR = 3600.0


def _document(name: str) -> dict[str, Any]:
    return json.loads((VERDICTS / f"{name}.json").read_text())


@pytest.fixture
def gateway():
    gateway = Gateway()
    yield gateway
    gateway.stop()


def _timeouts(seconds: float = 600.0) -> TimeoutPolicy:
    return TimeoutPolicy(
        first_start_seconds=seconds, floor_seconds=seconds, cap_seconds=seconds
    )


def _drive(sweep, clock, *, until, limit: int = 2000) -> None:
    """Tick on the fake clock until ``until()`` holds (a bounded number of steps)."""
    for _ in range(limit):
        sweep.tick()
        if until():
            return
        clock.sleep(sweep.cfg.poll_seconds)
    raise AssertionError("the scenario did not settle")


# -- a gated model download ---------------------------------------------------------------
def test_a_model_cache_access_denial_is_the_owners_wait_with_the_page_to_visit() -> (
    None
):
    signal = verdict.download_signal(_document("recipe-operation-access-denied"))
    assert signal.wait is not None
    assert signal.wait.reason is SweepWaitReason.ACCESS_TERMS
    assert signal.wait.detail == (
        "https://huggingface.co/stabilityai/stable-audio-3-small-sfx"
    )
    assert signal.wait.reason in verdict.CONTROLLER_OWNED_WAITS


def test_access_required_is_the_same_wait() -> None:
    """``access_required`` (no token, or the credentials_missing remap) is the owner's too."""
    document = _document("recipe-operation-access-denied")
    failure = next(c for c in document["children"] if c["kind"] == "model-cache")[
        "failure"
    ]
    failure["code"] = "access_required"
    signal = verdict.download_signal(document)
    assert signal.wait is not None
    assert signal.wait.reason is SweepWaitReason.ACCESS_TERMS
    assert signal.wait.detail.startswith("https://huggingface.co/stabilityai/")


def test_an_access_wait_without_a_page_keeps_the_controllers_words() -> None:
    document = _document("recipe-operation-access-denied")
    failure = next(c for c in document["children"] if c["kind"] == "model-cache")[
        "failure"
    ]
    failure["detail"] = "the token lacks access"
    signal = verdict.download_signal(document)
    assert signal.wait is not None
    assert signal.wait.detail == "the token lacks access"


# -- progress_verdict on Controller documents --------------------------------------------
@pytest.mark.parametrize(
    "name", ["queued-retry", "backoff", "admission-pending", "needs-operator"]
)
def test_a_controller_owned_wait_expires_within_its_budget(name: str) -> None:
    watch: dict[str, Any] = {}
    signal = verdict.application_signal(_document(name))
    assert signal.waiting_on
    assert (
        verdict.progress_verdict(signal, watch, window=600, now=0) is Progress.WAITING
    )
    assert (
        verdict.progress_verdict(signal, watch, window=600, now=600) is Progress.WAITING
    )
    assert (
        verdict.progress_verdict(signal, watch, window=600, now=601)
        is Progress.WAIT_EXPIRED
    )
    assert watch["waiting_on"] == signal.waiting_on
    assert watch["wait_started_at"] == 0
    assert watch["wait_deadline"] == 600


@pytest.mark.parametrize("name", ["running-silent", "phase-retry"])
def test_the_works_own_silence_for_a_window_is_stalled(name: str) -> None:
    watch: dict[str, Any] = {}
    signal = verdict.application_signal(_document(name))
    assert signal.waiting_on is None  # a retried phase is the load's own work
    assert verdict.progress_verdict(signal, watch, window=600, now=0) is (
        Progress.PROGRESSING
    )
    assert verdict.progress_verdict(signal, watch, window=600, now=600) is (
        Progress.PROGRESSING
    )
    assert verdict.progress_verdict(signal, watch, window=600, now=601) is (
        Progress.STALLED
    )


def test_a_warning_blocker_is_a_brief_hold_not_a_wait() -> None:
    document = _document("running-silent")
    document["progress"]["blockers"] = [
        {"code": "run-switch.something", "detail": "brief", "severity": "warning"}
    ]
    assert verdict.application_signal(document).waiting_on is None


def test_movement_restarts_own_progress_but_waits_have_a_separate_budget() -> None:
    watch: dict[str, Any] = {}
    silent = verdict.application_signal(_document("running-silent"))
    moved = verdict.application_signal(_document("running-moved"))
    queued = verdict.application_signal(_document("queued-retry"))
    verdict.progress_verdict(silent, watch, window=600, now=0)
    assert verdict.progress_verdict(moved, watch, window=600, now=500) is (
        Progress.PROGRESSING
    )
    # Queuing cannot rewrite the last own-work progress timestamp.
    assert verdict.progress_verdict(queued, watch, window=600, now=10 * HOUR) is (
        Progress.WAITING
    )
    assert (
        verdict.progress_verdict(moved, watch, window=600, now=10 * HOUR + 599)
        is Progress.STALLED
    )


def test_an_unreadable_observation_is_unknown_and_waits() -> None:
    watch: dict[str, Any] = {"signature": [1], "progressed_at": 0.0}
    assert verdict.progress_verdict(None, watch, window=600, now=5000) is (
        Progress.WAITING
    )
    assert watch["progressed_at"] == 0.0
    assert (
        verdict.progress_verdict(None, watch, window=600, now=5601)
        is Progress.WAIT_EXPIRED
    )


# -- disposition ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("cli-transport-timeout", Disposition.WAIT),
        ("cli-busy-429", Disposition.WAIT),
        ("cli-own-field-refusal", Disposition.WAIT),  # the sweep's own field
        ("cli-recipe-refusal", Disposition.FAIL),  # the recipe's own data
    ],
)
def test_cli_errors_are_decided_by_their_published_fields(
    name: str, expected: Disposition
) -> None:
    reply = Reply(("vonkctl",), 2, _document(name), "")
    assert verdict.reply_disposition(reply) is expected


@pytest.mark.parametrize(
    ("failure", "expected"),
    [
        (policy.classify("smoke", "case.M0", "HTTP 503", verdict.SMOKE_BUSY), "wait"),
        (policy.classify("smoke", "case.M0", "401", policy.CLIENT_CREDENTIAL), "wait"),
        (policy.classify("download", "storage.insufficient_capacity", "full"), "wait"),
        (
            policy.classify("smoke", "case.M0", "socket timed out", "smoke-timeout"),
            "observe",
        ),
        (policy.classify("install", "copy.stalled", "x", "copy-stalled"), "observe"),
        (
            policy.classify("review", "run-switch.resource.insufficient_capacity", "x"),
            "observe",
        ),
        (
            policy.classify("review", "run-switch.resource.insufficient_swap", "x"),
            "wait",
        ),
        (policy.classify("start", "run.insufficient_swap", "x"), "wait"),
        (
            policy.classify(
                "review", "run-switch.resource.demand_exceeds_capacity", "x"
            ),
            "fail",
        ),
        (policy.classify("review", "run.inventory_missing", "x"), "wait"),
        (policy.classify("review", "node.gpu_unavailable", "x"), "wait"),
        (policy.classify("review", "run.target_membership_changed", "x"), "wait"),
        (policy.classify("review", "run.mapping_not_ready", "x"), "wait"),
        (policy.classify("review", "run.capacity_busy", "x"), "wait"),
        (
            policy.classify("review", "run-switch.run_admission_unavailable", "x"),
            "wait",
        ),
        (policy.classify("review", "resource.resident_usage_unknown", "x"), "wait"),
        (policy.classify("review", "run.insufficient_memory", "x"), "observe"),
        (policy.classify("start", "recipe.runtime_oom", "x"), "fail"),
        (
            policy.classify("start", "recipe.runtime_oom", "x", verdict.UNATTRIBUTED),
            "observe",
        ),
        (policy.classify("smoke", "case.M0", "wrong", "smoke-assertion"), "fail"),
        (policy.classify("timeout", "load.timeout", "silent"), "fail"),
    ],
)
def test_outcomes_spend_attempts_only_when_uncertain(
    failure: policy.Failure, expected: str
) -> None:
    assert verdict.disposition(failure).value == expected


# -- behaviour on a fake clock -------------------------------------------------------------
def test_a_controller_hold_releases_and_replans_without_an_attempt(
    tmp_path: Path, gateway: Gateway
) -> None:
    # A held admission's wait is the Controller's: its expiry records the content identity.
    held = FakeRecipe(
        "big", ("1" * 64,), content="b" * 64, blocked=True, blocked_for=30 * HOUR
    )
    sweep, fleet, clock = make_sweep(
        tmp_path,
        [held],
        [FakeModel("1" * 64)],
        gateway=gateway,
        timeouts=_timeouts(600),
        poll_seconds=300.0,
    )
    _drive(
        sweep,
        clock,
        until=lambda: any(r["step"] == "requeue" for r in sweep.log.entries()),
    )
    assert held.key not in sweep.state.slots
    assert sweep.state.status(held.key) == "pending"
    assert sweep.state.entry(held.key).get("attempts", 0) == 0
    assert sweep.state.entry(held.key)["not_before"] > clock.now()
    assert not any(c[:2] == ("profile", "cancel") for _, c in fleet.calls)


def test_a_lane_whose_own_progress_is_silent_ends_stalled_with_evidence(
    tmp_path: Path, gateway: Gateway
) -> None:
    silent = FakeRecipe("silent", load_seconds=10**7)
    sweep, fleet, clock = make_sweep(
        tmp_path,
        [silent],
        [FakeModel("m1")],
        gateway=gateway,
        timeouts=_timeouts(600),
    )
    _drive(sweep, clock, until=lambda: sweep.state.status(silent.key) == "deferred")
    entry = sweep.state.entry(silent.key)
    assert entry["failure_class"] == "timeout"
    assert "no progress for" in entry["error"]
    row = next(
        r
        for r in sweep.log.entries()
        if r["recipe"] == silent.key and r["status"] == "deferred"
    )
    assert row["controller_document"]["state"] == "running"  # the document it ended on
    assert any(c[:2] == ("profile", "cancel") for _, c in fleet.calls)


def test_a_busy_smoke_spends_no_attempt(tmp_path: Path, gateway: Gateway) -> None:
    gateway.busy = 3  # 503 three times, then the engine answers
    sweep, _, clock = make_sweep(
        tmp_path, [FakeRecipe("a")], [FakeModel("m1")], gateway=gateway
    )
    _drive(sweep, clock, until=lambda: sweep.state.status("vonk-forge/a") == "passed")
    entry = sweep.state.entry("vonk-forge/a")
    assert entry["attempts"] == 1  # only the pass
    waits = [
        r
        for r in sweep.log.entries()
        if r["step"] == "smoke" and r["status"] == "waiting"
    ]
    assert waits
    assert all(r["failure_class"] == verdict.SMOKE_BUSY for r in waits)
    assert waits[0]["evidence"]["http_status"] == 503


def test_a_refused_load_is_recorded_never_resubmitted_identically(
    tmp_path: Path, gateway: Gateway
) -> None:
    sweep, fleet, clock = make_sweep(
        tmp_path, [FakeRecipe("a")], [FakeModel("m1")], gateway=gateway
    )
    real = fleet.runner
    refusal = _document("cli-recipe-refusal")

    def runner(argv, timeout):
        args = list(argv)
        placement = (
            "load" in args
            and "--request-key" in args
            and "--review" not in args
            and args[args.index("--profile") + 1] == str(sweep.cfg.sweep_profile)
        )
        if placement:
            fleet.calls.append((sweep.cfg.sweep_profile, ("profile", "load")))
            return 2, json.dumps(refusal), ""
        return real(argv, timeout)

    sweep.vk.runner = runner
    _drive(sweep, clock, until=lambda: sweep.state.status("vonk-forge/a") == "failed")
    for _ in range(30):  # the sweep keeps running: nothing places the same plan again
        sweep.tick()
        clock.sleep(sweep.cfg.poll_seconds)
    submits = [c for p, c in fleet.calls if c == ("profile", "load")]
    assert len(submits) == 1
    entry = sweep.state.entry("vonk-forge/a")
    assert entry["code"] == "recipe.invalid_option"
    assert "option_choices" in entry["evidence"]["reply"]


def test_every_requeue_leaves_a_results_row(tmp_path: Path, gateway: Gateway) -> None:
    recipes = [FakeRecipe("a", load_seconds=600), FakeRecipe("b", load_seconds=600)]
    sweep, fleet, clock = make_sweep(
        tmp_path, recipes, [FakeModel("m1")], gateway=gateway
    )

    def owner_takes_the_fleet(_now: float) -> None:
        if sweep.state.slots and not fleet.profiles.get(2, {}).get("latest"):
            fleet.owner_load(2, duration=300)

    clock.hooks.append(owner_takes_the_fleet)
    _drive(
        sweep,
        clock,
        until=lambda: any(r["step"] == "requeue" for r in sweep.log.entries()),
    )
    requeues = [r for r in sweep.log.entries() if r["step"] == "requeue"]
    assert requeues
    for row in requeues:
        assert row["reason"]
        assert row["status"] == "requeued"
        assert row["controller_document"]["id"]  # the application it was last seen in


def test_profile_retry_wait_has_one_current_location() -> None:

    due = "2026-10-21T07:00:00Z"
    signal = verdict.application_signal(
        {"state": LifecycleState.RUNNING, "next_attempt_at": due}
    )
    assert signal.wait is not None
    assert signal.wait.reason == SweepWaitReason.CONTROLLER_RETRY
    assert (
        verdict.application_signal(
            {"state": LifecycleState.RUNNING, "progress": {"retry_due_at": due}}
        ).wait
        is None
    )


@pytest.mark.parametrize(
    ("blockers", "expected"),
    [
        (
            ["resource.resident_usage_unknown", "run-switch.run_admission_blocked"],
            "resource.resident_usage_unknown",
        ),
        (
            ["run-switch.run_admission_blocked", "run.stale_inventory"],
            "run.stale_inventory",
        ),
        (
            ["run-switch.run_admission_blocked", "run.insufficient_memory"],
            "run.insufficient_memory",
        ),
        (
            ["run-switch.run_admission_blocked", "run.insufficient_swap"],
            "run.insufficient_swap",
        ),
        (
            ["run-switch.resource.insufficient_swap", "run.insufficient_memory"],
            "run.insufficient_memory",
        ),
        (
            ["node.gpu_requires_reset", "run-switch.resource.demand_exceeds_capacity"],
            "run-switch.resource.demand_exceeds_capacity",
        ),
        ([], "review.blocked"),
    ],
)
def test_the_deciding_review_blocker_is_picked_over_the_whole_set(
    blockers: list[str], expected: str
) -> None:
    pairs = [(code, f"{code} detail") for code in blockers]
    for ordered in (pairs, pairs[::-1]):
        code, detail = policy.review_blocker(ordered)
        assert code == expected
        assert all(f"{c}: {d}" in detail for c, d in ordered)


def test_a_preparation_blocker_outranks_a_swap_wait_but_not_a_final_word() -> None:
    prep = next(iter(sorted(verdict.PREPARATION_CODES)))
    swap = "run-switch.resource.insufficient_swap"
    final = "resource.demand_exceeds_capacity"
    assert (
        policy.review_blocker([(swap, ""), (prep, "")], verdict.PREPARATION_CODES)[0]
        == prep
    )
    assert (
        policy.review_blocker([(prep, ""), (final, "")], verdict.PREPARATION_CODES)[0]
        == final
    )


def test_a_review_with_only_wrappers_takes_the_first_word() -> None:
    pairs = [
        ("run-switch.run_admission_blocked", "a"),
        ("run-switch.run_admission_unavailable", "b"),
    ]
    assert policy.review_blocker(pairs)[0] == "run-switch.run_admission_blocked"


# ----------------------------------------------------------------------------
# A cancelled receipt that carries a failure is an observed outcome, bounded by repetition.
#
# Recorded incident (2026-11-05, glm-5-3-flash-exl3-k2-0xsero-vllm-single): the Controller ends
# an exhausted image preparation (a 15-minute no-progress timeout) as ``cancelled`` with
# ``failure: {code: recipe_image.preparation_exhausted, retryable: false}``. The sweep read only
# the lifecycle word and asked again about every 76 minutes: 182 requests, 383 such receipts
# across 12 recipes. The receipt is the real terminal one from the live state.
#
# Owner rule (identical-exit retry bound): three identical outcomes on the same content identity
# end deferred with evidence; a content change retries. A supersession cancel names a recovery
# action and is never an outcome.


RECEIPT = FIXTURES / "sweep-verdicts" / "k2-preparation-exhausted-cancel.json"


SUPERSEDED = {
    "code": "recipe_image.superseded_by_newer_revision",
    "retryable": False,
    "recovery_actions": ["download_again"],
}


class Mode:
    """What the Controller answers: the recorded receipt shape, or the fake's own."""

    failure: dict[str, Any] | str | None = "recorded"  # None: no failure at all
    real = False


def _setup(tmp_path: Path):
    sweep, fleet, clock = make_sweep(
        tmp_path,
        [FakeRecipe("a", ("1" * 64,), content="a" * 64)],
        [FakeModel("1" * 64)],
        prefetch=PrefetchConfig(pin_profile=None),
    )
    fleet.api_source_sha = "1" * 40
    sweep.preflight()
    sweep.refresh_catalog()
    sweep.observe_platform()
    key = next(iter(sweep.recipes))
    mode = Mode()
    real = sweep.vk.runner

    def runner(argv, timeout):
        args = list(argv)
        if "progress" in args and not mode.real:
            op = next(
                (
                    o
                    for o in fleet.ops.values()
                    if o["id"] in args or o["request"] in args
                ),
                None,
            )
            if op is not None:
                receipt = json.loads(RECEIPT.read_text())
                receipt["request"]["selector"] = key
                receipt.update(
                    id=op["id"],
                    request_id=op["request"],
                    recipe_content_sha256=op["recipe_content_sha256"],
                    recipe_revision_id=op["recipe_revision_id"],
                )
                if mode.failure is None:
                    receipt.pop("failure")
                    receipt["children"] = []
                elif mode.failure != "recorded":
                    receipt["failure"] = mode.failure
                return 0, json.dumps(receipt), ""
        return real(argv, timeout)

    sweep.vk.runner = runner
    return sweep, fleet, clock, key, mode


def _requests(fleet) -> list[tuple[Any, ...]]:
    return [c for _, c in fleet.calls if c[:2] == ("recipe", "download")]


def _cycle(sweep, fleet, clock, key) -> None:
    """Ask for the download when the sweep would, then read its terminal receipt."""
    clock.sleep(PIN_RETRY_MAX_SECONDS + 1)
    recipe = sweep.recipes[key]
    assert sweep.prefetcher._can_request(recipe, clock.now())
    sweep.prefetcher._request(recipe, "model")
    sweep.prefetcher._poll()  # accepts the parent
    clock.sleep(1)
    sweep.prefetcher._poll()  # reads its terminal receipt


def test_two_exhausted_cancels_ask_again_and_the_third_defers(tmp_path: Path) -> None:
    sweep, fleet, clock, key, _mode = _setup(tmp_path)
    entry = sweep.state.entry(key)
    for expected in (1, 2):
        _cycle(sweep, fleet, clock, key)
        assert len(_requests(fleet)) == expected
        assert entry["status"] == "pending"
        assert entry["exit_repeat"]["count"] == expected
    _cycle(sweep, fleet, clock, key)
    assert len(_requests(fleet)) == 3
    assert entry["status"] == "deferred"
    assert entry["code"] == "recipe_image.preparation_exhausted"
    assert entry["evidence"]["identical_exits"] == 3
    assert key not in [r.key for r in sweep.pending()]
    for _ in range(3):  # nothing asks again, however long it waits
        clock.sleep(10 * PIN_RETRY_MAX_SECONDS)
        sweep.prefetcher._poll()
        assert key not in [r.key for r in sweep.pending()]
    assert len(_requests(fleet)) == 3


def test_a_content_change_reopens_the_deferral_and_a_new_request_is_admitted(
    tmp_path: Path,
) -> None:
    sweep, fleet, clock, key, mode = _setup(tmp_path)
    for _ in range(3):
        _cycle(sweep, fleet, clock, key)
    assert sweep.state.entry(key)["status"] == "deferred"
    ops = len(fleet.ops)
    fleet.recipes[key].content = "b" * 64
    mode.real = True  # the new document is answered by the Controller's own rules
    sweep.refresh_catalog()
    assert sweep.state.entry(key)["status"] == "pending"
    sweep.queue = list(sweep.recipes)
    clock.sleep(PIN_RETRY_MAX_SECONDS + 1)
    for _ in range(5):
        sweep.tick()
        clock.sleep(30)
    assert len(fleet.ops) == ops + 1  # sent and admitted by the fake
    new = list(fleet.ops.values())[-1]
    assert new["recipe_content_sha256"] == "b" * 64


def test_exhausted_then_a_landed_download_resets_the_count(tmp_path: Path) -> None:
    sweep, fleet, clock, key, mode = _setup(tmp_path)
    entry = sweep.state.entry(key)
    for _ in range(2):
        _cycle(sweep, fleet, clock, key)
    assert entry["exit_repeat"]["count"] == 2
    mode.real = True
    clock.sleep(PIN_RETRY_MAX_SECONDS + 1)
    sweep.prefetcher._request(sweep.recipes[key], "model")
    clock.sleep(fleet.download_seconds + 1)
    sweep.prefetcher._poll()
    assert sweep.state.downloads[key]["state"] == "succeeded"
    assert "exit_repeat" not in entry


def test_a_supersession_cancel_is_never_an_outcome(tmp_path: Path) -> None:
    sweep, fleet, clock, key, mode = _setup(tmp_path)
    mode.failure = SUPERSEDED
    entry = sweep.state.entry(key)
    for expected in (1, 2, 3, 4):
        _cycle(sweep, fleet, clock, key)
        assert len(_requests(fleet)) == expected
        assert entry["status"] == "pending"
        assert "exit_repeat" not in entry


def test_a_cancel_without_a_failure_is_asked_again_as_before(tmp_path: Path) -> None:
    sweep, fleet, clock, key, mode = _setup(tmp_path)
    mode.failure = None
    for expected in (1, 2, 3, 4):
        _cycle(sweep, fleet, clock, key)
        assert len(_requests(fleet)) == expected
        assert sweep.state.entry(key)["status"] == "pending"
        assert "exit_repeat" not in sweep.state.entry(key)


def test_a_cancel_with_a_retryable_failure_is_asked_again_as_before(
    tmp_path: Path,
) -> None:
    sweep, fleet, clock, key, mode = _setup(tmp_path)
    mode.failure = {"code": "model_cache.unavailable", "retryable": True}
    for expected in (1, 2, 3, 4):
        _cycle(sweep, fleet, clock, key)
        assert len(_requests(fleet)) == expected
        assert sweep.state.entry(key)["status"] == "pending"


# ----------------------------------------------------------------------------
# A cancel is never a recipe verdict; the sweep never cancels an application a live lane rides.
#
# Recorded incident (2026-10-13, hunyuanocr-1-5-vllm-dflash-single on spark-2297): the
# fastcontext load record, whose lane had passed, followed its superseded application into
# the hunyuanocr load's own application. When the last lane that record had adopted ended,
# the sweep released it and cancelled that application under the live hunyuanocr lane,
# which was waiting on the Controller's retry of its copy. The Controller ended the cancel
# with the copy child's effect unknown and the sweep deferred the recipe on its own cancel.


INCIDENT = FIXTURES / "sweep-verdicts" / "hunyuanocr-cancelled-copy-retry.json"


def _incident() -> dict[str, Any]:
    return json.loads(INCIDENT.read_text())


def _loading(tmp_path: Path):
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
    live = next(iter(sweep.state.data["loads"].values()))
    assert live["app_id"]
    return sweep, fleet, clock, live


def _cancels(fleet) -> list[tuple[Any, ...]]:
    return [c for _, c in fleet.calls if c[:2] == ("profile", "cancel")]


def test_a_finished_load_never_cancels_the_application_a_live_lane_rides(
    tmp_path: Path,
) -> None:
    sweep, fleet, _clock, live = _loading(tmp_path)
    # A load whose lanes ended, bound to the live load's application by a followed
    # supersession: releasing it forgets the record and cancels nothing.
    sweep.state.data["loads"]["finished"] = {
        "request_key": "finished",
        "app_id": live["app_id"],
        "state": "queued",
        "seq": 0,
        "adopted_requests": [],
        "adopted_cleanup_requests": [],
    }
    sweep.release_orphan_load()
    assert "finished" not in sweep.state.data["loads"]
    assert live["request_key"] in sweep.state.data["loads"]
    assert not _cancels(fleet)
    assert fleet.apps[live["app_id"]]["state"] != "cancelled"


def test_a_load_whose_lanes_ended_alone_is_still_cancelled(tmp_path: Path) -> None:
    sweep, fleet, _clock, live = _loading(tmp_path)
    for slot in sweep.state.slots.values():
        slot["phase"] = "finished"
    sweep.release_orphan_load()
    assert [c for c in _cancels(fleet) if live["app_id"] in c]


def test_the_recorded_cancel_requeues_the_recipe_without_a_verdict(
    tmp_path: Path,
) -> None:
    sweep, _fleet, clock, live = _loading(tmp_path)
    key = next(iter(sweep.state.slots))
    attempts = sweep.state.entry(key).get("attempts", 0)
    recorded = {**_incident(), "id": live["app_id"]}
    real = sweep.vk.runner

    def runner(argv, timeout):
        args = list(argv)
        if "progress" in args and live["app_id"] in args:
            return 0, json.dumps(recorded), ""
        return real(argv, timeout)

    sweep.vk.runner = runner
    sweep.advance_slots(clock.now())
    sweep.advance_slots(clock.now())
    entry = sweep.state.entry(key)
    assert entry["status"] == "pending"
    assert entry.get("attempts", 0) == attempts
    assert entry["not_before"] > clock.now()
    rows = [r for r in sweep.log.entries() if r["recipe"] == key]
    assert not [r for r in rows if r["status"] in ("deferred", "failed")]
    requeue = next(r for r in rows if r["step"] == "requeue")
    assert "cause operator" in requeue["reason"]
    assert "effect unknown" in requeue["evidence"]["status_reason"]


def test_a_request_a_newer_load_adopted_is_not_cancelled(tmp_path: Path) -> None:
    sweep, fleet, _clock, live = _loading(tmp_path)
    for slot in sweep.state.slots.values():
        slot["phase"] = "finished"
    # A newer profile load adopted this request: its intent owns the workload.
    sweep.state.data["loads"]["newer"] = {
        "request_key": "newer",
        "app_id": "other-app",
        "state": "queued",
        "seq": 1,
        "adopted_requests": [live["request_key"]],
        "adopted_cleanup_requests": [],
    }
    sweep._release_orphan_load(live)
    assert not [c for c in _cancels(fleet) if live["app_id"] in c]
    assert live["request_key"] not in sweep.state.data["loads"]


def _adopted_pair(tmp_path: Path, gateway, *extra: FakeRecipe):
    """Two lanes in one application: the whole-profile load adopted the first lane's load."""

    bad = FakeRecipe("bad", ("m1",), local="cached", copy_seconds=0, load_seconds=9000)
    other = FakeRecipe("good", ("m2",), local="cached", load_seconds=9000)
    recipes = [bad, other, *extra]
    sweep, fleet, clock = make_sweep(
        tmp_path,
        recipes,
        [FakeModel("m1", local="cached"), FakeModel("m2", local="cached")],
        gateway=gateway,
        only=("bad",),
    )
    sweep.preflight()
    sweep.refresh_catalog()
    sweep._tick()
    clock.sleep(20)
    sweep._tick()
    sweep.cfg = replace(sweep.cfg, only=())
    sweep.refresh_catalog()
    clock.sleep(20)
    sweep._tick()
    old = sweep.state.slots[bad.key]
    loads = sweep.state.data["loads"]
    (older,) = [x for x in loads.values() if not x.get("adopted_requests")]
    (newer,) = [x for x in loads.values() if x.get("adopted_requests")]
    assert newer["adopted_requests"] == [older["request_key"]]
    return sweep, fleet, clock, older, newer, bad, other, old


def test_a_cancel_the_controller_refuses_is_logged_with_its_cause(
    tmp_path: Path, gateway
) -> None:
    sweep, fleet, _clock, older, newer, *_ = _adopted_pair(tmp_path, gateway)
    # A stale record: the sweep does not know the newer load adopted this request.
    newer["adopted_requests"] = []
    for slot in sweep.state.slots.values():
        slot["phase"] = "finished"
    sweep._release_orphan_load(older)
    assert [c for c in _cancels(fleet) if older["app_id"] in c]
    assert fleet.apps[older["app_id"]]["state"] == "running"  # refused: not cancelled
    messages = [e["message"] for e in sweep.state.data["events"]]
    assert any(
        f"cancel of {older['app_id']} failed" in m and "newer selected request" in m
        for m in messages
    )


def test_a_skipped_cancel_does_not_block_a_later_overlapping_load(
    tmp_path: Path, gateway
) -> None:
    third = FakeRecipe("third", ("m1",), local="cached", load_seconds=9000)
    sweep, fleet, clock, older, _newer, bad, other, _ = _adopted_pair(
        tmp_path, gateway, third
    )
    (adopter,) = [k for k in sweep.state.slots if k != bad.key]
    later = next(k for k in (other.key, third.key) if k != adopter)
    sweep.state.slots[bad.key]["phase"] = "finished"
    sweep.release_orphan_load()
    assert not [c for c in _cancels(fleet) if older["app_id"] in c]
    # The next profile load leaves the adopted workload out and overlaps its Spark:
    # it is admitted, and the Controller supersedes what the sweep did not cancel.
    sweep.enqueue_finished_cleanup()
    sweep.queue = [later]
    sweep.schedule(clock.now())
    assert sweep.state.slots[later]["phase"] == "loading"
    assert fleet.apps[older["app_id"]]["state"] == "superseded"


# ----------------------------------------------------------------------------
# A load the Controller replaced is followed or requeued, never recorded as a recipe failure.


SID = "8cb1d3a7-0000-4000-8000-000000000001"


def _entry(sweep, slug: str) -> dict[str, Any]:
    return sweep.state.recipes[f"vonk-forge/{slug}"]


def test_an_automatic_retry_is_adopted_and_the_recipe_passes(tmp_path, gateway) -> None:
    sweep, fleet, _ = make_sweep(
        tmp_path, [FakeRecipe("a")], [FakeModel("m1")], gateway=gateway
    )
    fleet.supersede = ["retry"]
    assert sweep.run() == 0
    entry = _entry(sweep, "a")
    assert entry["status"] == "passed"
    assert "following" in str(sweep.state.data["events"])


def test_a_superseded_intent_without_successor_is_requeued_not_failed(
    tmp_path, gateway
) -> None:
    sweep, fleet, _ = make_sweep(
        tmp_path, [FakeRecipe("a")], [FakeModel("m1")], gateway=gateway
    )
    fleet.supersede = ["intent"]
    assert sweep.run() == 0
    assert _entry(sweep, "a")["status"] == "passed"
    assert "load superseded" in str(sweep.state.data["events"])


def test_supersession_uses_only_the_controller_state_and_successor() -> None:
    first = policy.supersession({"state": "superseded", "superseded_by": SID})
    assert first is not None
    assert first.successor == SID
    assert (
        policy.supersession({"state": "failed", "reason_code": "superseded-by-retry"})
        is None
    )
    assert (
        policy.supersession(
            {
                "state": "failed",
                "status_reason": f"Automatically reconciled by profile retry {SID}",
            }
        )
        is None
    )
    assert policy.supersession({"state": "succeeded"}) is None


def test_earlier_failures_recorded_for_a_superseded_load_are_pending_again(
    tmp_path, gateway
) -> None:
    recipes = [FakeRecipe("a"), FakeRecipe("b", ("m2",))]
    models = [FakeModel("m1"), FakeModel("m2")]
    sweep, fleet, _ = make_sweep(tmp_path, recipes, models, gateway=gateway)
    sweep.run()
    for slug, error in (
        ("a", f"Automatically reconciled by profile retry {SID}"),
        ("b", "container exited with code 1"),
    ):
        _entry(sweep, slug).update(
            status="failed", error=error, failure_class="start", phase="start"
        )
    sweep.state.data["schema"] = 1
    sweep.state.save()
    again, _, _ = make_sweep(tmp_path, recipes, models, fleet=fleet)
    again.run()
    assert _entry(again, "a")["status"] == "passed"
    assert _entry(again, "b")["status"] == "failed"


OLD_APP = "8cb1d3a7-0000-4000-8000-0000000000a1"


NEW_APP = "8cb1d3a7-0000-4000-8000-0000000000a2"


def _two_own_loads(sweep, observed: dict[str, Any]) -> dict[str, Any]:
    """An older load of ours and the later load of ours whose placement replaced it."""
    sweep.state.data["own_loads"] = [
        {"application_id": OLD_APP, "kind": "placement", "request_key": "key-old"},
        {"application_id": NEW_APP, "kind": "placement", "request_key": "key-new"},
    ]
    load = {"request_key": "key-old", "app_id": observed["id"], "state": "running"}
    sweep.state.data["loads"] = {"key-old": load}
    sweep.vk.run = lambda *_args, **_kwargs: Reply(("profile",), 0, observed, "")
    return load


@pytest.mark.parametrize(
    "observed",
    [
        # Hardware 2026-10-16: each placement of profile 90 superseded the previous
        # one, and every older load "followed" it to the newest application.
        {"id": OLD_APP, "state": "superseded", "superseded_by": NEW_APP},
        # A load already following another load's application settles on next look.
        {"id": NEW_APP, "state": "running"},
    ],
)
def test_a_load_without_bound_adoption_never_follows_another_own_load(
    tmp_path, gateway, observed
) -> None:
    sweep, _fleet, _ = make_sweep(
        tmp_path, [FakeRecipe("a")], [FakeModel("m1")], gateway=gateway
    )
    sweep.preflight()
    sweep.refresh_catalog()
    recipe = sweep.recipes["vonk-forge/a"]
    sweep._open_slot(policy.Placement(recipe, ("spk_a",)), "key-old", sweep.clock.now())
    load = _two_own_loads(sweep, observed)

    assert sweep.poll_application()

    assert load["app_id"] != NEW_APP or observed["id"] == NEW_APP
    assert "key-old" not in sweep.state.data["loads"]
    assert sweep.state.data["apps"]["key-old"]["state"] == LifecycleState.SUPERSEDED
    sweep._advance_loading(recipe.key, sweep.state.slots[recipe.key], sweep.clock.now())
    assert sweep.log.entries()[0]["status"] == ReconciliationStatus.REQUEUED


def test_failed_application_does_not_probe_for_an_untyped_continuation(tmp_path):
    sweep, _, _ = make_sweep(tmp_path, [FakeRecipe("a")], [FakeModel("m1")])
    calls = []

    def observe(*args, **kwargs):
        calls.append(args)
        return Reply(args, 0, {"id": OLD_APP, "state": "failed", "progress": {}}, "")

    sweep.vk.run = observe
    load = {"request_key": "key", "app_id": OLD_APP}
    sweep.state.data["loads"]["key"] = load
    assert sweep.poll_application()
    assert len(calls) == 1
    assert "key" not in sweep.state.data["loads"]
    assert sweep.state.data["apps"]["key"]["state"] == "failed"


def _supersede_on_load(fleet, monkeypatch) -> None:
    """Inject whole-fleet supersession while preserving unchanged children/runs."""
    original = fleet._load

    def load(number, data, args):
        previous = data.get("latest")
        reply = original(number, data, args)
        current = data.get("latest")
        if previous and previous != current and number == 90:
            fleet.apps[previous].update(
                state=LifecycleState.SUPERSEDED, superseded_by=current
            )
        return reply

    monkeypatch.setattr(fleet, "_load", load)


@pytest.mark.parametrize("phase", [SweepSlotPhase.LOADING, SweepSlotPhase.SMOKING])
@pytest.mark.parametrize("restart", [False, True])
def test_a_sibling_load_preserves_the_lane_and_its_pass(
    tmp_path, monkeypatch, phase, restart
) -> None:
    recipes = [
        FakeRecipe("a", local="cached", load_seconds=20, adapter="readiness"),
        FakeRecipe("b", local="cached", load_seconds=20, adapter="readiness"),
    ]
    models = [FakeModel("m1", local="cached")]
    sweep, fleet, clock = make_sweep(tmp_path, recipes, models)
    _supersede_on_load(fleet, monkeypatch)
    sweep.preflight()
    sweep.refresh_catalog()
    a, b = recipes
    sweep._apply([policy.Placement(sweep.recipes[a.key], ("spk_a",))], clock.now())
    slot = sweep.state.slots[a.key]
    accepted = AcceptedRequest.read(slot)
    deadline = slot["deadline"]
    original_request = slot["request_key"]
    app = sweep.state.data["loads"][original_request]["app_id"]
    run = next(r["run_id"] for r in fleet.runs if r["recipe"] == a.key)
    pending: Future[SmokeResult] = Future()
    if phase == SweepSlotPhase.SMOKING:
        clock.sleep(20)
        sweep.advance_slots(clock.now())
        sweep.futures[a.key] = pending
    assert slot["phase"] == phase

    # Catalog drift cannot rebind the content already accepted by this lane.
    sweep.recipes[a.key] = replace(sweep.recipes[a.key], content_sha256="e" * 64)
    sweep._apply([policy.Placement(sweep.recipes[b.key], ("spk_b",))], clock.now())
    latest = fleet.profiles[90]["latest"]
    assert fleet.apps[app]["superseded_by"] == latest
    assert {x["assignment_name"] for x in fleet.profiles[90]["assignments"]} == {
        sweep.state.slots[a.key]["alias"],
        sweep.state.slots[b.key]["alias"],
    }
    assert next(r["run_id"] for r in fleet.runs if r["recipe"] == a.key) == run
    if restart:
        sweep.state.save()
        sweep, _, _ = make_sweep(tmp_path, recipes, models, fleet=fleet)
        sweep.preflight()
        sweep.refresh_catalog()
        if phase == SweepSlotPhase.SMOKING:
            # A resumed smoke has a fresh in-flight future.
            pending = Future()
            sweep.futures[a.key] = pending
    # Poll the successor first, including a terminal receipt, as can happen
    # after JSON state reload sorts request keys into a different order.
    sweep.state.data["loads"] = dict(reversed(list(sweep.state.data["loads"].items())))
    sweep.advance_slots(clock.now())
    assert sweep.state.slots[a.key]["phase"] == phase
    clock.sleep(20)
    sweep.advance_slots(clock.now())
    slot = sweep.state.slots[a.key]
    assert slot["phase"] == SweepSlotPhase.SMOKING
    assert slot["run_id"] == run
    assert slot["deadline"] == deadline
    assert AcceptedRequest.read(slot) == accepted
    if phase == SweepSlotPhase.SMOKING:
        assert sweep.futures[a.key] is pending
        pending.set_result(SmokeResult(True, "readiness-only"))
    sweep.advance_slots(clock.now())
    assert sweep.state.entry(a.key)["status"] == RecipeStatus.PASSED
    rows = [row for row in sweep.log.entries() if row["recipe"] == a.key]
    assert not any(row["status"] == ReconciliationStatus.REQUEUED for row in rows)
    passed = next(row for row in rows if row["status"] == RecipeStatus.PASSED)
    assert passed["request_key"] == original_request
    assert not any(args[:2] == ("profile", "cancel") for _, args in fleet.calls)


@pytest.mark.parametrize("count", [2, 3, 8, 17])
def test_alternating_lane_loads_make_progress_without_supersede_churn(
    tmp_path, monkeypatch, count
) -> None:
    recipes = [
        FakeRecipe(f"r{i}", local="cached", load_seconds=20, adapter="readiness")
        for i in range(count)
    ]
    sweep, fleet, clock = make_sweep(
        tmp_path, recipes, [FakeModel("m1", local="cached")]
    )
    _supersede_on_load(fleet, monkeypatch)
    sweep.preflight()
    sweep.refresh_catalog()
    for index, recipe in enumerate(recipes):
        sweep._apply(
            [
                policy.Placement(
                    sweep.recipes[recipe.key], (("spk_a", "spk_b")[index % 2],)
                )
            ],
            clock.now(),
        )
        assert recipe.key in sweep.state.slots
        sweep.advance_slots(clock.now())
        clock.sleep(10)
        sweep.advance_slots(clock.now())
        sweep.advance_slots(clock.now())
        assert (
            sum(
                sweep.state.entry(r.key)["status"] == RecipeStatus.PASSED
                for r in recipes
            )
            == index
        )
        sweep.cleanup_finished()
    clock.sleep(10)
    sweep.advance_slots(clock.now())
    sweep.advance_slots(clock.now())
    assert all(
        sweep.state.entry(r.key)["status"] == RecipeStatus.PASSED for r in recipes
    )
    assert not any(
        row["status"] == ReconciliationStatus.REQUEUED for row in sweep.log.entries()
    )
    assert len(fleet.apps) == count
    assert not any(args[:2] == ("profile", "cancel") for _, args in fleet.calls)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("application_id", SID),
        ("node_ids", ["spk_b"]),
        ("plan_digest", "invalid"),
        ("workload_intent_ordinal", 0),
        ("assignment_ids", []),
    ],
)
def test_unbound_adoption_cannot_submit_or_carry_a_lane(
    tmp_path, monkeypatch, field, value
) -> None:
    recipes = [FakeRecipe("a", local="cached"), FakeRecipe("b", local="cached")]
    sweep, fleet, clock = make_sweep(
        tmp_path, recipes, [FakeModel("m1", local="cached")]
    )
    sweep.preflight()
    sweep.refresh_catalog()
    a, b = recipes
    sweep._apply([policy.Placement(sweep.recipes[a.key], ("spk_a",))], clock.now())
    request = sweep.state.slots[a.key]["request_key"]
    original = fleet._load

    def corrupt_review(number, data, args):
        code, document = original(number, data, args)
        if "--review" in args:
            document["effects"]["adopted"][0][field] = value
        return code, document

    monkeypatch.setattr(fleet, "_load", corrupt_review)
    sweep._apply([policy.Placement(sweep.recipes[b.key], ("spk_b",))], clock.now())
    assert b.key not in sweep.state.slots
    assert sweep.state.slots[a.key]["request_key"] == request
    assert len(fleet.apps) == 1
    assert not list(sweep.log.entries())


@pytest.mark.parametrize("binds", [False, True])
def test_pending_admission_protects_profile_then_releases_other_lane(tmp_path, binds):

    a = FakeRecipe(
        "a",
        content="a" * 64,
        digests=("1" * 64,),
        local="cached",
        blocked=True,
        blocker_code="profile.preparation_unavailable",
    )
    b = FakeRecipe("b", content="b" * 64, digests=("1" * 64,), local="cached")
    sweep, fleet, clock = make_sweep(
        tmp_path,
        [a, b],
        [FakeModel("1" * 64, local="cached")],
        blocked_release_seconds=30,
    )
    edits = fleet.superseded_pending
    sweep.preflight()
    sweep.refresh_catalog()
    sweep._tick()
    assert not edits  # no profile mutation while the first admission is unbound
    slot = sweep.state.slots[a.key]
    request = slot["request_key"]
    application = sweep.state.data["loads"][request]["app_id"]
    sweep._tick()
    wait = build_status(sweep)["profile_edit_wait"]
    assert wait["wait"]["reason"] == SweepWaitReason.ADMISSION
    assert application in wait["waiting_on"]
    assert wait["wait_deadline"] == slot["watch"]["wait_deadline"]
    # The idle alarm names the hold placement applies, not a generic guess.
    assert application in sweep._lane_holds()["spk_b"]
    # Finished-lane cleanup must obey the same pre-edit boundary as placement.
    sweep.state.data["cleanup"] = {"old-lane": {"next_check": 0, "attempts": 0}}
    sweep.cleanup_finished()
    assert "old-lane" in sweep.state.data["cleanup"]
    for _ in range(4):
        clock.sleep(10)
        if binds:
            fleet.apps[application]["blocked"] = False
        sweep._tick()
        if b.key in sweep.state.slots:
            break
    assert all(at > slot["watch"]["wait_deadline"] for at, _ in edits)
    if binds:
        assert not edits
        assert fleet.apps[application]["state"] != LifecycleState.SUPERSEDED
    assert b.key in sweep.state.slots
    assert sweep.state.slots[b.key]["request_key"] != request
    assert sweep.state.data["loads"][sweep.state.slots[b.key]["request_key"]]["app_id"]
    if not binds:
        entry = sweep.state.entry(a.key)
        assert entry["wait_deferral"]["code"] == SweepWaitCode.BUDGET_EXHAUSTED
        assert entry["controller_wait"]["application_id"] == application
        assert entry.get("attempts", 0) == 0
        assert clock.now() <= slot["watch"]["wait_deadline"] + 10
        # B's request retired A's unbound admission: nothing waits on that receipt
        # any more (B's load is not A's), so A is planned again at a named time
        # rather than held for ever.
        for _ in range(4):
            if not sweep.controller_wait_holds()[a.key].live:
                break
            clock.sleep(fleet.admission_retry_seconds)
            sweep._refresh_controller_waits(clock.now())
        assert [app for _, app in edits] == [application]
        assert fleet.apps[application]["state"] == LifecycleState.SUPERSEDED
        hold = sweep.controller_wait_holds()[a.key]
        assert hold.application_id == application
        assert not hold.live
        assert hold.not_before is not None
        assert a.key not in {r.key for r in sweep.ready_candidates()}
        clock.t = hold.not_before
        assert a.key in {r.key for r in sweep.ready_candidates()}
    assert build_status(sweep)["profile_edit_wait"] is None


@pytest.mark.parametrize("cleanup", [False, True])
def test_pending_lane_holds_edits_without_reviews_with_many_candidates(
    tmp_path, cleanup
):
    recipes = [
        FakeRecipe(
            "a",
            local="cached",
            blocked=True,
            blocker_code="profile.preparation_unavailable",
        ),
        *(FakeRecipe(f"r{i}", local="cached") for i in range(5)),
    ]
    sweep, fleet, clock = make_sweep(
        tmp_path,
        recipes,
        [FakeModel("m1", local="cached")],
        blocked_release_seconds=30,
    )
    edits = fleet.superseded_pending
    sweep.preflight()
    sweep.refresh_catalog()
    sweep._tick()
    if cleanup:
        sweep.state.data["cleanup"] = {"old-lane": {"next_check": 0, "attempts": 0}}
    for _ in range(2):
        fleet.calls.clear()
        sweep._tick()
        reviews = [
            args
            for number, args in fleet.calls
            if number == 90 and args[:2] == ("profile", "load") and "--review" in args
        ]
        # The lane's own receipt shows the unbound admission; no preview is needed.
        assert not reviews
        assert not edits
        assert len(sweep.state.slots) == 1
        clock.sleep(5)


def _pending_lane(tmp_path, **overrides):
    recipes = [
        FakeRecipe(
            "a",
            local="cached",
            blocked=True,
            blocker_code="profile.preparation_unavailable",
        ),
        FakeRecipe("b", local="cached"),
    ]
    sweep, fleet, clock = make_sweep(
        tmp_path,
        recipes,
        [FakeModel("m1", local="cached")],
        blocked_release_seconds=30,
        only=("a",),
        **overrides,
    )
    edits = fleet.superseded_pending
    sweep.preflight()
    sweep.refresh_catalog()
    sweep._tick()
    sweep._tick()
    slot = sweep.state.slots[recipes[0].key]
    application = sweep.state.data["loads"][slot["request_key"]]["app_id"]
    sweep.cfg = replace(sweep.cfg, only=())
    sweep.refresh_catalog()
    return sweep, fleet, clock, slot, application, edits


def test_decided_clearing_waits_for_pending_application_without_review(tmp_path):
    sweep, fleet, clock, slot, application, edits = _pending_lane(tmp_path)
    # The capacity review already decided to clear. No cleanup receipt exists yet.
    sweep.state.data["cleared_for"] = ["vonk-forge/b"]
    sweep._request_clearing()
    for _ in range(2):
        fleet.calls.clear()
        sweep._tick()
        reviews = [
            args
            for number, args in fleet.calls
            if number == 90 and args[:2] == ("profile", "load") and "--review" in args
        ]
        assert not reviews
        status = build_status(sweep)
        wait = status.get("profile_edit_wait")
        assert wait is not None
        assert wait["wait"]["reason"] == SweepWaitReason.ADMISSION
        assert application in sweep.state.data["clearing_refusal"] == wait["waiting_on"]
        assert wait["wait_deadline"] == slot["watch"]["wait_deadline"]
        assert not edits
        clock.sleep(5)
        sweep._request_clearing()


@pytest.mark.parametrize("idle", ["pause", "empty", "takeover"])
def test_tick_clears_profile_edit_wait_when_placement_does_not_run(
    tmp_path, monkeypatch, idle
):
    sweep, fleet, clock, slot, application, _ = _pending_lane(tmp_path)
    sweep._tick()
    assert build_status(sweep).get("profile_edit_wait")
    fleet.apps[application]["blocked"] = False
    if idle == "pause":
        monkeypatch.setattr(sweep, "_observe_owner", lambda now: None)
        sweep.owner_status = replace(sweep.owner_status, paused=True)
    elif idle == "empty":
        sweep.cfg = replace(sweep.cfg, only=("a",))
    else:
        monkeypatch.setattr(sweep, "_take_over", lambda *args, **kwargs: False)
    clock.sleep(5)
    # A cleanup still needs a fresh guard when scheduling has no candidates.
    if idle != "pause":
        sweep.state.data["cleanup"] = {"old-lane": {"next_check": 0, "attempts": 0}}
    sweep._tick()
    assert slot["phase"] == SweepSlotPhase.LOADING
    assert "vonk-forge/b" not in sweep.state.slots
    assert build_status(sweep)["profile_edit_wait"] is None
    if idle != "pause":
        assert not sweep.state.data["cleanup"]


@pytest.mark.parametrize("unreadable", [False, True])
def test_partitioned_review_heals_and_admits_within_lane_bound(
    tmp_path, monkeypatch, unreadable
):
    sweep, fleet, clock, slot, application, edits = _pending_lane(tmp_path)
    deadline = slot["watch"]["wait_deadline"]
    original = fleet._load
    partitioned = True

    def review(number, data, args):
        if number == 90 and "--review" in args and partitioned:
            return (0, {"unreadable": True}) if unreadable else (1, None)
        return original(number, data, args)

    monkeypatch.setattr(fleet, "_load", review)
    for _ in range(2):
        clock.sleep(5)
        sweep._tick()
        wait = build_status(sweep).get("profile_edit_wait")
        assert wait is not None
        assert application in wait["waiting_on"]
        assert wait["wait_deadline"] == deadline
        assert "vonk-forge/b" not in sweep.state.slots
        assert not edits
    partitioned = False
    fleet.apps[application]["blocked"] = False
    clock.sleep(5)
    sweep._tick()
    assert "vonk-forge/b" in sweep.state.slots
    assert clock.now() < deadline
    assert build_status(sweep)["profile_edit_wait"] is None
    assert not edits


def test_stale_assignment_prune_reuses_profile_edit_readiness(tmp_path):
    recipes = [FakeRecipe(name, local="cached") for name in ("a", "b")]
    sweep, fleet, clock = make_sweep(
        tmp_path, recipes, [FakeModel("m1", local="cached")]
    )
    sweep.preflight()
    sweep.refresh_catalog()
    a, b = (sweep.recipes[recipe.key] for recipe in recipes)
    sweep._apply([policy.Placement(a, ("spk_a",))], clock.now())
    stale = "sweep-stale"
    sweep._remember_own(stale)
    fleet.profiles[90]["assignments"].append(
        {**fleet.profiles[90]["assignments"][0], "assignment_name": stale}
    )
    fleet.calls.clear()
    sweep._apply([policy.Placement(b, ("spk_b",))], clock.now())
    reviews = [
        args
        for number, args in fleet.calls
        if number == 90 and args[:2] == ("profile", "load") and "--review" in args
    ]
    # A bound lane needs no pre-edit preview: one review admits the changed profile.
    assert len(reviews) == 1
    assert b.key in sweep.state.slots
    assert stale not in sweep.state.data["cleanup"]


def test_bound_copying_lane_does_not_hold_the_free_lane(tmp_path):
    a = FakeRecipe("a", ("m1",), local="cached", copy_seconds=3000)
    b = FakeRecipe("b", ("m2",), local="cached")
    sweep, fleet, clock = make_sweep(
        tmp_path,
        [a, b],
        [FakeModel("m1", local="cached"), FakeModel("m2", local="cached")],
        only=("a",),
    )
    sweep.preflight()
    sweep.refresh_catalog()
    sweep._tick()
    request = sweep.state.slots[a.key]["request_key"]
    application = sweep.state.data["loads"][request]["app_id"]
    clock.sleep(20)
    sweep._tick()
    assert sweep.state.slots[a.key]["copying"]
    sweep.cfg = replace(sweep.cfg, only=())
    sweep.refresh_catalog()
    clock.sleep(20)
    sweep._tick()
    # The other Spark loads while the bound copy keeps progressing and is adopted.
    assert b.key in sweep.state.slots
    assert sweep.state.slots[a.key]["phase"] == SweepSlotPhase.LOADING
    assert sweep.state.slots[a.key]["copying"]
    load = sweep.state.data["loads"][sweep.state.slots[b.key]["request_key"]]
    assert load["adopted_requests"] == [request]
    assert fleet.apps[application]["state"] == LifecycleState.RUNNING
    assert build_status(sweep)["profile_edit_wait"] is None


@pytest.mark.parametrize(
    ("state", "operation", "pending", "unbound"),
    [
        # Only a pending admission is superseded by a save (pending_admission.py).
        (LifecycleState.QUEUED, None, True, True),
        (LifecycleState.NEEDS_OPERATOR, None, True, True),
        # Bound: a newer decision adopts its unchanged assignments.
        (LifecycleState.QUEUED, None, False, False),
        (LifecycleState.RUNNING, "8cb1d3a7-0000-4000-8000-000000000002", False, False),
    ],
)
def test_admission_unbound_mirrors_what_a_profile_save_supersedes(
    state, operation, pending, unbound
):
    document = {
        "id": "8cb1d3a7-0000-4000-8000-000000000001",
        "state": state,
        "current_step": 0,
        "current_operation_id": operation,
        "progress": {"admission_pending": pending},
    }
    assert verdict.admission_unbound(document) is unbound


def test_unadopted_bound_lane_names_its_hold_and_stops_the_pass(tmp_path, monkeypatch):
    a = FakeRecipe("a", ("m1",), local="cached", load_seconds=5000)
    rest = [FakeRecipe(f"r{i}", ("m2",), local="cached") for i in range(5)]
    sweep, fleet, clock = make_sweep(
        tmp_path,
        [a, *rest],
        [FakeModel("m1", local="cached"), FakeModel("m2", local="cached")],
        only=("a",),
        idle_alert_seconds=30,
    )
    sweep.preflight()
    sweep.refresh_catalog()
    sweep._tick()
    alias = sweep.state.slots[a.key]["alias"]
    original = fleet._load

    def unadopted(number, data, args):
        code, document = original(number, data, args)
        if "--review" in args:
            document["effects"]["adopted"] = []
        return code, document

    monkeypatch.setattr(fleet, "_load", unadopted)
    sweep.cfg = replace(sweep.cfg, only=())
    sweep.refresh_catalog()
    for _ in range(5):
        clock.sleep(10)
        fleet.calls.clear()
        sweep._tick()
        adds = [
            args
            for number, args in fleet.calls
            if number == sweep.cfg.sweep_profile and args[:2] == ("profile", "add")
        ]
        # One candidate pays add, review and remove; the pass then stops on the
        # named hold instead of repeating it for every other candidate.
        assert len(adds) <= 1
        assert set(sweep.state.slots) == {a.key}
    hold = sweep._lane_holds()["spk_b"]
    assert f"loading lane(s) {alias} not adopted" in hold
    assert "retry at" in hold
    (alert,) = build_status(sweep)["alerts"]
    assert f"{alias} not adopted by the review of the edited profile" in alert
    # Adoption binds again: the free Spark is placed in the next pass.
    monkeypatch.setattr(fleet, "_load", original)
    clock.sleep(sweep.cfg.retry_delay)
    sweep._tick()
    assert len(sweep.state.slots) == 2
    assert "not adopted" not in sweep._lane_holds()["spk_b"]


def test_a_followed_successor_holds_edits_until_its_admission_is_observed(tmp_path):
    a = FakeRecipe("a", ("m1",), local="cached", copy_seconds=3000)
    b = FakeRecipe("b", ("m2",), local="cached")
    sweep, fleet, clock = make_sweep(
        tmp_path,
        [a, b],
        [FakeModel("m1", local="cached"), FakeModel("m2", local="cached")],
        only=("a",),
    )
    sweep.preflight()
    sweep.refresh_catalog()
    sweep._tick()
    clock.sleep(20)
    sweep._tick()
    slot = sweep.state.slots[a.key]
    load = sweep.state.data["loads"][slot["request_key"]]
    assert slot["copying"]
    assert load["admission_unbound"] is False
    # The Controller continues A as a successor the sweep has not observed yet.
    fleet.supersede = ["retry"]
    sweep.cfg = replace(sweep.cfg, only=())
    sweep.refresh_catalog()
    clock.sleep(20)
    sweep._tick()
    assert fleet.apps[load["app_id"]].get("successor_of")
    assert b.key not in sweep.state.slots
    wait = build_status(sweep)["profile_edit_wait"]
    # No dependency wait: the lane's own stall deadline bounds the hold.
    assert "wait" not in slot["watch"]
    assert wait["wait_deadline"] == (
        slot["watch"]["progressed_at"] + sweep._load_window(slot)
    )
    clock.sleep(20)
    sweep._tick()
    # Observed bound: the successor is carried by adoption and B is placed.
    assert load["admission_unbound"] is False
    assert b.key in sweep.state.slots
    assert build_status(sweep)["profile_edit_wait"] is None


# ----------------------------------------------------------------------------
# A cause the Controller or the fleet can still change is followed or retried, not a recipe failure.


def _refusing(fleet, times: int | None):
    """Review refuses on capacity ``times`` times (always when None), then reviews as usual."""

    real = fleet._load
    refused = []

    def load(n, data, a):
        if "--review" in a and (times is None or len(refused) < times):
            refused.append(1)
            return 2, {
                "allowed": False,
                **fleet.review_assignments(data),
                "effects": {"runs": []},
                "admission_decisions": [
                    {
                        "alias": "a",
                        "allowed": False,
                        "blockers": [
                            {
                                "code": "run-switch.resource.insufficient_capacity",
                                "detail": "7603704832 bytes short of the reserve",
                            }
                        ],
                    }
                ],
            }
        return real(n, data, a)

    fleet._load = load
    return refused


def test_a_capacity_refusal_that_clearing_undoes_is_requeued_not_failed(
    tmp_path, gateway
) -> None:
    sweep, fleet, _ = make_sweep(
        tmp_path, [FakeRecipe("a")], [FakeModel("m1")], gateway=gateway
    )
    refused = _refusing(fleet, times=1)
    assert sweep.run() == 0
    assert len(refused) == 1
    assert _entry(sweep, "a")["status"] == "passed"
    assert "clearing the fleet and trying again" in str(sweep.state.data["events"])


def _waits(sweep, key: str) -> list[dict[str, Any]]:
    return [
        r
        for r in sweep.log.entries()
        if r.get("recipe") == key and r.get("disposition") == verdict.Disposition.WAIT
    ]


def test_a_capacity_refusal_that_outlasts_clearing_waits(tmp_path, gateway) -> None:
    # A Controller build (or any holder clearing cannot stop) keeps the room past the
    # clearings: it waits and is reviewed again (the Controller owns the fit).
    sweep, fleet, _ = make_sweep(
        tmp_path, [FakeRecipe("a")], [FakeModel("m1")], gateway=gateway
    )
    refused = _refusing(fleet, times=MAX_REVIEW_FREEING + 3)
    assert sweep.run() == 0
    entry = _entry(sweep, "a")
    assert entry["status"] == "passed"
    assert len(refused) == MAX_REVIEW_FREEING + 3  # reviewed again after each wait
    assert len(_waits(sweep, "vonk-forge/a")) >= 3
    rows = [r for r in sweep.log.entries() if r.get("recipe") == "vonk-forge/a"]
    assert not [r for r in rows if r.get("status") in ("deferred", "failed")]


def test_a_recipe_declaring_more_than_an_idle_spark_is_placed_and_passes(
    tmp_path, gateway
) -> None:
    # The Controller tries one oversized estimate on a Spark that holds nothing.
    huge = FakeRecipe("huge", memory=128 * 10**9)
    sweep, _, _ = make_sweep(tmp_path, [huge], [FakeModel("m1")], gateway=gateway)
    assert sweep.run() == 0
    assert _entry(sweep, "huge")["status"] == "passed"


def test_a_stored_review_capacity_deferral_is_reopened_and_passes(
    tmp_path, gateway
) -> None:
    recipe = FakeRecipe("a")
    first, fleet, _ = make_sweep(tmp_path, [recipe], [FakeModel("m1")], gateway=gateway)
    first.refresh_catalog()
    first.state.entry(recipe.key).update(
        status="deferred",
        phase="review",
        failure_class="capacity",
        code="run-switch.resource.insufficient_capacity",
        attempts=1,
        evidence={"demand_exceeds_idle_spark": True},
        verdict_identity=content_identity(first.recipes[recipe.key]).model_dump(
            mode="json"
        ),
    )
    first.state.save()
    resumed, _, _ = make_sweep(tmp_path, [recipe], [FakeModel("m1")], fleet=fleet)
    assert resumed.run() == 0
    assert resumed.state.recipes[recipe.key]["status"] == "passed"


def test_a_failed_application_the_controller_gave_up_on_is_recorded(
    tmp_path, gateway
) -> None:
    sweep, fleet, _ = make_sweep(
        tmp_path, [FakeRecipe("a")], [FakeModel("m1")], gateway=gateway
    )
    fleet.supersede = ["failed-repeated"]
    sweep.run()
    entry = _entry(sweep, "a")
    assert (entry["status"], entry["phase"]) == ("deferred", "start")


@pytest.mark.parametrize("solo_refused", [False, True])
def test_one_refused_lane_does_not_starve_an_admitted_sibling(
    tmp_path, gateway, solo_refused
) -> None:
    """A build holds a's Spark; the rejected batch must be reviewed again with b alone."""
    sweep, fleet, _ = make_sweep(
        tmp_path,
        [FakeRecipe("a", memory=100 * 10**9), FakeRecipe("b", memory=100 * 10**9)],
        [FakeModel("m1")],
        gateway=gateway,
    )
    real = fleet._load
    refused = _refusing(fleet, times=None)
    refusing = fleet._load
    admitted = []

    def load(n, data, a):
        aliases = {item["assignment_name"] for item in data["assignments"]}
        if "--review" in a and "a" in aliases and not admitted:
            status, document = refusing(n, data, a)
            if "b" in aliases:
                document["admission_decisions"].append({"alias": "b", "allowed": True})
            return status, document
        if "--review" in a and aliases == {"b"} and solo_refused:
            status, document = refusing(n, data, a)
            document["admission_decisions"][0]["alias"] = "b"
            return status, document
        if "--review" not in a and aliases == {"b"}:
            admitted.append(aliases)
        return real(n, data, a)

    fleet._load = load

    fleet.runs.clear()
    sweep.preflight()
    sweep.refresh_catalog()
    sweep._apply(
        [
            Placement(sweep.recipes[f"vonk-forge/{slug}"], (node,))
            for slug, node in (("a", "spk_a"), ("b", "spk_b"))
        ],
        sweep.clock.now(),
    )
    assert bool(admitted) is not solo_refused
    assert len(refused) == (2 if solo_refused else 1)
    assert ("vonk-forge/b" in sweep.state.slots) is not solo_refused
    assert "vonk-forge/a" not in sweep.state.slots
    if not solo_refused:
        assert sweep.run() == 0
        assert all(_entry(sweep, slug)["status"] == "passed" for slug in ("a", "b"))


# ----------------------------------------------------------------------------
# A deferred (blocked-platform) recipe has one exit: the Controller release it failed on changed.


def _deferred(tmp_path: Path, _monkeypatch, release: str):
    sweep, fleet, _ = make_sweep(
        tmp_path,
        [FakeRecipe("a", ("1" * 64,), content="a" * 64)],
        [FakeModel("1" * 64)],
    )
    fleet.api_source_sha = release
    release_box[:] = [fleet]
    sweep.preflight()
    sweep.refresh_catalog()
    sweep.observe_platform()
    key = next(iter(sweep.recipes))
    entry = sweep.state.entry(key)
    entry.update(
        status="deferred",
        failure_class="start",
        code="application.failed",
        release=release,
    )
    return sweep, key, entry


release_box: list[Any] = []


def _deploy(sweep, release: str) -> None:
    release_box[0].api_source_sha = release
    sweep.observe_platform()


def test_a_deferred_recipe_is_not_retried_on_the_same_release(tmp_path, monkeypatch):
    sweep, _key, entry = _deferred(tmp_path, monkeypatch, "1" * 40)
    sweep.requeue_for_changed_owner()
    assert entry["status"] == "deferred"
    assert not entry.get("recovery_history")


def test_a_deferred_recipe_is_requeued_once_when_the_release_changes(
    tmp_path, monkeypatch
):
    sweep, _key, entry = _deferred(tmp_path, monkeypatch, "1" * 40)
    _deploy(sweep, "2" * 40)
    sweep.requeue_for_changed_owner()
    assert entry["status"] == "pending"
    assert entry["recovery_history"][-1]["basis"] == {"controller_release": "2" * 40}
    # Failing again on rel-2 records rel-2; the same release never reopens it twice.
    entry.update(status="deferred", release="2" * 40)
    sweep.requeue_for_changed_owner()
    assert entry["status"] == "deferred"


def test_a_failed_recipe_is_unaffected_by_a_release_change(tmp_path, monkeypatch):
    sweep, _key, entry = _deferred(tmp_path, monkeypatch, "1" * 40)
    entry["status"] = "failed"
    _deploy(sweep, "2" * 40)
    sweep.requeue_for_changed_owner()
    assert entry["status"] == "failed"
    assert not entry.get("recovery_history")


@pytest.mark.parametrize(
    "klass", ["start", "timeout", "smoke", "download", *sorted(verdict.OBSERVE_CLASSES)]
)
def test_every_deferred_state_has_a_named_exit_when_the_platform_changes(klass):
    deferred = {"status": "deferred", "failure_class": klass, "release": "1" * 40}
    assert recovery.changed_release(deferred, "1" * 40) is None
    assert recovery.changed_release(deferred, None) is None
    expected = {"controller_release": "2" * 40}
    assert recovery.changed_release(deferred, "2" * 40) == expected
    # A failure that recorded no release (platform unreadable then, or an older entry).
    assert recovery.changed_release({**deferred, "release": None}, "2" * 40) == expected
    absent = {k: v for k, v in deferred.items() if k != "release"}
    assert recovery.changed_release(absent, "2" * 40) == expected
    assert recovery.changed_release({**deferred, "status": "failed"}, "2" * 40) is None


def test_an_unclassified_class_still_defers_without_recipe_blame():
    failure = policy.classify("start", "application.failed", "unknown")
    assert verdict.disposition(failure) is verdict.Disposition.FAIL


def test_a_named_owner_fault_without_an_observed_basis_still_has_an_exit():
    fault = {"status": "deferred", "code": "arguments", "release": "1" * 40}
    assert recovery.changed_release(fault, "2" * 40) == {"controller_release": "2" * 40}
    owned = {**fault, "recovery_basis": {"owner": "client", "source_sha": "x"}}
    assert recovery.changed_release(owned, "2" * 40) is None


def test_a_download_that_fails_after_a_release_flip_is_retested_once_on_the_new_release(
    tmp_path, monkeypatch
):

    sweep, key, entry = _deferred(tmp_path, monkeypatch, "1" * 40)
    recipe = sweep.recipes[key]
    sweep.prefetcher.release = lambda: sweep.release_sha
    # A download record is created by the prefetcher with the release it started on.
    sweep.state.downloads[key] = {
        "state": "failed",
        "operation_id": "op-1",
        "request_key": "rk-1",
        "request_intent": {
            "recipe_key": key,
            "content_sha256": recipe.content_sha256,
            "revision_id": recipe.revision_id,
        },
        "release": "1" * 40,
        "accepted_content": AcceptedRequest(
            request_key="rk-1", recipe=recipe
        ).model_dump(mode="json"),
    }
    entry["status"] = "pending"
    _deploy(sweep, "2" * 40)  # the release flips while the download runs
    sweep._download_failed(
        key,
        policy.classify("download", "download.failed", "unknown"),
        "op-1",
        model_level=False,
    )
    assert entry["status"] == "deferred"
    assert entry["release"] == "1" * 40
    sweep.requeue_for_changed_owner()
    assert entry["status"] == "pending"
    assert entry["retest"]["reason"] == RetestReason.RELEASE_CHANGED
    # The download retest path accepts the release retest: it asks for the request's receipt.
    before = len(
        [c for _, c in release_box[0].calls if c[:2] == ("recipe", "progress")]
    )
    Prefetcher._terminal_retest(
        sweep.prefetcher, recipe, sweep.state.downloads[key], sweep.clock.now() + 10**6
    )
    after = len([c for _, c in release_box[0].calls if c[:2] == ("recipe", "progress")])
    assert after == before + 1
    # One retest per release.
    entry.update(status="deferred", release="2" * 40)
    sweep.requeue_for_changed_owner()
    assert entry["status"] == "deferred"


def test_a_load_started_while_the_platform_was_unreadable_is_retested_once(tmp_path):
    sweep, fleet, clock = make_sweep(
        tmp_path,
        [FakeRecipe("a", ("1" * 64,), content="a" * 64, local="cached")],
        [FakeModel("1" * 64, local="cached")],
    )
    fleet.api_source_sha = None  # the platform reply names no release
    sweep.preflight()
    sweep.refresh_catalog()
    sweep.queue = list(sweep.recipes)
    sweep.cached_models = sweep._cached_models()
    sweep.observe_platform()
    sweep.schedule(clock.now())
    key = next(iter(sweep.state.slots))
    assert sweep.state.slots[key]["release"] is None
    fleet.api_source_sha = "2" * 40
    sweep.observe_platform()
    sweep._record_failure(
        key, policy.classify("start", "application.failed", "unknown"), None
    )
    entry = sweep.state.entry(key)
    assert entry["status"] == "deferred"
    assert entry["release"] is None
    sweep.requeue_for_changed_owner()
    assert entry["status"] == "pending"
    assert entry["recovery_history"][-1]["basis"] == {"controller_release": "2" * 40}
    entry.update(status="deferred", release="2" * 40)
    sweep.requeue_for_changed_owner()
    assert entry["status"] == "deferred"


def test_a_release_that_flips_mid_load_is_recorded_against_the_one_the_load_started_on(
    tmp_path,
):
    sweep, fleet, clock = make_sweep(
        tmp_path,
        [FakeRecipe("a", ("1" * 64,), content="a" * 64, local="cached")],
        [FakeModel("1" * 64, local="cached")],
    )
    fleet.api_source_sha = "1" * 40
    sweep.preflight()
    sweep.refresh_catalog()
    sweep.queue = list(sweep.recipes)
    sweep.cached_models = sweep._cached_models()
    sweep.observe_platform()
    sweep.schedule(clock.now())
    key = next(iter(sweep.state.slots))
    fleet.api_source_sha = "2" * 40
    sweep.observe_platform()
    assert sweep.release_sha == "2" * 40
    sweep._record_failure(
        key, policy.classify("start", "application.failed", "unknown"), None
    )
    entry = sweep.state.entry(key)
    assert entry["status"] == "deferred"
    assert entry["release"] == "1" * 40
    sweep.requeue_for_changed_owner()
    assert entry["status"] == "pending"
    assert entry["recovery_history"][-1]["basis"] == {"controller_release": "2" * 40}


def test_a_download_request_records_the_release_it_started_on(tmp_path):
    sweep, fleet, _ = make_sweep(
        tmp_path,
        [FakeRecipe("a", ("1" * 64,), content="a" * 64)],
        [FakeModel("1" * 64)],
    )
    fleet.api_source_sha = "1" * 40
    sweep.preflight()
    sweep.refresh_catalog()
    sweep.observe_platform()
    sweep.prefetcher.release = lambda: sweep.release_sha
    key = next(iter(sweep.recipes))
    sweep.prefetcher._request(sweep.recipes[key], "model")
    assert sweep.state.downloads[key]["release"] == "1" * 40
    # A request the Controller finally refuses replaces the record: the release it
    # started on is carried, not the one deployed by the time the refusal is read.
    sweep.state.downloads.pop(key)
    sweep.prefetcher._request(sweep.recipes[key], "model")
    assert sweep.state.downloads[key]["release"] == "1" * 40

    def refuse_after_a_flip(a):
        fleet.api_source_sha = (
            "2" * 40
        )  # the release flips while the request is in flight
        sweep.observe_platform()
        return fleet._error(next(iter(policy.RECIPE_FAILURE_CODES)), "refused")

    fleet._download = refuse_after_a_flip
    sweep.state.downloads.pop(key)
    sweep.prefetcher._request(sweep.recipes[key], "model")
    assert sweep.state.downloads[key]["state"] == "failed"
    assert sweep.state.downloads[key]["release"] == "1" * 40
    assert sweep.state.entry(key)["release"] == "1" * 40

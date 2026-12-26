"""Ownership: the sweep's own loads and names, profile aliases, owner pauses."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
from pydantic import TypeAdapter
from sweep_fakes import FakeFleet, FakeModel, FakeRecipe, Gateway, make_sweep

from spark_sweep.catalog import Fleet, Presence, serving_run
from spark_sweep.lifecycle import LifecycleState
from spark_sweep.owner import OwnerGuard
from spark_sweep.profile_alias import profile_alias, unique_profile_alias
from spark_sweep.state import State
from spark_sweep.sweep_contract import (
    InfrastructureIncident,
    SweepWaitCode,
    SweepWaitExpiry,
    SweepWaitReason,
)
from spark_sweep.sweep_support import alias_for
from spark_sweep.verdict import refused_field
from spark_sweep.vonkctl import Vonkctl, VonkctlTimeout
from vonk_forge_contracts import ENDPOINT_ALIAS_PATTERN, EndpointAlias

# ----------------------------------------------------------------------------
# The sweep's own loads (restore, clearing, stop) are never mistaken for an owner's load.


@pytest.fixture
def gateway():
    gateway = Gateway()
    yield gateway
    gateway.stop()


def _interrupt_at(clock, seconds: float) -> None:
    start, fired = clock.now(), []

    def hook(now: float) -> None:
        if now - start >= seconds and not fired:
            fired.append(True)
            raise KeyboardInterrupt

    clock.hooks.append(hook)


def test_a_restart_after_an_interrupted_restore_does_not_hold_for_the_owner(
    tmp_path: Path, gateway: Gateway
) -> None:
    recipes = [FakeRecipe("a", load_seconds=900)]
    first, fleet, clock = make_sweep(
        tmp_path,
        recipes,
        [FakeModel("m1")],
        gateway=gateway,
        restore_owner=2,
        owner_hold_seconds=1800,
    )
    _interrupt_at(clock, 200)
    assert first.run() == 130  # the interrupt restored the owner's profile 2
    saved = json.loads((tmp_path / "state.json").read_text())
    restores = [x for x in saved["own_loads"] if x["kind"] == "restore-owner"]
    assert len(restores) == 1
    assert restores[0]["profile"] == 2
    assert restores[0]["application_id"]

    clock.hooks.clear()
    fleet.recipes["vonk-forge/a"].load_seconds = 120
    second, _, _ = make_sweep(
        tmp_path, recipes, [FakeModel("m1")], fleet=fleet, owner_hold_seconds=1800
    )
    start = clock.now()
    reasons: list[str] = []
    clock.hooks.append(lambda _t: reasons.append(second.owner_status.reason))
    assert second.run() == 0
    assert second.state.recipes["vonk-forge/a"]["status"] == "passed"
    assert not any(reasons), "the sweep never paused for its own restore"
    assert second.state.data["owner"]["hold_until"] == 0
    assert clock.now() - start < 1800  # no 30 minute hold
    assert not any(
        "owner" in e["message"]
        for e in second.state.data["events"]
        if "preempt" in e["message"] or "requeued" in e["message"]
    )


def test_it_waits_for_its_own_restore_to_settle_without_calling_it_an_owner_load(
    tmp_path: Path, gateway: Gateway
) -> None:
    owner = FakeRecipe("owner-glm", ("mo",), load_seconds=300)
    recipes = [FakeRecipe("a", load_seconds=120), owner]
    models = [FakeModel("m1"), FakeModel("mo", local="cached")]
    owner.local = "cached"
    first, fleet, clock = make_sweep(
        tmp_path,
        recipes,
        models,
        gateway=gateway,
        restore_owner=2,
        owner_hold_seconds=1800,
    )
    fleet.profiles[2] = {
        "revision": 1,
        "assignments": [
            {
                "recipe_selector": owner.key,
                "spark_ids": ["spark-a", "spark-b"],
                "assignment_name": "owner-glm",
                "desired_state": "running",
            }
        ],
        "latest": None,
    }
    _interrupt_at(clock, 200)
    assert first.run() == 130  # restoring profile 2 takes 300 s to come up

    clock.hooks.clear()
    second, _, _ = make_sweep(
        tmp_path, recipes, models, fleet=fleet, owner_hold_seconds=1800
    )
    start = clock.now()
    reasons: list[str] = []
    clock.hooks.append(lambda _t: reasons.append(second.owner_status.reason))
    assert second.run() == 0
    waited = [r for r in reasons if r]
    # The original finalization owner now follows the restore to its receipt
    # before returning, so restart has no unfinished restore to wait on.
    assert all("our own load" in r for r in waited)
    assert not first.state.data["dirty"]
    assert not any("holding after an owner load" in r for r in reasons)
    assert second.state.data["owner"]["hold_until"] == 0
    assert clock.now() - start < 1800


def test_a_load_the_sweep_started_is_recognised_by_request_key_even_without_its_id(
    tmp_path: Path,
) -> None:
    state = State.load(tmp_path / "state.json")
    state.data["own_loads"].append(
        {"request_key": "our-key", "kind": "restore-owner", "profile": 2}
    )  # a crash before the reply
    state.data["owner"]["baseline"]["2"] = {"id": "old", "state": "succeeded"}
    answers = {"id": "new-app", "state": "succeeded", "request_key": "our-key"}

    def run(argv, timeout):
        number = argv[argv.index("--profile") + 1]
        return (
            (0, json.dumps(answers), "")
            if number == "2"
            else (
                2,
                json.dumps(
                    {
                        "error_type": "control_api",
                        "code": "controller.not_found",
                        "detail": "no application",
                    }
                ),
                "",
            )
        )

    guard = OwnerGuard(
        Vonkctl("vonkctl", runner=run), state, hold_seconds=1800, profiles=[1, 2, 3]
    )
    status = guard.check(100.0)
    assert not status.paused
    assert not status.new_activity
    assert state.data["owner"]["hold_until"] == 0
    # The same shape of application with someone else's key is an owner load.
    answers["id"], answers["request_key"] = "other-app", "someone-elses"
    status = guard.check(200.0)
    assert status.new_activity
    assert state.data["owner"]["hold_until"] == 200.0 + 1800


def test_every_load_the_sweep_submits_is_remembered(
    tmp_path: Path, gateway: Gateway
) -> None:
    sweep, fleet, _ = make_sweep(
        tmp_path, [FakeRecipe("a")], [FakeModel("m1")], gateway=gateway
    )
    fleet.runs.append(
        {
            "alias": "owner-glm",
            "recipe": "x",
            "run_id": "r",
            "node_ids": ["spk_a", "spk_b"],
            "ready": True,
        }
    )
    sweep.run()
    kinds = [x["kind"] for x in sweep.state.data["own_loads"]]
    assert kinds == ["takeover", "placement", "stop"]
    keys = [
        c[c.index("--request-key") + 1]
        for _, c in fleet.calls
        if c[:3] == ("profile", "load", "--yes")
    ]
    assert keys == [x["request_key"] for x in sweep.state.data["own_loads"]]
    assert all(x.get("application_id") for x in sweep.state.data["own_loads"])


@pytest.mark.parametrize(
    ("document", "exit_code", "paused"),
    [
        ({"error_type": "control_api", "code": "controller.not_found"}, 2, False),
        ({"code": "controller.not_found"}, 2, True),
        ({"error_type": "arguments", "code": "controller.not_found"}, 2, True),
        ({"error_type": "control_api", "code": "controller.forbidden"}, 2, True),
        ({"error_type": "control_api", "code": "controller.unauthorized"}, 2, True),
        ({"error_type": "control_api", "code": "controller.not_found"}, 0, True),
        ({"error_type": "control_api", "code": "not_found"}, 2, True),
        (None, 2, True),
    ],
)
def test_owner_absence_requires_native_declared_rejection(
    tmp_path: Path, document: object, exit_code: int, paused: bool
) -> None:
    state = State.load(tmp_path / "state.json")

    def run(argv: Sequence[str], timeout: float) -> tuple[int, str, str]:
        return exit_code, json.dumps(document), ""

    guard = OwnerGuard(
        Vonkctl("vonkctl", runner=run), state, hold_seconds=1800, profiles=[1]
    )
    status = guard.check(100.0)
    assert status.paused is paused
    assert not status.new_activity
    assert not state.data["own_loads"]
    assert state.data["owner"]["hold_until"] == 0
    if paused:
        assert state.data["owner"]["baseline"] == {}
        assert "ownership is unreadable" in status.reason
    else:
        assert state.data["owner"]["baseline"]["1"] == {"id": "", "state": ""}


def _lineage_guard(
    state: State, latest: dict[str, Any], ancestors: dict[str, Any]
) -> OwnerGuard:
    """Profile 2 answers ``latest``; ``--load X`` answers ``ancestors[X]``."""

    def run(argv: Sequence[str], timeout: float) -> tuple[int, str, str]:
        if "--load" in argv:
            found = ancestors.get(argv[argv.index("--load") + 1])
            if found is not None:
                return 0, json.dumps(found), ""
            return (
                2,
                json.dumps(
                    {"error_type": "control_api", "code": "controller.not_found"}
                ),
                "",
            )
        if argv[argv.index("--profile") + 1] == "2":
            return 0, json.dumps(latest), ""
        return (
            2,
            json.dumps({"error_type": "control_api", "code": "controller.not_found"}),
            "",
        )

    return OwnerGuard(
        Vonkctl("vonkctl", runner=run), state, hold_seconds=1800, profiles=[2]
    )


def test_a_controller_continuation_of_an_own_restore_is_our_own_load(
    tmp_path: Path,
) -> None:
    state = State.load(tmp_path / "state.json")
    state.data["own_loads"].append(
        {
            "request_key": "our-key",
            "application_id": "restore",
            "kind": "restore-owner",
            "profile": 2,
        }
    )
    state.data["owner"]["baseline"]["2"] = {"id": "restore", "state": "failed"}
    # Two continuations deep: retry-2 continues retry-1, which continues our restore.
    ancestors = {
        "retry-1": {
            "id": "retry-1",
            "state": "failed",
            "request_key": "ctl-1",
            "retry_of_application_id": "restore",
        }
    }
    latest = {
        "id": "retry-2",
        "state": "running",
        "request_key": "ctl-2",
        "retry_of_application_id": "retry-1",
    }
    status = _lineage_guard(state, latest, ancestors).check(100.0)
    assert status.paused
    assert "our own load" in status.reason
    assert not status.new_activity
    latest["state"] = "succeeded"
    state.save()
    # A fresh guard (the next process) knows the continuation without walking the lineage.
    fresh = State.load(tmp_path / "state.json")
    status = _lineage_guard(fresh, latest, {}).check(200.0)
    assert not status.paused
    assert not status.new_activity
    assert fresh.data["owner"]["hold_until"] == 0
    recorded = [x for x in fresh.data["own_loads"] if x.get("continuation_of")]
    assert recorded == [
        {
            "request_key": "ctl-2",
            "application_id": "retry-2",
            "kind": "restore-owner",
            "profile": 2,
            "at": 100.0,
            "continuation_of": "restore",
        }
    ]


def test_an_application_continuing_someone_elses_load_still_holds(
    tmp_path: Path,
) -> None:
    state = State.load(tmp_path / "state.json")
    state.data["own_loads"].append(
        {
            "request_key": "our-key",
            "application_id": "restore",
            "kind": "restore-owner",
            "profile": 2,
        }
    )
    state.data["owner"]["baseline"]["2"] = {"id": "theirs", "state": "failed"}
    ancestors = {
        "theirs": {"id": "theirs", "state": "failed", "request_key": "owner-key"}
    }
    latest = {
        "id": "retry",
        "state": "succeeded",
        "request_key": "ctl",
        "retry_of_application_id": "theirs",
    }
    status = _lineage_guard(state, latest, ancestors).check(100.0)
    assert status.new_activity
    assert state.data["owner"]["hold_until"] == 100.0 + 1800
    assert not any(x.get("continuation_of") for x in state.data["own_loads"])


# ----------------------------------------------------------------------------
# A workload under a name the sweep derives is the sweep's, whatever its ledger kept.
#
# On hardware a FLUX lane ran under the recipe-keyed name
# ``flux-2-klein-4b-nvfp4-comfyui-single-9c28c`` that the sweep gives a second
# recipe sharing one served alias. The ledger of remembered names lacked it, so
# the sweep read its own leftover workload as someone else's: the Spark stayed
# occupied behind an old cleanup record and idled for hours with ready work.


def test_a_leftover_under_the_sweeps_suffixed_name_is_its_own(tmp_path: Path) -> None:
    recipe = FakeRecipe("flux", local="cached")
    sweep, fleet, _clock = make_sweep(
        tmp_path, [recipe], [FakeModel("m1", local="cached")]
    )
    sweep.preflight()
    sweep.refresh_catalog()
    suffixed = unique_profile_alias(
        alias_for(sweep.recipes[recipe.key], sweep.defs), recipe.key
    )
    fleet.runs.extend(
        [
            {
                "alias": suffixed,
                "recipe": recipe.key,
                "run_id": "run-leftover",
                "node_ids": ["spk_b"],
                "ready": True,
            },
            {
                "alias": "owners-model",
                "recipe": "external",
                "run_id": "run-owner",
                "node_ids": ["spk_a"],
                "ready": True,
            },
        ]
    )
    assert suffixed not in sweep.state.data["own_aliases"]

    foreign, ours = sweep._fleet_runs()

    assert ours == [suffixed]
    assert foreign == ["owners-model"]


# ----------------------------------------------------------------------------
# The sweep names its assignments in the way the profile contract accepts.
#
# The reviewed service alias is the upstream's own spelling; the Controller takes
# a lowercase identifier, refuses a repeated running alias, and names the refused
# field. The fake Controller enforces the same rules.


_CONTRACT = TypeAdapter(EndpointAlias)


_CONTRACT_PATTERN = re.compile(ENDPOINT_ALIAS_PATTERN)


def _entry(sweep, slug: str) -> dict[str, Any]:
    return sweep.state.recipes[f"vonk-forge/{slug}"]


def _added_aliases(fleet: FakeFleet) -> list[str]:
    return [
        call[call.index("--as") + 1]
        for number, call in fleet.calls
        if number == 90 and call[:2] == ("profile", "add")
    ]


@pytest.mark.parametrize(
    "name",
    [
        "Qwen3-Coder-Next-FP8",
        "GLM-5.3-Flash-EXL3",
        "nvidia/Qwen3.6-27B-NVFP4",
        "/models/Step-3.7-Flash-NVFP4",
        "UI_Mate",
        "with space and !punctuation?",
        "-._leading-and-trailing-._",
        "x" * 300,
        "ünïcode-Modèle",
        "///",
        "",
    ],
)
def test_every_derived_alias_is_valid_for_the_contract(name: str) -> None:
    alias = profile_alias(name)
    assert _CONTRACT.validate_python(alias) == alias
    assert _CONTRACT.validate_python(unique_profile_alias(alias, "vonk-forge/x"))


def test_an_already_valid_alias_is_unchanged() -> None:
    assert profile_alias("inkling-small") == "inkling-small"
    assert profile_alias("qwen3.8-27b_v2") == "qwen3.8-27b_v2"


def test_a_suffix_keeps_two_recipes_apart_and_is_stable() -> None:
    one = unique_profile_alias("inkling-small", "vonk-forge/inkling-a")
    two = unique_profile_alias("inkling-small", "vonk-forge/inkling-b")
    assert one != two
    assert one == unique_profile_alias("inkling-small", "vonk-forge/inkling-a")


def test_a_reviewed_alias_with_capitals_does_not_fail_the_recipe(
    tmp_path: Path, gateway: Gateway
) -> None:
    recipe = FakeRecipe("coder", alias="Qwen3-Coder-Next-FP8")
    sweep, fleet, _ = make_sweep(tmp_path, [recipe], [FakeModel("m1")], gateway=gateway)
    sweep.run()
    assert _entry(sweep, "coder")["status"] == "passed"
    assert _added_aliases(fleet)
    assert all(_CONTRACT_PATTERN.fullmatch(a) for a in _added_aliases(fleet))


def test_variants_that_share_an_alias_are_named_apart_in_one_profile(
    tmp_path: Path, gateway: Gateway
) -> None:
    recipes = [
        FakeRecipe("inkling-a", alias="inkling-small"),
        FakeRecipe("inkling-b", alias="inkling-small"),
    ]
    sweep, fleet, _ = make_sweep(tmp_path, recipes, [FakeModel("m1")], gateway=gateway)
    sweep.run()
    assert _entry(sweep, "inkling-a")["status"] == "passed"
    assert _entry(sweep, "inkling-b")["status"] == "passed"
    assert len(set(_added_aliases(fleet))) == 2


def test_a_refusal_of_the_sweeps_own_field_fails_no_recipe(
    tmp_path: Path, gateway: Gateway
) -> None:
    sweep, fleet, _ = make_sweep(
        tmp_path, [FakeRecipe("a")], [FakeModel("m1")], gateway=gateway
    )
    fleet.faults = [
        (
            ("profile", "add"),
            "control.api_error",
            (
                "document does not match the canonical FleetProfileInput contract: "
                "$.assignments[0].assignment_name: violates pattern '^[a-z0-9]'"
            ),
        )
    ]
    seen: list[str] = []
    sweep.clock.hooks.append(lambda _t: seen.extend(sweep.state.data["infra"]))
    assert sweep.run() == 0
    assert _entry(sweep, "a")["status"] == "passed"
    assert _entry(sweep, "a")["attempts"] == 1
    assert "profile-edit" in seen, "named by its real step, not as a review"


def test_a_refusal_of_recipe_data_fails_the_recipe_at_the_profile_edit(
    tmp_path: Path, gateway: Gateway
) -> None:
    sweep, fleet, _ = make_sweep(
        tmp_path, [FakeRecipe("a")], [FakeModel("m1")], gateway=gateway
    )
    fleet.faults = [
        (
            ("profile", "add"),
            "recipe.invalid_option",
            (
                "request is invalid: body.assignments.0.option_choices: Input "
                "should be a valid dictionary"
            ),
        )
    ]
    sweep.run()
    entry = _entry(sweep, "a")
    assert (entry["status"], entry["phase"], entry["failure_class"]) == (
        "failed",
        "profile-edit",
        "recipe-data",
    )


@pytest.mark.parametrize(
    ("text", "field"),
    [
        ("$.assignments[0].assignment_name: violates pattern 'x'", "assignment_name"),
        ("request is invalid: body.assignments.3.spark_ids: too short", "spark_ids"),
        ("$.assignments[1].option_choices.drafter: violates pattern", "option_choices"),
        ("$.name: violates maxLength 120", "name"),
        ("request is invalid", None),
        ("document does not match the canonical FleetProfileInput contract", None),
    ],
)
def test_the_refused_field_is_read_from_the_error(text: str, field: str | None) -> None:
    assert refused_field(text) == field


def _up(alias: str, run_id: str) -> Presence:
    return Presence("spk_a", alias, run_id, True, "published", "running")


def test_an_alias_still_up_from_a_finished_sibling_is_not_reused(
    tmp_path: Path, gateway: Gateway
) -> None:
    sweep, _, _ = make_sweep(
        tmp_path,
        [FakeRecipe("a", alias="llama"), FakeRecipe("b", alias="llama")],
        [FakeModel("m1")],
        gateway=gateway,
    )
    sweep.run()
    sweep.state.slots.clear()
    sweep._assigned.clear()
    recipe = sweep.recipes["vonk-forge/b"]
    sweep.fleet = Fleet(sweep.fleet.sparks, ())
    assert sweep._alias(recipe) == "llama"
    sweep._assigned.clear()
    sweep.fleet = Fleet(sweep.fleet.sparks, (_up("llama", "run-old"),))
    assert sweep._alias(recipe) != "llama"


def test_a_run_that_existed_at_submit_is_not_the_loads_serving_run() -> None:
    old = _up("llama", "run-old")
    fleet = Fleet((), (old,))
    assert serving_run(fleet, "llama", ["spk_a"], 1) == "run-old"
    assert serving_run(fleet, "llama", ["spk_a"], 1, ["run-old"]) is None
    fleet = Fleet((), (old, _up("llama", "run-new")))
    assert serving_run(fleet, "llama", ["spk_a"], 1, ["run-old"]) == "run-new"


# ----------------------------------------------------------------------------
# Owner observation outages expire locally; pauses never retain finished lanes.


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


FINISHED = {"id": "old", "state": LifecycleState.SUCCEEDED, "request_key": "k"}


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

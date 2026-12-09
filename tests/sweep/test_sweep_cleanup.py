"""Cleanup: effect receipts, gone and terminal cleanup, clearings that heal."""

from __future__ import annotations

import ast
import copy
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from repo_root import FIXTURES, ROOT
from sweep_fakes import GB, FakeModel, FakeRecipe, Gateway, make_sweep
from sweep_sources import run_source

from spark_sweep import cleanup, policy
from spark_sweep.catalog import fetch_fleet
from spark_sweep.lifecycle import LifecycleState
from spark_sweep.report import build_status
from spark_sweep.sweep_contract import CleanupEnd, CleanupEndReason, ReviewedCleanupStop

# ----------------------------------------------------------------------------
# Exact child receipts free disjoint lanes; root timers never replace intent.


def run(alias: str, nodes: list[str]) -> dict[str, Any]:
    return {
        "alias": alias,
        "recipe": "external",
        "run_id": f"run-{alias}",
        "node_ids": nodes,
        "ready": True,
    }


def scenario(tmp_path: Path, *, dual: bool = False):
    recipe = FakeRecipe("ready", local="cached", load_seconds=10)
    sweep, fleet, clock = make_sweep(
        tmp_path, [recipe], [FakeModel("m1", local="cached")]
    )
    if dual:
        fleet.runs.append(run("gang", ["spk_a", "spk_b"]))
        fleet.cleanup_stop_seconds["gang"] = 3600
    else:
        fleet.runs.extend([run("healthy", ["spk_a"]), run("offline", ["spk_b"])])
        # Recover an older whole-fleet clearing accepted while both nodes were online.
        fleet.cleanup_stop_seconds["offline"] = 3600
    sweep.preflight()
    sweep.refresh_catalog()
    assert sweep._take_over(clock.now())
    key, original = next(iter(sweep.state.data["cleanup_loads"].items()))
    app = fleet.apps[original["app_id"]]
    if not dual:
        fleet.offline_nodes.add("spk_b")
        sweep._take_over(clock.now())
    return sweep, fleet, clock, recipe, key, original, app


def mutations(fleet) -> list[tuple[Any, ...]]:
    return [
        command
        for profile, command in fleet.calls
        if profile == 90
        and command[:2] == ("profile", "load")
        and "--review" not in command
    ]


def apply_healthy(sweep, clock, recipe) -> None:
    sweep._apply([policy.Placement(sweep.recipes[recipe.key], ("spk_a",))], clock.now())


def test_healthy_lane_does_not_require_offline_cleanup_adoption(
    tmp_path: Path,
) -> None:
    sweep, fleet, clock, recipe, _key, original, app = scenario(tmp_path)
    assert sweep._cleanup_nodes() == set()
    stopped, pending = original["effects"]
    assert cleanup.stopped(stopped)
    assert pending["state"] == "pending"
    assert pending["target_id"] == "run-offline"
    apply_healthy(sweep, clock, recipe)
    slot = sweep.state.slots[recipe.key]
    current = sweep.state.data["loads"][slot["request_key"]]
    assert current["adopted_cleanup_requests"] == []
    links = fleet.reviewed_cleanup_effects[-1]
    assert any(cleanup.adopted({"effects": {"adopted": links}}, pending) for _ in [0])
    assert app["state"] == "running"
    assert fleet.apps[current["app_id"]]["state"] == "running"
    assert any(
        row["application_id"] == app["id"]
        and row["operation_id"] == pending["operation_id"]
        for row in fleet.apps[current["app_id"]]["effects"]
    )
    assert any(
        command[:2] == ("profile", "load") and "--review" in command
        for _, command in fleet.calls
    )


def test_missing_offline_cleanup_adoption_admits_fresh_load_without_blaming_recipe(
    tmp_path: Path,
) -> None:
    sweep, fleet, clock, recipe, _key, _original, _app = scenario(tmp_path)
    before = len(mutations(fleet))
    fleet.cleanup_adoption = False
    apply_healthy(sweep, clock, recipe)
    assert len(mutations(fleet)) == before + 1
    assert recipe.key in sweep.state.slots
    assert sweep.state.status(recipe.key) != "failed"
    assert sweep._cleanup_nodes() == set()


def test_fresh_capacity_review_can_refuse_a_locally_cached_free_lane(
    tmp_path: Path,
) -> None:
    sweep, fleet, clock, recipe, _key, original, _app = scenario(tmp_path)
    before = len(mutations(fleet))
    # Cached local placement facts are stale; the actual new Controller review owns admission.
    fleet.recipes[recipe.key].memory = 200 * 2**30
    fleet.runs.append(run("unseen", ["spk_a"]))  # a holder the cached view lacks
    apply_healthy(sweep, clock, recipe)
    assert len(mutations(fleet)) == before
    assert recipe.key not in sweep.state.slots
    assert original["effects"][1]["state"] == "pending"
    assert fleet.reviewed_cleanup_effects[-1]


def test_offline_cleanup_does_not_hold_finished_lane_observer(
    tmp_path: Path,
) -> None:
    sweep, _fleet, clock, recipe, _key, _original, app = scenario(tmp_path)
    apply_healthy(sweep, clock, recipe)
    slot = sweep.state.slots[recipe.key]
    request = slot["request_key"]
    current = sweep.state.data["loads"][request]
    slot["phase"] = "finished"
    sweep._release_orphan_load(current)
    assert request not in sweep.state.data["loads"]
    assert current["adopted_cleanup_requests"] == []
    assert app["state"] == "running"
    apply_healthy(sweep, clock, recipe)
    assert recipe.key in sweep.state.slots


def test_pending_root_keeps_exact_child_identity_beyond_old_wait_budget_and_restart(
    tmp_path: Path,
) -> None:
    sweep, fleet, clock, recipe, key, original, app = scenario(tmp_path)
    previous = copy.deepcopy(original["effects"])
    before = len(mutations(fleet))
    for _ in range(4):
        clock.sleep(300)
        sweep.observe_cleanup()
        assert sweep._take_over(clock.now())
    assert len(mutations(fleet)) == before
    assert original["effects"] == previous
    assert original["request_key"] == key
    assert original["app_id"] == app["id"]
    assert not any(command[:2] == ("profile", "cancel") for _, command in fleet.calls)
    sweep.state.save()
    restarted, _, _ = make_sweep(
        tmp_path, [recipe], [FakeModel("m1", local="cached")], fleet=fleet
    )
    restarted.preflight()
    restarted.observe_cleanup()
    assert restarted._take_over(clock.now())
    assert restarted.state.data["cleanup_loads"][key]["effects"] == previous
    assert len(mutations(fleet)) == before


@pytest.mark.parametrize(
    "corruption",
    ["missing-projection", "run-mismatch", "scope-mismatch", "receipt-mismatch"],
)
def test_unknown_or_mismatched_full_gang_stop_never_frees_one_member(
    tmp_path: Path, corruption: str
) -> None:
    sweep, fleet, _clock, _recipe, _key, original, app = scenario(tmp_path, dual=True)
    row = app["effects"][0]
    if corruption == "missing-projection":
        fleet.cleanup_projection = False
    elif corruption == "run-mismatch":
        row["target_id"] = "different-run"
    elif corruption == "scope-mismatch":
        row["stop_effect"]["node_ids"] = ["spk_a"]
    else:
        row["state"] = "succeeded"
        row["result"] = {
            "run_switch_operation_id": row["operation_id"],
            "run_switch": {
                "phase_results": [{"phase": "stop", "run_id": "different-run"}]
            },
        }
    sweep.observe_cleanup()
    assert sweep._cleanup_nodes() == {"spk_a", "spk_b"}
    assert not cleanup.stopped(original["effects"][0])


def test_gang_claim_occupies_full_topology_until_same_exact_stop_receipt(
    tmp_path: Path,
) -> None:
    sweep, _fleet, clock, _recipe, _key, original, _app = scenario(tmp_path, dual=True)
    assert sweep._cleanup_nodes() == {"spk_a", "spk_b"}
    clock.sleep(1800)
    sweep.observe_cleanup()
    assert sweep._cleanup_nodes() == {"spk_a", "spk_b"}
    clock.sleep(1800)
    sweep.observe_cleanup()
    assert cleanup.stopped(original["effects"][0])
    assert sweep._cleanup_nodes() == set()


def test_terminal_cleanup_reenters_fresh_admission_from_current_topology(
    tmp_path: Path,
) -> None:
    sweep, fleet, clock, _recipe, _key, original, app = scenario(tmp_path, dual=True)
    app["state"] = "cancelled"
    app["effects"][0]["state"] = "cancelled"
    sweep.observe_cleanup()
    fleet.runs[0]["node_ids"] = ["spk_a"]
    fleet.cleanup_stop_seconds["gang"] = 0
    before = len(mutations(fleet))
    assert sweep._take_over(clock.now())
    assert len(mutations(fleet)) == before + 1
    assert mutations(fleet)[-1][-1] != mutations(fleet)[0][-1]
    assert original["effects"][0]["state"] == "cancelled"
    latest = next(reversed(sweep.state.data["cleanup_loads"].values()))
    assert latest["effects"][0]["node_ids"] == ["spk_a"]
    assert cleanup.stopped(latest["effects"][0])
    assert sweep._cleanup_nodes() == set()


def test_older_successful_stop_receipt_cannot_release_newer_stop_intent(
    tmp_path: Path,
) -> None:
    sweep, _fleet, _clock, _recipe, _key, original, _app = scenario(tmp_path)
    older = original["effects"][0]
    assert cleanup.stopped(older)
    newer = copy.deepcopy(older)
    newer.update(
        effect_id="new-owner:queue:0:stop:run-healthy",
        application_id="new-owner",
        workload_intent_ordinal=older["workload_intent_ordinal"] + 1,
        request_key="new-request",
        operation_id="new-operation",
        state="pending",
        result=None,
    )
    sweep.state.data["cleanup_loads"]["new-request"] = {
        "request_key": "new-request",
        "app_id": "new-owner",
        "projection_known": True,
        "state": "running",
        "effects": [newer],
    }
    assert sweep._cleanup_nodes() == {"spk_a"}


def test_missing_cleanup_binding_keeps_one_incident_across_restart(
    tmp_path: Path,
) -> None:

    sweep, fleet, clock, recipe, _key, _original, app = scenario(tmp_path, dual=True)
    fleet.cleanup_adoption = False
    before = len(mutations(fleet))
    first_seen = clock.now()
    counts = []
    delays = []
    for cycle in range(3):
        apply_healthy(sweep, clock, recipe)
        incident = sweep.state.data["infra"]["review"]
        counts.append(incident["count"])
        delays.append(incident["until"] - clock.now())
        assert incident["since"] == first_seen
        assert len(mutations(fleet)) == before
        assert recipe.key not in sweep.state.slots
        assert not any(
            "problem cleared (review)" in event["message"]
            for event in sweep.state.data["events"]
        )
        if cycle == 1:
            sweep.state.save()
            sweep, _, _ = make_sweep(
                tmp_path, [recipe], [FakeModel("m1", local="cached")], fleet=fleet
            )

            class RestartObserved(BaseException):
                pass

            def stop_after_restart(restarted=sweep, saved=incident) -> None:
                assert restarted.state.data["infra"]["review"] == saved
                raise RestartObserved

            sweep.check_client = stop_after_restart
            with pytest.raises(RestartObserved):
                sweep.run()
            sweep.preflight()
            sweep.refresh_catalog()
        clock.sleep(delays[-1])
    assert counts == [1, 2, 3]
    assert delays == [30, 60, 120]
    incident = sweep.state.data["infra"]["review"]
    assert incident["escalate_at"] == first_seen + sweep.cfg.idle_alert_seconds
    clock.sleep(incident["escalate_at"] - clock.now())
    status = build_status(sweep)
    assert any(
        "ESCALATION" in alert and app["id"] in alert for alert in status["alerts"]
    )
    fleet.cleanup_adoption = True
    apply_healthy(sweep, clock, recipe)
    assert recipe.key in sweep.state.slots
    assert len(mutations(fleet)) == before + 1
    assert "review" not in sweep.state.data["infra"]
    assert (
        sum(
            "problem cleared (review)" in event["message"]
            for event in sweep.state.data["events"]
        )
        == 1
    )
    assert not build_status(sweep)["alerts"]


@pytest.mark.parametrize("with_dependency", [False, True])
def test_polling_another_load_does_not_clear_review_wait(
    tmp_path: Path, with_dependency: bool
) -> None:
    sweep, _fleet, clock, recipe, key, original, _app = scenario(tmp_path)
    apply_healthy(sweep, clock, recipe)
    dependency = (
        f"cleanup request={key}, operation={original['effects'][1]['operation_id']}"
        if with_dependency
        else None
    )
    sweep.note_infra("review", "waiting for cleanup binding", dependency=dependency)
    incident = copy.deepcopy(sweep.state.data["infra"]["review"])
    sweep.poll_application()
    assert sweep.state.data["infra"]["review"] == incident
    assert not any(
        "problem cleared (review)" in event["message"]
        for event in sweep.state.data["events"]
    )


@pytest.mark.parametrize(
    "owner_state", [LifecycleState.FAILED, LifecycleState.SUPERSEDED]
)
@pytest.mark.parametrize("run_present", [False, True])
@pytest.mark.parametrize("terminal_receipt", [False, True])
def test_ended_cleanup_owner_releases_review_or_gets_a_new_exact_stop(
    tmp_path: Path,
    owner_state: LifecycleState,
    run_present: bool,
    terminal_receipt: bool,
) -> None:
    sweep, fleet, clock, recipe, key, original, app = scenario(tmp_path, dual=True)
    original["effects"][0]["operation_id"] = app["effects"][0]["operation_id"] = None
    fleet.cleanup_adoption = False
    apply_healthy(sweep, clock, recipe)
    assert "review" in sweep.state.data["infra"]
    app["state"] = owner_state
    app["effects"][0].update(state=LifecycleState.CANCELLED, operation_id=None)
    sweep.observe_cleanup()  # the parent ended without stopping its exact run
    assert original["terminal_receipt"]["state"] == owner_state
    if not terminal_receipt:
        # Persisted state can predate receipt retention.
        original.pop("terminal_receipt")
    before = len(mutations(fleet))
    if not run_present:
        fleet.runs.clear()  # another Controller decision already achieved the stop
    sweep.state.save()
    restarted, _, _ = make_sweep(
        tmp_path, [recipe], [FakeModel("m1", local="cached")], fleet=fleet
    )
    restarted.preflight()
    restarted.refresh_catalog()
    # Exercise the review that was blocked before restart, without waiting for
    # another cleanup observation to retire its owner first.
    apply_healthy(restarted, clock, recipe)
    assert recipe.key in restarted.state.slots
    assert len(mutations(fleet)) == before + 1
    assert "review" not in restarted.state.data["infra"]
    assert (
        sum(
            "problem cleared (review)" in event["message"]
            for event in restarted.state.data["events"]
        )
        == 1
    )
    record = restarted.state.data["cleanup_loads"][key]
    assert record["effects"][0]["state"] == LifecycleState.CANCELLED
    current = restarted.state.data["loads"][
        restarted.state.slots[recipe.key]["request_key"]
    ]
    assert current["adopted_cleanup_requests"] == []
    if run_present:
        assert "end" not in record
        own_stop = fleet.apps[current["app_id"]]["effects"][0]
        assert own_stop["application_id"] == current["app_id"] != app["id"]
        assert own_stop["operation_id"]
        assert cleanup.stop_signature(
            own_stop["stop_effect"]
        ) == cleanup.stop_signature(original["effects"][0]["stop_effect"])
    else:
        assert (
            CleanupEnd.model_validate(record["end"]).reason
            is CleanupEndReason.TARGET_ABSENT
        )
        retired = [
            e for e in restarted.state.data["events"] if "retired:" in e["message"]
        ]
        assert len(retired) == 1
        restarted.observe_cleanup()
        assert [
            e for e in restarted.state.data["events"] if "retired:" in e["message"]
        ] == retired


@pytest.mark.parametrize(
    "observation", ["fresh", "different-run", "offline", "incomplete", "unavailable"]
)
def test_cleanup_review_uses_fresh_exact_run_absence(
    tmp_path: Path, observation: str
) -> None:
    sweep, fleet, clock, recipe, _key, original, _app = scenario(tmp_path, dual=True)
    fleet.cleanup_adoption = False
    apply_healthy(sweep, clock, recipe)
    fleet.runs.clear()  # the cached sweep.fleet still shows the old run
    if observation == "different-run":
        replacement = run("gang", ["spk_a", "spk_b"])
        replacement["run_id"] = "replacement-run"
        fleet.runs.append(replacement)
    elif observation == "offline":
        fleet.offline_nodes.add("spk_b")
    elif observation == "incomplete":
        fleet.observations.append((("fleet",), 0, {"nodes": []}))
    elif observation == "unavailable":
        fleet.observations.append((("fleet",), 124, {}))
    before = len(mutations(fleet))
    apply_healthy(sweep, clock, recipe)
    recovered = observation in ("fresh", "different-run")
    assert (recipe.key in sweep.state.slots) is recovered
    assert ("end" in original) is recovered
    assert len(mutations(fleet)) == before + int(recovered)
    assert ("review" not in sweep.state.data["infra"]) is recovered
    assert not cleanup.stopped(original["effects"][0])


def saved_confirmed_cleanup(
    tmp_path: Path,
    saved_state: LifecycleState,
    owner_state: LifecycleState,
    empty: bool,
):
    sweep, fleet, clock, recipe, key, original, app = scenario(tmp_path, dual=True)
    clock.sleep(3600)
    reply = sweep.vk.run("profile", "progress", "--load", app["id"], profile=90)
    rows = cleanup.stop_effects(reply.document)
    assert rows
    assert all(cleanup.stopped(row) for row in rows)
    original["effects"] = rows
    if empty:
        original.update(effects=[], reviewed_stops=[])
        app["effects"] = []
    original.update(state=saved_state, projection_known=True)
    original.pop("terminal_receipt", None)
    app["state"] = owner_state
    # Hold the parent's projection active after all its children finished.
    app["blocked"] = owner_state in (LifecycleState.RUNNING, LifecycleState.QUEUED)
    sweep.state.save()
    restarted, _, _ = make_sweep(
        tmp_path, [recipe], [FakeModel("m1", local="cached")], fleet=fleet
    )
    restarted.preflight()
    restarted.refresh_catalog()
    fleet.calls.clear()
    return restarted, fleet, clock, recipe, key, app


@pytest.mark.parametrize("saved_state", [LifecycleState.RUNNING, LifecycleState.QUEUED])
@pytest.mark.parametrize(
    "owner_state",
    [
        LifecycleState.SUCCEEDED,
        LifecycleState.FAILED,
        LifecycleState.RUNNING,
        LifecycleState.QUEUED,
    ],
)
@pytest.mark.parametrize("empty", [False, True])
def test_saved_confirmed_cleanup_reobserves_owner_and_retires(
    tmp_path: Path,
    saved_state: LifecycleState,
    owner_state: LifecycleState,
    empty: bool,
) -> None:
    sweep, fleet, clock, recipe, key, app = saved_confirmed_cleanup(
        tmp_path, saved_state, owner_state, empty
    )
    sweep.note_infra("clearing", "stale cleanup owner")
    sweep.observe_cleanup()
    record = sweep.state.data["cleanup_loads"][key]
    assert record["state"] == owner_state
    assert (
        CleanupEnd.model_validate(record["end"]).reason
        is CleanupEndReason.TARGET_ABSENT
    )
    reads = [c for _, c in fleet.calls if c[:2] == ("profile", "progress")]
    assert len(reads) == 1
    assert app["id"] in reads[0]
    assert not mutations(fleet)
    assert not any(c[:2] == ("profile", "cancel") for _, c in fleet.calls)
    calls = len(fleet.calls)
    sweep.observe_cleanup()
    assert len(fleet.calls) == calls  # retired history does not generate I/O
    assert "clearing" not in sweep.state.data["infra"]
    assert sweep.backoff_until <= clock.now()
    assert sweep._take_over(clock.now())
    apply_healthy(sweep, clock, recipe)
    assert recipe.key in sweep.state.slots
    assert mutations(fleet)


@pytest.mark.parametrize("observation", ["present", "offline", "unavailable"])
def test_confirmed_cleanup_waits_for_fresh_absence_with_bounded_reads(
    tmp_path: Path, observation: str
) -> None:
    sweep, fleet, clock, _recipe, key, _app = saved_confirmed_cleanup(
        tmp_path, LifecycleState.RUNNING, LifecycleState.RUNNING, False
    )
    if observation == "present":
        fleet.runs.append(run("gang", ["spk_a", "spk_b"]))
    elif observation == "offline":
        fleet.offline_nodes.add("spk_a")
    else:
        fleet.observations.append((("fleet",), 0, {}))
    sweep.observe_cleanup()
    record = sweep.state.data["cleanup_loads"][key]
    assert "end" not in record
    budget = record["observation_budget"]
    assert 0 < budget["next_check"] - clock.now() <= 600
    calls = len(fleet.calls)
    sweep.observe_cleanup()
    assert len(fleet.calls) == calls
    fleet.runs.clear()
    fleet.offline_nodes.clear()
    clock.sleep(budget["next_check"] - clock.now())
    sweep.observe_cleanup()
    assert "end" in record


def test_empty_queued_cleanup_has_no_targets_beside_a_foreign_run(
    tmp_path: Path,
) -> None:
    sweep, fleet, _clock, _recipe, key, _app = saved_confirmed_cleanup(
        tmp_path, LifecycleState.QUEUED, LifecycleState.QUEUED, True
    )
    fleet.runs.append(run("foreign", ["spk_a"]))
    sweep.observe_cleanup()
    assert "end" in sweep.state.data["cleanup_loads"][key]
    assert any(row["alias"] == "foreign" for row in fleet.runs)
    assert not mutations(fleet)


def test_catalog_change_preserves_accepted_sibling_lane_and_load(
    tmp_path: Path,
) -> None:

    recipes = [
        FakeRecipe("changing", local="cached"),
        FakeRecipe("sibling", local="cached"),
    ]
    sweep, fleet, clock = make_sweep(
        tmp_path, recipes, [FakeModel("m1", local="cached")]
    )
    sweep.preflight()
    sweep.refresh_catalog()
    assert sweep._take_over(clock.now())
    sweep._apply(
        [
            policy.Placement(sweep.recipes[recipes[0].key], ("spk_a",)),
            policy.Placement(sweep.recipes[recipes[1].key], ("spk_b",)),
        ],
        clock.now(),
    )
    sibling = copy.deepcopy(sweep.state.slots[recipes[1].key])
    loads = copy.deepcopy(sweep.state.data["loads"])
    before = list(mutations(fleet))
    sweep.recipes[recipes[0].key] = replace(
        sweep.recipes[recipes[0].key], content_sha256="c2"
    )
    sweep._reconcile_all()
    assert sweep.state.slots[recipes[1].key] == sibling
    assert sweep.state.data["loads"] == loads
    assert mutations(fleet) == before


# ----------------------------------------------------------------------------
# Gone cleanup bookkeeping releases admission; unavailable reads never invent absence.


def gone_scenario(tmp_path: Path):
    recipe = FakeRecipe("ready", local="cached")
    sweep, fleet, clock = make_sweep(
        tmp_path, [recipe], [FakeModel("m1", local="cached")]
    )
    sweep.preflight()
    sweep.refresh_catalog()
    sweep.state.data["cleanup_loads"]["old-request"] = {
        "request_key": "old-request",
        "app_id": "gone-load",
    }
    record = sweep.state.data["cleanup_loads"]["old-request"]
    sweep.state.data["took_over"] = True
    sweep.note_infra("clearing", "old missing cleanup")
    return sweep, fleet, clock, recipe, record


def absent(fleet):
    fleet.observations.append(
        (
            ("profile", "progress"),
            2,
            {"error_type": "control_api", "code": "controller.not_found"},
        )
    )


def admit(sweep, clock, recipe):
    assert sweep._cleanup_nodes() == set()
    assert sweep._take_over(clock.now())
    sweep._apply([policy.Placement(sweep.recipes[recipe.key], ("spk_a",))], clock.now())
    assert recipe.key in sweep.state.slots


@pytest.mark.parametrize("app_id", [None, "gone-load"])
def test_gone_cleanup_ends_and_admits_after_restart(tmp_path: Path, app_id) -> None:
    sweep, fleet, clock, recipe, record = gone_scenario(tmp_path)
    record["app_id"] = app_id
    absent(fleet)
    sweep.observe_cleanup()
    assert (
        CleanupEnd.model_validate(record["end"]).reason
        == CleanupEndReason.TARGET_ABSENT
    )
    assert "clearing" not in sweep.state.data["infra"]
    assert "terminal_receipt" not in record  # no synthetic Controller success
    restarted, _, _ = make_sweep(
        tmp_path, [recipe], [FakeModel("m1", local="cached")], fleet=fleet
    )
    restarted.preflight()
    restarted.refresh_catalog()
    admit(restarted, clock, recipe)


def test_present_run_keeps_cleanup_until_observed_gone(tmp_path: Path) -> None:
    sweep, fleet, clock, recipe, record = gone_scenario(tmp_path)
    fleet.runs.append(
        {
            "alias": "old",
            "recipe": "external",
            "run_id": "old-run",
            "node_ids": ["spk_a"],
            "ready": True,
        }
    )
    absent(fleet)
    sweep.observe_cleanup()
    assert "end" not in record
    assert sweep._cleanup_nodes() == {"spk_a", "spk_b"}
    fleet.runs.clear()
    clock.sleep(30)
    absent(fleet)
    sweep.observe_cleanup()
    assert (
        CleanupEnd.model_validate(record["end"]).reason
        == CleanupEndReason.TARGET_ABSENT
    )
    admit(sweep, clock, recipe)


@pytest.mark.parametrize("observation", [None, {}, {"nodes": []}])
def test_unavailable_fleet_reobserves_with_capped_backoff(
    tmp_path: Path, observation
) -> None:
    sweep, fleet, clock, recipe, record = gone_scenario(tmp_path)
    for attempt in range(1, 9):
        absent(fleet)
        fleet.observations.append((("fleet",), 0, observation))
        sweep.observe_cleanup()
        assert "end" not in record
        budget = record["observation_budget"]
        assert budget["attempts"] == attempt
        delay = budget["next_check"] - clock.now()
        assert 0 < delay <= 600
        assert sweep.state.data["infra"]["clearing"]["until"] == budget["next_check"]
        assert sweep.state.data["infra"]["clearing"]["count"] == attempt + 1
        calls = len(fleet.calls)
        sweep.observe_cleanup()
        assert len(fleet.calls) == calls
        clock.sleep(delay)
    absent(fleet)
    sweep.observe_cleanup()
    assert "observation_budget" not in record
    admit(sweep, clock, recipe)


def test_transport_error_with_empty_fleet_is_not_absence(tmp_path: Path) -> None:
    sweep, fleet, clock, recipe, record = gone_scenario(tmp_path)
    fleet.observations.append((("profile", "progress"), 124, {}))
    sweep.observe_cleanup()
    assert "end" not in record
    clock.sleep(30)
    absent(fleet)
    sweep.observe_cleanup()
    admit(sweep, clock, recipe)


def test_absent_receipt_with_exact_present_run_keeps_original_clear(
    tmp_path: Path,
) -> None:

    sweep, fleet, clock, recipe, record = gone_scenario(tmp_path)
    record["reviewed_stops"] = [
        ReviewedCleanupStop(run_id="old-run", node_ids=["spk_a"]).model_dump_json()
    ]
    fleet.runs.append(
        {
            "alias": "old",
            "recipe": "external",
            "run_id": "old-run",
            "node_ids": ["spk_a"],
            "ready": True,
        }
    )
    absent(fleet)
    sweep.observe_cleanup()
    assert "end" not in record
    assert record["app_id"] == "gone-load"
    fleet.runs.clear()
    clock.sleep(30)
    absent(fleet)
    sweep.observe_cleanup()
    admit(sweep, clock, recipe)


def test_offline_fleet_keeps_observing_until_online(tmp_path: Path) -> None:
    sweep, fleet, clock, recipe, record = gone_scenario(tmp_path)
    fleet.offline_nodes.add("spk_a")
    absent(fleet)
    sweep.observe_cleanup()
    assert "end" not in record
    fleet.offline_nodes.clear()
    clock.sleep(30)
    absent(fleet)
    sweep.observe_cleanup()
    admit(sweep, clock, recipe)


def test_gone_clear_releases_existing_backoff_and_schedules_immediately(
    tmp_path: Path,
) -> None:
    sweep, fleet, clock, recipe, record = gone_scenario(tmp_path)
    assert sweep.state.data["infra"]["clearing"]["until"] > clock.now()
    absent(fleet)
    sweep.observe_cleanup()
    assert "end" in record
    assert "clearing" not in sweep.state.data["infra"]
    sweep.cached_models = {"m1"}
    sweep.queue = [recipe.key]
    sweep.schedule(clock.now())
    assert recipe.key in sweep.state.slots


def test_present_cleanup_still_observes_stop_receipt_and_admits_fresh_load(
    tmp_path: Path,
) -> None:

    sweep, _fleet, clock, recipe, _key, record, _app = scenario(tmp_path, dual=True)
    clock.sleep(3600)
    sweep.observe_cleanup()
    assert (
        CleanupEnd.model_validate(record["end"]).reason
        is CleanupEndReason.TARGET_ABSENT
    )
    assert record["terminal_receipt"]
    assert record["projection_known"]
    admit(sweep, clock, recipe)


def test_unrelated_offline_node_does_not_hold_absent_exact_target(
    tmp_path: Path,
) -> None:

    sweep, fleet, clock, recipe, record = gone_scenario(tmp_path)
    record["reviewed_stops"] = [
        ReviewedCleanupStop(run_id="old-run", node_ids=["spk_a"]).model_dump_json()
    ]
    fleet.offline_nodes.add("spk_b")
    absent(fleet)
    sweep.observe_cleanup()
    assert (
        CleanupEnd.model_validate(record["end"]).reason
        == CleanupEndReason.TARGET_ABSENT
    )
    admit(sweep, clock, recipe)


def _cleanup_loads_after(tmp_path: Path, cycles: int) -> dict[str, Any]:
    """The cleanup bookkeeping after ``cycles`` clearings, each retired once its targets left."""
    sweep, *_ = gone_scenario(tmp_path)
    ended = CleanupEnd(reason=CleanupEndReason.TARGET_ABSENT, observed_at=1.0)
    loads = sweep.state.data["cleanup_loads"]
    loads.clear()
    for cycle in range(cycles):
        key = f"clearing-{cycle}"
        loads[key] = {"request_key": key, "end": ended.model_dump(mode="json")}
        sweep.state.data["own_loads"].append({"request_key": key})
        sweep.observe_cleanup()
    return loads


def test_retired_cleanup_bookkeeping_does_not_grow_with_clearings(tmp_path: Path):
    few = _cleanup_loads_after(tmp_path / "few", 3)
    many = _cleanup_loads_after(tmp_path / "many", 30)
    assert set(few) == {"clearing-2"}
    assert set(many) == {"clearing-29"}  # the newest retired one stays


# ----------------------------------------------------------------------------
# A cleanup the Controller ended with unconfirmed stops retires once its targets are gone.
#
# Recorded on the hardware sweep (2026-10-16): 8 old cleanup records whose Controller
# receipt was terminal with stops unconfirmed were never observed again, so they kept
# spark-2297 from placement for as long as a workload the sweep did not own ran there.
# A terminal receipt is final; current fleet facts retire the record, and only fresh,
# complete, online facts that show the stop targets gone do.


OLD_RUN = {
    "alias": "old",
    "recipe": "external",
    "run_id": "old-run",
    "node_ids": ["spk_a"],
    "ready": True,
}


def terminal_scenario(tmp_path: Path):
    recipe = FakeRecipe("ready", local="cached")
    sweep, fleet, clock = make_sweep(
        tmp_path, [recipe], [FakeModel("m1", local="cached")]
    )
    sweep.preflight()
    sweep.refresh_catalog()
    sweep.state.data["cleanup_loads"]["old-request"] = {
        "request_key": "old-request",
        "app_id": "old-load",
        "state": "failed",
        "terminal_receipt": {
            "id": "old-load",
            "request_key": "old-request",
            "state": "failed",
        },
        "reviewed_stops": [
            ReviewedCleanupStop(run_id="old-run", node_ids=["spk_a"]).model_dump_json()
        ],
    }
    sweep.state.data["took_over"] = True
    fleet.runs.append(dict(OLD_RUN))
    return sweep, fleet, clock, recipe, sweep.state.data["cleanup_loads"]["old-request"]


@pytest.mark.parametrize("projection_known", ["unset", None, False])
def test_a_terminal_cleanup_retires_once_its_targets_are_gone(
    tmp_path: Path, projection_known
) -> None:
    sweep, fleet, clock, recipe, record = terminal_scenario(tmp_path)
    if projection_known != "unset":
        record["projection_known"] = projection_known
    sweep.observe_cleanup()
    assert "end" not in record
    sweep.fleet = fetch_fleet(sweep.vk, sweep.cfg.default_spark_memory)
    assert "spk_a" in sweep._cleanup_nodes()

    fleet.runs.clear()
    sweep.observe_cleanup()  # within its backoff: no look yet
    assert "end" not in record
    clock.sleep(record["observation_budget"]["next_check"] - clock.now())
    sweep.observe_cleanup()
    assert (
        CleanupEnd.model_validate(record["end"]).reason
        == CleanupEndReason.TARGET_ABSENT
    )
    assert record["terminal_receipt"]["state"] == "failed"  # the receipt is kept
    sweep.fleet = fetch_fleet(sweep.vk, sweep.cfg.default_spark_memory)
    assert sweep._cleanup_nodes() == set()
    assert sweep._take_over(clock.now())
    sweep._apply([policy.Placement(sweep.recipes[recipe.key], ("spk_a",))], clock.now())
    assert recipe.key in sweep.state.slots


def test_an_offline_target_node_never_retires_a_terminal_cleanup(
    tmp_path: Path,
) -> None:
    sweep, fleet, clock, _recipe, record = terminal_scenario(tmp_path)
    fleet.runs.clear()
    fleet.offline_nodes = {"spk_a"}
    for _ in range(3):
        sweep.observe_cleanup()
        assert "end" not in record
        clock.sleep(record["observation_budget"]["next_check"] - clock.now())
    fleet.offline_nodes = set()
    sweep.observe_cleanup()
    assert "end" in record


@pytest.mark.parametrize(
    "no_targets", [{"reviewed_stops": []}, {"reviewed_stops": None}, {}]
)
def test_a_terminal_cleanup_without_targets_retires_beside_a_foreign_workload(
    tmp_path: Path, no_targets
) -> None:
    """Recorded on the live sweep (2026-10-16): 13 of 52 unresolved terminal records
    named no stop target and waited for a fleet with no runs, which never comes."""

    sweep, fleet, clock, _recipe, record = terminal_scenario(tmp_path)
    record.pop("reviewed_stops")
    record.update(no_targets)
    # A workload that is not the sweep's runs on spk_a, and spk_b is offline.
    fleet.offline_nodes = {"spk_b"}
    sweep.fleet = fetch_fleet(sweep.vk, sweep.cfg.default_spark_memory)
    assert "spk_a" in sweep._cleanup_nodes()
    sweep.observe_cleanup()
    assert "end" not in record  # incomplete facts never invent absence

    fleet.offline_nodes = set()
    clock.sleep(record["observation_budget"]["next_check"] - clock.now())
    sweep.observe_cleanup()
    assert (
        CleanupEnd.model_validate(record["end"]).reason
        == CleanupEndReason.TARGET_ABSENT
    )
    assert any(run["run_id"] == "old-run" for run in fleet.runs)
    sweep.fleet = fetch_fleet(sweep.vk, sweep.cfg.default_spark_memory)
    assert sweep._cleanup_nodes() == set()


@pytest.mark.parametrize("loads", [3, 10])
def test_a_cleanup_pass_reads_the_fleet_once_for_every_load(
    tmp_path: Path, loads: int
) -> None:
    sweep, fleet, _clock, _recipe, record = terminal_scenario(tmp_path)
    fleet.runs.clear()
    cleanups = sweep.state.data["cleanup_loads"]
    for index in range(1, loads):
        cleanups[f"old-request-{index}"] = {
            **record,
            "request_key": f"old-request-{index}",
        }
    reads = fleet.fleet_reads
    sweep.observe_cleanup()
    assert all("end" in load for load in cleanups.values())
    assert fleet.fleet_reads - reads == 1


# ----------------------------------------------------------------------------
# A clearing the sweep decides on is a load it submits, or a refusal it records.
#
# Recorded on the hardware sweep (2026-10-13): the clearing budget had been spent days
# earlier and was never given back, so every later clearing decision returned at once
# without a load. The sweep profile still held three assignments no lane accounted for
# (one of them running: a 115 GB TensorRT-LLM workload the previous stop load had started).
# Each review was blocked by that workload, the sweep said it had "outlived a clearing"
# that was never submitted, and both lanes idled with ready work.


FIXTURE = json.loads(
    (FIXTURES / "sweep-exhausted-clearing-2026-10-13.json").read_text(encoding="utf-8")
)


SWEPT = ("fastcontext", "hunyuanocr")


ORPHANS = {row["assignment_name"] for row in FIXTURE["profile_assignments"]}


LEFTOVER = FIXTURE["runs"][0]


@pytest.fixture
def gateway():
    gateway = Gateway()
    yield gateway
    gateway.stop()


def _recorded_world(tmp_path: Path, gateway: Gateway):
    recipes = [FakeRecipe(slug, local="cached", memory=20 * GB) for slug in SWEPT]
    sweep, fleet, clock = make_sweep(
        tmp_path,
        recipes,
        [FakeModel("m1", local="cached")],
        gateway=gateway,
        only=SWEPT,
    )
    for row in FIXTURE["profile_assignments"]:
        selector = row["recipe_selector"]
        fleet.recipes[selector] = FakeRecipe(
            selector.partition("/")[2],
            memory=FIXTURE["declared_memory_bytes"].get(selector, 20 * GB),
            alias=row["assignment_name"],
        )
    fleet.profiles[90] = {
        "revision": 1,
        "latest": None,
        "labels": {"purpose": "hardware-sweep"},
        "assignments": [dict(row) for row in FIXTURE["profile_assignments"]],
    }
    fleet.runs.extend(dict(run) for run in FIXTURE["runs"])
    sweep.state.data.update(json.loads(json.dumps(FIXTURE["state"])))
    sweep.state.save()
    return sweep, fleet, clock


def _results(tmp_path: Path) -> list[dict[str, Any]]:
    path = tmp_path / "results.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _blocked_by_leftover(sweep, clock) -> None:
    recipe = sweep.recipes[f"vonk-forge/{SWEPT[0]}"]
    sweep._blocked({}, {}, [policy.Placement(recipe, ("spk_a",))], clock.now())


def test_the_recorded_state_sweeps_on_without_restarting_what_no_lane_needs(
    tmp_path: Path, gateway: Gateway
) -> None:
    sweep, fleet, clock = _recorded_world(tmp_path, gateway)
    started: set[str] = set()
    alerts: list[str] = []

    def watch(_now: float) -> None:
        started.update(run["alias"] for run in fleet.runs)
        alerts.extend(sweep.state.data.get("alerts", []))

    clock.hooks.append(watch)
    assert sweep.run() == 0

    assert {e["status"] for e in sweep.state.recipes.values()} == {"passed"}
    assert not any(run["alias"] in ORPHANS for run in fleet.runs)
    assert not ((ORPHANS - {LEFTOVER["alias"]}) & started)
    assert (
        not {a["assignment_name"] for a in fleet.profiles[90]["assignments"]} & ORPHANS
    )
    assert not [a for a in alerts if a.startswith("IDLE WITH READY WORK")]
    assert not any("outlived" in str(r.get("reason")) for r in _results(tmp_path))


def test_a_clearing_decision_submits_a_cleanup_after_an_old_budget_was_spent(
    tmp_path: Path, gateway: Gateway
) -> None:
    sweep, fleet, clock = _recorded_world(tmp_path, gateway)
    sweep.preflight()
    sweep.refresh_catalog()
    # The recorded decision (cleared_for == the holders) was never submitted.
    _blocked_by_leftover(sweep, clock)
    waits = [r for r in _results(tmp_path) if r.get("status") == "waiting"]
    assert waits
    assert "was not submitted" in waits[-1]["reason"]
    assert not any("outlived" in str(r.get("reason")) for r in _results(tmp_path))
    assert not sweep.state.data.get("takeover_fallback")

    sweep._take_over(clock.now())

    takeovers = [i for i in sweep.state.data["own_loads"] if i["kind"] == "takeover"]
    assert len(takeovers) == 1
    app = fleet.apps[takeovers[0]["application_id"]]
    assert [row["target_id"] for row in app["effects"]] == [LEFTOVER["run_id"]]
    assert not app["assign"]  # nothing the profile no longer holds is started
    assert sweep.state.data["cleared_by"] == takeovers[0]["request_key"]


@pytest.mark.parametrize("ended", [False, True, None])
@pytest.mark.parametrize("decide_clearing", [True, False])
def test_ready_lane_submits_a_decided_clearing_before_its_shortcut(
    tmp_path: Path, gateway: Gateway, ended: bool | None, decide_clearing: bool
) -> None:
    sweep, fleet, clock = _recorded_world(tmp_path, gateway)
    holders = [
        "moss-vl-realtime-11b-pytorch-single-d03f0",
        "pixal3d-pytorch-single-55cb4",
    ]
    fleet.runs.clear()
    for alias, node in zip(holders, ("spk_a", "spk_b"), strict=True):
        fleet.runs.append(
            dict(LEFTOVER, alias=alias, run_id=f"run-{alias}", node_ids=[node])
        )
    fleet.cleanup_stop_seconds.update(dict.fromkeys(holders, 600))
    sweep.state.data["own_aliases"].extend(holders)
    sweep.state.data.pop("cleared_for", None)
    if ended is None:
        # No cleanup history: an existing slot was another early-success exit.
        sweep.state.data["cleanup_loads"].clear()
        sweep.state.slots["retired"] = {
            "alias": "absent",
            "phase": "finished",
            "node_ids": [],
        }
    elif ended:
        for load in sweep.state.data["cleanup_loads"].values():
            load.pop("terminal_receipt")
            load["end"] = CleanupEnd(
                reason=CleanupEndReason.TARGET_ABSENT, observed_at=clock.now()
            ).model_dump(mode="json")
    sweep.preflight()
    sweep.refresh_catalog()
    if decide_clearing:
        _blocked_by_leftover(sweep, clock)
        _blocked_by_leftover(sweep, clock)
        assert sweep.state.data["cleared_for"] == holders
        assert not sweep.state.data.get("cleared_by")
        assert not sweep.state.data["took_over"]
        assert not sweep.state.data.get("clearing_refusal")
        assert "was not submitted" in _results(tmp_path)[-1]["reason"]
    assert sweep.fleet.presences
    assert any(s.id not in sweep._cleanup_nodes() for s in sweep.sparks())

    assert sweep._take_over(clock.now(), place_ready=True)

    takeovers = [i for i in sweep.state.data["own_loads"] if i["kind"] == "takeover"]
    if not decide_clearing:
        assert not takeovers  # the ready-lane shortcut still avoids an empty clearing
        return
    assert len(takeovers) == 1
    app = fleet.apps[takeovers[0]["application_id"]]
    assert {row["target_id"] for row in app["effects"]} == {
        f"run-{alias}" for alias in holders
    }
    assert not app["assign"]
    assert sweep.state.data["cleared_by"] == takeovers[0]["request_key"]
    _blocked_by_leftover(sweep, clock)
    assert "outlived a clearing" in _results(tmp_path)[-1]["reason"]
    assert sweep._take_over(clock.now(), place_ready=True)
    assert len(fleet.apps) == 1  # observe the submitted clearing, never replay it


@pytest.mark.parametrize("place_ready", [False, True])
def test_a_refused_clearing_is_the_recorded_wait_and_is_decided_again(
    tmp_path: Path, gateway: Gateway, place_ready: bool
) -> None:
    sweep, fleet, clock = _recorded_world(tmp_path, gateway)
    sweep.preflight()
    sweep.refresh_catalog()
    original = fleet._load
    blocker = FIXTURE["review_blocker"]

    def refusing(n, data, a):
        if "--review" in a and not data["assignments"]:
            return 2, {
                "allowed": False,
                "effects": {"runs": [], "adopted": []},
                "admission_decisions": [],
                "reasons": [{"severity": "error", **blocker}],
            }
        return original(n, data, a)

    fleet._load = refusing
    _blocked_by_leftover(sweep, clock)
    assert sweep._take_over(clock.now(), place_ready=place_ready)
    assert sweep.state.data["takeover_fallback"]
    assert not any(i["kind"] == "takeover" for i in sweep.state.data["own_loads"])
    reason = sweep.state.data["clearing_reason"]
    assert reason.startswith("clearing refused")
    assert blocker["code"] in reason
    events = [e["message"] for e in sweep.state.data["events"]]
    assert sum(blocker["code"] in m for m in events) == 1

    # The next blocked review names the refusal and decides the clearing again.
    _blocked_by_leftover(sweep, clock)
    assert blocker["code"] in _results(tmp_path)[-1]["reason"]
    assert sweep.state.data["takeover_budget"]["attempts"] == 0
    fleet._load = original
    sweep._take_over(clock.now(), place_ready=place_ready)
    assert any(i["kind"] == "takeover" for i in sweep.state.data["own_loads"])


# Same-key re-entry of a clearing whose reviewed stops were already recorded: it
# submits only when the fresh review equals the original intent, never a new one.
REVIEW_WITHOUT_PRUNE = {"observe_cleanup"}


PROFILE_EDIT_WITHOUT_GUARD = {
    (
        "sweep_adopt.py",
        "_rollback",
    ): "Only undoes edits after guarded placement; no new load is submitted.",
    (
        "sweep_fleet.py",
        "claim_profile",
    ): "Configures only an empty, newly claimed profile before lanes start.",
    (
        "prefetch.py",
        "_live_assignments",
    ): "Recreates only the separate never-loaded pin profile after canonical absence.",
    ("prefetch.py", "release_pins"): "Edits the separate never-loaded pin profile.",
    ("prefetch.py", "_reconcile_pins"): "Edits the separate never-loaded pin profile.",
}


def test_every_review_of_a_new_intent_reconciles_the_profile_first() -> None:
    """Guard for the class: no load of the sweep profile carries what no lane needs."""

    source = run_source()
    missing = []
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.FunctionDef) or node.name in REVIEW_WITHOUT_PRUNE:
            continue
        reviews = [
            call.lineno
            for call in ast.walk(node)
            if isinstance(call, ast.Call)
            and any(
                isinstance(arg, ast.Constant) and arg.value == "--review"
                for arg in call.args
            )
        ]
        prunes = [
            call.lineno
            for call in ast.walk(node)
            if isinstance(call, ast.Call)
            and isinstance(call.func, ast.Attribute)
            and call.func.attr == "_prune_profile"
        ]
        if reviews and not (prunes and min(prunes) < min(reviews)):
            missing.append(node.name)
    assert missing == []

    # Include starred CLI args: _apply builds ["add", recipe.key] before its call.
    for path in (ROOT / "spark_sweep").glob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if not isinstance(node, ast.FunctionDef):
                continue
            if (path.name, node.name) in PROFILE_EDIT_WITHOUT_GUARD:
                assert PROFILE_EDIT_WITHOUT_GUARD[path.name, node.name]
                continue
            calls = [call for call in ast.walk(node) if isinstance(call, ast.Call)]
            edits = []
            for call in calls:
                if not (
                    isinstance(call.func, ast.Attribute)
                    and call.func.attr in ("run", "call")
                    and call.args
                    and isinstance(call.args[0], ast.Constant)
                    and call.args[0].value == "profile"
                ):
                    continue
                args = list(call.args[1:])
                for arg in call.args[1:]:
                    if isinstance(arg, ast.Starred) and isinstance(arg.value, ast.Name):
                        args.extend(
                            value
                            for assignment in ast.walk(node)
                            if isinstance(assignment, ast.Assign)
                            and any(
                                isinstance(target, ast.Name)
                                and target.id == arg.value.id
                                for target in assignment.targets
                            )
                            and isinstance(assignment.value, (ast.List, ast.Tuple))
                            for value in assignment.value.elts
                        )
                if any(
                    isinstance(arg, ast.Constant)
                    and arg.value in ("add", "remove", "configure", "import")
                    for arg in args
                ):
                    edits.append(call.lineno)
            guards = [
                call.lineno
                for call in calls
                if isinstance(call.func, ast.Attribute)
                and call.func.attr in ("_profile_edit_ready", "_prune_profile")
            ]
            if edits and not (guards and min(guards) < min(edits)):
                missing.append(f"{path.name}:{node.name}")
    assert missing == []


def test_a_new_run_clears_a_foreign_run_despite_the_last_runs_takeover(
    tmp_path: Path, gateway: Gateway
) -> None:
    sweep, fleet, _clock = make_sweep(
        tmp_path,
        [FakeRecipe("glm", local="cached", memory=20 * GB)],
        [FakeModel("m1", local="cached")],
        gateway=gateway,
    )
    sweep.state.data.update(took_over=True, takeover_fallback=True)
    fleet.runs.append(
        {
            "alias": "coder",
            "recipe": "vonk-forge/coder",
            "run_id": "run-coder",
            "node_ids": ["spk_a"],
            "ready": True,
        }
    )

    assert sweep.run() == 0

    assert sweep.state.data["own_loads"][0]["kind"] == "takeover"


def test_limit_counts_only_verdicts_of_this_run(
    tmp_path: Path, gateway: Gateway
) -> None:
    sweep, _fleet, clock = _recorded_world(tmp_path, gateway)
    sweep.cfg.limit = 1
    sweep.refresh_catalog()
    keys = [f"vonk-forge/{slug}" for slug in SWEPT]
    old = sweep.state.entry("vonk-forge/older")
    old.update(status="passed", finished_at=sweep.run_started_at - 100)
    assert [r.key for r in sweep.pending()] == keys[
        :1
    ]  # an earlier run's verdict is not counted

    sweep.state.entry(keys[0]).update(status="passed", finished_at=clock.now())
    assert sweep.pending() == []  # this run's own verdict is

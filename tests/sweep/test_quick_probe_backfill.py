"""Low-priority quick-probe backfill for Working recipes without a probe (#4794)."""

from __future__ import annotations

import json
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from sweep_fakes import (
    FakeModel,
    FakeRecipe,
    Gateway,
    ImmediateExecutor,
    make_sweep,
)

from recipe_tooling.qualification import documents
from recipe_tooling.qualification.documents import ROOT, recipe_api
from spark_sweep.identity import current_identity
from spark_sweep.lifecycle import RecipeStatus
from spark_sweep.owner import OwnerStatus
from spark_sweep.quick_probe import burst, runner
from spark_sweep.quick_probe.budget import Budget
from spark_sweep.quick_probe.client import ProbeGapError
from spark_sweep.quick_probe.plan import ProbePlan
from spark_sweep.quick_probe.runner import ProbeStep, result
from spark_sweep.sweep_contract import SweepSlotPhase, SweepWait, SweepWaitReason
from spark_sweep.sweep_fleet import SWEEP_LABEL
from spark_sweep.sweep_probe import (
    PROBE_BACKFILL_KEY,
    ProbeBackfillMarker,
    ProbeBackfillMode,
    has_quick_probe,
    probe_backfill_marked,
)
from vonk_forge_contracts import (
    CURRENT_QUICK_PROBE_SUITE,
    QualificationCauseCode,
    QualificationEvidenceRecord,
    QualificationOutcome,
    QualificationPlatform,
    QualificationSummary,
    QualificationTopology,
    QuickProbeGap,
    QuickProbeLane,
    QuickProbeLaneResult,
    QuickProbeResult,
    RecipeQualificationEvidence,
)
from vonk_forge_contracts.quick_probe import DecodeMeasure

SINGLE = "agents-a1-nvfp4-r0b0tlab-vllm-single"
KEY_A = "vonk-forge/a"
KEY_B = "vonk-forge/b"
CONTENT_A = "a" * 64
CONTENT_B = "b" * 64
MODEL_DIGEST = "1" * 64


@pytest.fixture
def gateway():
    gateway = Gateway()
    yield gateway
    gateway.stop()


def _rows(tmp_path: Path, step: str) -> list[dict[str, Any]]:
    path = tmp_path / "results.jsonl"
    if not path.is_file():
        return []
    return [
        row
        for line in path.read_text().splitlines()
        if (row := json.loads(line)).get("step") == step
    ]


def _pass_evidence(
    recipe: Any, *, with_probe: bool = False
) -> RecipeQualificationEvidence:
    identity = current_identity(recipe)
    record = QualificationEvidenceRecord(
        identity=identity,
        outcome=QualificationOutcome.PASSED,
        blame=None,
        cause_code=QualificationCauseCode.HARDWARE_PASS,
        cause_summary=QualificationSummary.PASSED,
        tested_at=datetime(2026, 12, 1, tzinfo=UTC),
        platform=QualificationPlatform(
            controller_source_sha="a" * 40,
            controller_version="1.0.0",
            spark_count=recipe.node_count,
            topology=QualificationTopology.SINGLE
            if recipe.node_count == 1
            else QualificationTopology.MULTI,
        ),
        evidence_refs=("0" * 64,),
    )
    probes: tuple[QuickProbeResult, ...] = ()
    if with_probe:
        probes = (
            result(
                recipe.content_sha256,
                {},
                datetime(2026, 12, 2, tzinfo=UTC),
                [
                    QuickProbeLaneResult(
                        lane=QuickProbeLane.TOOL_CALL, gap=QuickProbeGap.BUSY
                    )
                ],
            ),
        )
    return RecipeQualificationEvidence(
        recipe_key=recipe.key, records=(record,), quick_probe=probes
    )


def _seed_working(
    sweep: Any,
    key: str,
    *,
    with_probe: bool = False,
    attempts: int = 1,
) -> None:
    recipe = sweep.recipes[key]
    evidence = _pass_evidence(recipe, with_probe=with_probe)
    sweep.qualification_evidence[key] = evidence
    sweep.state.data.setdefault("qualification_evidence", {})[key] = (
        evidence.model_dump(mode="json")
    )
    sweep.state.entry(key).update(
        status=RecipeStatus.PASSED,
        attempts=attempts,
        content_sha256=recipe.content_sha256,
        finished_at=100.0,
    )
    sweep.state.save()


def _make_backfill_sweep(
    tmp_path: Path,
    gateway: Gateway,
    recipes: list[FakeRecipe],
    models: list[FakeModel] | None = None,
) -> tuple[Any, Any, Any]:
    sweep, fleet, clock = make_sweep(
        tmp_path,
        recipes,
        models or [FakeModel(MODEL_DIGEST, local="cached")],
        gateway=gateway,
    )
    for recipe in recipes:
        sweep.defs._recipe_apis[recipe.slug] = recipe_api(SINGLE, ROOT)
    sweep.executor = ImmediateExecutor()
    sweep.refresh_catalog()
    return sweep, fleet, clock


def _fake(slug: str, content: str, **kwargs: Any) -> FakeRecipe:
    return FakeRecipe(
        slug,
        digests=(MODEL_DIGEST,),
        local="cached",
        memory=10**11,
        content=content,
        detail=_detail(),
        **kwargs,
    )


def _detail() -> dict[str, Any]:
    return documents.recipe(SINGLE).model_dump(mode="json", by_alias=True)


# ----------------------------------------------------------------------- pure helpers


def test_has_quick_probe_matches_content_and_current_suite() -> None:
    assert not has_quick_probe(None, CONTENT_A)
    empty = RecipeQualificationEvidence(recipe_key=KEY_A)
    assert not has_quick_probe(empty, CONTENT_A)
    other_content = result(
        CONTENT_B,
        {},
        datetime(2026, 12, 1, tzinfo=UTC),
        [QuickProbeLaneResult(lane=QuickProbeLane.TOOL_CALL, gap=QuickProbeGap.BUSY)],
    )
    assert not has_quick_probe(
        RecipeQualificationEvidence(recipe_key=KEY_A, quick_probe=(other_content,)),
        CONTENT_A,
    )
    matching = result(
        CONTENT_A,
        {},
        datetime(2026, 12, 1, tzinfo=UTC),
        [QuickProbeLaneResult(lane=QuickProbeLane.TOOL_CALL, gap=QuickProbeGap.BUSY)],
    )
    assert has_quick_probe(
        RecipeQualificationEvidence(recipe_key=KEY_A, quick_probe=(matching,)),
        CONTENT_A,
    )


def test_probe_backfill_marked_matches_and_fails_closed_on_corrupt_marker() -> None:
    assert not probe_backfill_marked({}, CONTENT_A)
    marker = ProbeBackfillMarker(
        content_sha256=CONTENT_A,
        suite=CURRENT_QUICK_PROBE_SUITE,
        at=1.0,
        mode=ProbeBackfillMode.IDLE,
    ).model_dump(mode="json")
    assert probe_backfill_marked({PROBE_BACKFILL_KEY: marker}, CONTENT_A)
    # Different content is not suppressed by the old marker.
    assert not probe_backfill_marked({PROBE_BACKFILL_KEY: marker}, CONTENT_B)
    # A corrupted marker fails closed so it can never cause a repeat loop.
    assert probe_backfill_marked({PROBE_BACKFILL_KEY: {"bad": True}}, CONTENT_A)
    assert probe_backfill_marked({PROBE_BACKFILL_KEY: "not-a-dict"}, CONTENT_A)


# ------------------------------------------------------------ idle & loaded backfill


def test_idle_fleet_backfills_working_recipe_without_running_smoke(
    tmp_path: Path, gateway: Gateway, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(burst, "STAGGER_SECONDS", 0.0)
    fake = _fake("a", CONTENT_A)
    sweep, _, _ = _make_backfill_sweep(tmp_path, gateway, [fake])
    _seed_working(sweep, KEY_A, attempts=2)

    sweep.run()

    assert not _rows(tmp_path, "smoke")
    [row] = _rows(tmp_path, "quick-probe")
    measured = QuickProbeResult.model_validate(row["quick_probe"])
    assert measured.content_sha256 == CONTENT_A
    decode = next(i for i in measured.lanes if i.lane is QuickProbeLane.DECODE_CODE)
    assert isinstance(decode.measure, DecodeMeasure)
    assert sweep.qualification_evidence[KEY_A].quick_probe == (measured,)
    entry = sweep.state.recipes[KEY_A]
    assert entry["status"] == RecipeStatus.PASSED
    assert entry["attempts"] == 2
    marker = ProbeBackfillMarker.model_validate(entry[PROBE_BACKFILL_KEY])
    assert marker.content_sha256 == CONTENT_A
    assert marker.suite == CURRENT_QUICK_PROBE_SUITE
    assert marker.mode is ProbeBackfillMode.IDLE


def test_already_loaded_working_recipe_is_probed_without_loading_or_removing(
    tmp_path: Path, gateway: Gateway, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(burst, "STAGGER_SECONDS", 0.0)
    fake = _fake("a", CONTENT_A)
    sweep, fleet, _ = _make_backfill_sweep(tmp_path, gateway, [fake])
    _seed_working(sweep, KEY_A, attempts=3)
    alias = "a"
    # Pre-load the recipe in the sweep profile with an explicit option choice.
    profile = fleet.profiles.setdefault(sweep.cfg.sweep_profile, fleet._empty())
    profile["labels"] = {SWEEP_LABEL[0]: SWEEP_LABEL[1]}
    profile["assignments"].append(
        {
            "assignment_name": alias,
            "recipe_selector": KEY_A,
            "option_choices": {},
        }
    )
    fleet.runs.append(
        {
            "run_id": "run-existing",
            "node_ids": ["spk_a"],
            "alias": alias,
            "recipe": KEY_A,
            "ready": True,
        }
    )
    sweep.refresh_catalog()

    sweep.run()

    assert not [
        c
        for c in fleet.calls
        if c[0] == sweep.cfg.sweep_profile and c[1][:2] == ("profile", "load")
    ]
    assert not [
        c
        for c in fleet.calls
        if c[0] == sweep.cfg.sweep_profile and c[1][:2] == ("profile", "remove")
    ]
    assert not _rows(tmp_path, "smoke")
    [row] = _rows(tmp_path, "quick-probe")
    measured = QuickProbeResult.model_validate(row["quick_probe"])
    assert measured.content_sha256 == CONTENT_A
    assert sweep.state.recipes[KEY_A]["status"] == RecipeStatus.PASSED
    assert sweep.state.recipes[KEY_A]["attempts"] == 3
    marker = ProbeBackfillMarker.model_validate(
        sweep.state.recipes[KEY_A][PROBE_BACKFILL_KEY]
    )
    assert marker.mode is ProbeBackfillMode.ALREADY_LOADED
    # The pre-existing assignment stays in the sweep profile.
    assert any(a["assignment_name"] == alias for a in profile["assignments"])


@pytest.mark.parametrize("reported_revision", ["old-revision", None])
def test_already_loaded_with_wrong_or_missing_revision_is_not_probed_directly(
    tmp_path: Path, gateway: Gateway, reported_revision: str | None
) -> None:
    fake = _fake("a", CONTENT_A)
    sweep, fleet, _ = _make_backfill_sweep(tmp_path, gateway, [fake])
    _seed_working(sweep, KEY_A)
    profile = fleet.profiles.setdefault(sweep.cfg.sweep_profile, fleet._empty())
    profile["assignments"].append(
        {
            "assignment_name": "a",
            "recipe_selector": KEY_A,
        }
    )
    fleet.runs.append(
        {
            "run_id": "run-old",
            "node_ids": ["spk_a"],
            "alias": "a",
            "recipe": KEY_A,
            "recipe_revision_id": reported_revision,
            "ready": True,
        }
    )

    assert not sweep._schedule_probe_backfill(sweep.clock.now(), allow_load=False)
    assert KEY_A not in sweep.state.slots
    assert PROBE_BACKFILL_KEY not in sweep.state.recipes[KEY_A]


def test_existing_probe_for_same_content_is_not_backfilled(
    tmp_path: Path, gateway: Gateway
) -> None:
    fake = _fake("a", CONTENT_A)
    sweep, fleet, _ = _make_backfill_sweep(tmp_path, gateway, [fake])
    _seed_working(sweep, KEY_A, with_probe=True)

    sweep.run()

    assert not [c for c in fleet.calls if c[1][:2] == ("profile", "load")]
    assert not _rows(tmp_path, "quick-probe")
    assert PROBE_BACKFILL_KEY not in sweep.state.recipes[KEY_A]


# ------------------------------------------------------------------ priority & safety


def test_pending_work_runs_before_idle_backfill(
    tmp_path: Path, gateway: Gateway, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(burst, "STAGGER_SECONDS", 0.0)
    working = _fake("a", CONTENT_A)
    pending = _fake("b", CONTENT_B)
    sweep, _, _ = _make_backfill_sweep(tmp_path, gateway, [working, pending])
    _seed_working(sweep, KEY_A)
    sweep.state.entry(KEY_B)["status"] = RecipeStatus.PENDING
    sweep.state.save()

    order: list[str] = []
    original_apply = sweep._apply

    def record_apply(placements: Any, now: float, *, probe_only: bool = False) -> Any:
        order.extend(
            f"{p.recipe.key}:{'probe' if probe_only else 'test'}" for p in placements
        )
        return original_apply(placements, now, probe_only=probe_only)

    sweep._apply = record_apply
    sweep.run()

    assert order == [f"{KEY_B}:test", f"{KEY_A}:probe"]


def test_owner_activity_and_foreign_runs_block_backfill(
    tmp_path: Path, gateway: Gateway
) -> None:
    fake = _fake("a", CONTENT_A)
    sweep, fleet, _ = _make_backfill_sweep(tmp_path, gateway, [fake])
    _seed_working(sweep, KEY_A)
    # Foreign run appearing between catalog passes must be observed live and not evicted.
    fleet.runs.append(
        {
            "run_id": "run-foreign",
            "node_ids": ["spk_a"],
            "alias": "someone-else",
            "recipe": "other/foreign",
            "ready": True,
        }
    )

    assert not sweep._schedule_probe_backfill(sweep.clock.now(), allow_load=True)
    assert KEY_A not in sweep.state.slots
    assert PROBE_BACKFILL_KEY not in sweep.state.recipes[KEY_A]

    # Owner pause also blocks backfill even when the fleet is empty.
    fleet.runs.clear()
    sweep.owner_status = OwnerStatus(paused=True, reason="owner active")
    assert not sweep._schedule_probe_backfill(sweep.clock.now(), allow_load=True)
    assert KEY_A not in sweep.state.slots
    assert PROBE_BACKFILL_KEY not in sweep.state.recipes[KEY_A]


# ------------------------------------------------------------------------ fault tests


def test_durable_marker_written_before_crash_prevents_repeat(
    tmp_path: Path, gateway: Gateway
) -> None:
    fake = _fake("a", CONTENT_A)
    sweep, fleet, _ = _make_backfill_sweep(tmp_path, gateway, [fake])
    _seed_working(sweep, KEY_A)

    saved_before_apply: list[dict[str, Any]] = []
    original_apply = sweep._apply

    def crash_on_apply(placements: Any, now: float, *, probe_only: bool = False) -> Any:
        # Read from disk to prove durability before the load call runs.
        disk = json.loads(sweep.state.path.read_text())
        saved_before_apply.append(disk["recipes"][KEY_A][PROBE_BACKFILL_KEY])
        raise RuntimeError("simulated crash before load reply")

    sweep._apply = crash_on_apply
    with pytest.raises(RuntimeError, match="simulated crash"):
        sweep._schedule_probe_backfill(sweep.clock.now(), allow_load=True)

    assert len(saved_before_apply) == 1
    marker = ProbeBackfillMarker.model_validate(saved_before_apply[0])
    assert marker.content_sha256 == CONTENT_A
    assert marker.mode is ProbeBackfillMode.IDLE

    # Restarting after the crash sees the durable marker and does not repeat.
    sweep._apply = original_apply
    assert not sweep._schedule_probe_backfill(sweep.clock.now(), allow_load=True)
    assert not [c for c in fleet.calls if c[1][:2] == ("profile", "load")]
    assert sweep.state.recipes[KEY_A]["status"] == RecipeStatus.PASSED


def test_failed_backfill_load_preserves_working_status_and_does_not_repeat(
    tmp_path: Path, gateway: Gateway
) -> None:
    fake = _fake("a", CONTENT_A, fail_load="simulated load failure")
    sweep, fleet, _ = _make_backfill_sweep(tmp_path, gateway, [fake])
    _seed_working(sweep, KEY_A, attempts=4)

    sweep.run()

    entry = sweep.state.recipes[KEY_A]
    assert entry["status"] == RecipeStatus.PASSED
    assert entry["attempts"] == 4
    marker = ProbeBackfillMarker.model_validate(entry[PROBE_BACKFILL_KEY])
    assert marker.mode is ProbeBackfillMode.IDLE
    assert not _rows(tmp_path, "smoke")
    # Exactly one backfill add/load attempt on the sweep profile (excluding pin profile).
    add_calls = [
        c
        for c in fleet.calls
        if c[0] == sweep.cfg.sweep_profile and c[1][:2] == ("profile", "add")
    ]
    assert len(add_calls) == 1
    # A subsequent tick never retries the failed backfill.
    assert not sweep._schedule_probe_backfill(sweep.clock.now(), allow_load=True)


def test_blocked_review_during_backfill_preserves_working_status(
    tmp_path: Path, gateway: Gateway
) -> None:
    fake = _fake("a", CONTENT_A)
    sweep, fleet, _ = _make_backfill_sweep(tmp_path, gateway, [fake])
    _seed_working(sweep, KEY_A, attempts=2)
    fleet.faults.append(
        (("profile", "load", "--review"), "review.refused", "cannot place")
    )

    sweep.run()

    entry = sweep.state.recipes[KEY_A]
    assert entry["status"] == RecipeStatus.PASSED
    assert entry["attempts"] == 2
    marker = ProbeBackfillMarker.model_validate(entry[PROBE_BACKFILL_KEY])
    assert marker.mode is ProbeBackfillMode.IDLE
    assert not sweep._schedule_probe_backfill(sweep.clock.now(), allow_load=True)


def test_owner_preemption_during_backfill_preserves_working_status(
    tmp_path: Path, gateway: Gateway, monkeypatch: pytest.MonkeyPatch
) -> None:
    reached = threading.Event()

    def slow_lane(
        plan: ProbePlan, client: Any, budget: Budget
    ) -> list[QuickProbeLaneResult]:
        assert budget.stop is not None
        reached.set()
        budget.stop.wait(30.0)
        raise ProbeGapError(QuickProbeGap.ENDED, "preempted")

    steps = tuple(
        ProbeStep(step.lanes, slow_lane)
        if QuickProbeLane.DECODE_CODE in step.lanes
        else step
        for step in runner.STEPS
    )
    monkeypatch.setattr(runner, "STEPS", steps)
    monkeypatch.setattr(burst, "STAGGER_SECONDS", 0.0)

    fake = _fake("a", CONTENT_A)
    sweep, fleet, clock = _make_backfill_sweep(tmp_path, gateway, [fake])
    _seed_working(sweep, KEY_A, attempts=5)
    # Use a real background executor so preemption can interrupt the running probe.
    pool = ThreadPoolExecutor(max_workers=2)
    sweep.executor = pool
    preempted: list[float] = []

    def owner(at: float) -> None:
        slot = sweep.state.slots.get(KEY_A)
        if slot and slot["phase"] == "probing" and not preempted and reached.wait(5):
            preempted.append(at)
            fleet.owner_load(2, 600)

    clock.hooks.append(owner)
    try:
        sweep.run()
    finally:
        pool.shutdown(wait=True)

    assert preempted
    entry = sweep.state.recipes[KEY_A]
    assert entry["status"] == RecipeStatus.PASSED
    assert entry["attempts"] == 5
    marker = ProbeBackfillMarker.model_validate(entry[PROBE_BACKFILL_KEY])
    assert marker.mode is ProbeBackfillMode.IDLE
    [row] = _rows(tmp_path, "quick-probe")
    assert row["end"] == "preempted"
    # Preempted backfill is not repeated after the owner leaves.
    assert not sweep._schedule_probe_backfill(sweep.clock.now(), allow_load=True)


def test_expire_wait_on_probe_only_slot_leaves_passed_entry_clean(
    tmp_path: Path, gateway: Gateway
) -> None:
    fake = _fake("a", CONTENT_A)
    sweep, _, _ = _make_backfill_sweep(tmp_path, gateway, [fake])
    _seed_working(sweep, KEY_A, attempts=3)
    slot: dict[str, Any] = {
        "phase": SweepSlotPhase.LOADING,
        "request_key": "req-probe",
        "alias": "a",
        "node_ids": ["spk_a"],
        "probe_only": True,
    }
    sweep.state.slots[KEY_A] = slot
    watch = {
        "wait": SweepWait(
            reason=SweepWaitReason.ENDPOINT_PUBLICATION, detail="waiting"
        ).model_dump(mode="json"),
        "wait_started_at": sweep.clock.now() - 600.0,
        "wait_deadline": sweep.clock.now() - 1.0,
    }

    sweep._expire_wait(KEY_A, slot, watch)

    assert slot["phase"] is SweepSlotPhase.FINISHED
    entry = sweep.state.recipes[KEY_A]
    assert entry["status"] == RecipeStatus.PASSED
    assert entry["attempts"] == 3
    for untouched in ("exit_repeat", "controller_wait", "wait_deferral", "not_before"):
        assert untouched not in entry

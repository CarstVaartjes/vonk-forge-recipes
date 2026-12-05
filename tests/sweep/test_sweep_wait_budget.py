"""All wait reasons share a finite deadline and evidence-bearing lane release."""

from __future__ import annotations

import ast
import threading
from concurrent.futures import Future
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest
from repo_root import ROOT
from sweep_fakes import FakeModel, FakeRecipe, make_sweep

from spark_sweep import smoke, verdict
from spark_sweep.report import build_status
from spark_sweep.sweep_contract import (
    ControllerWait,
    ControllerWaitBlocker,
    ControllerWaitOperation,
    SweepWait,
    SweepWaitCode,
    SweepWaitExpiry,
    SweepWaitReason,
)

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
        sweep.state.entry(recipe.key).pop("controller_wait", None)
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
    assert "exit_repeat" not in entry
    assert entry["evidence"]["evidence_command"].startswith("vonkctl fleet evidence ")
    assert any(c[:2] == ("profile", "cancel") for _, c in fleet.calls)
    assert recipe.key not in [r.key for r in sweep.pending()]

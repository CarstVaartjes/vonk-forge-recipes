"""The three stops of ``run``: SIGTERM detaches, SIGINT cancels, a pause file drains."""

from __future__ import annotations

import json
import os
import signal
import threading
from collections.abc import Callable
from concurrent.futures import Future
from functools import partial
from pathlib import Path
from typing import Any

import pytest
from sweep_fakes import FakeModel, FakeRecipe, Gateway, make_sweep

from spark_sweep import smoke_job, sweep_smoke
from spark_sweep.policy import TimeoutPolicy
from spark_sweep.stop import (
    PAUSE_FILE,
    StopEvent,
    StopMode,
    stop_after,
)
from spark_sweep.window import Window, WindowKind

pytest_plugins = ["sweep_bounds"]
pytestmark = pytest.mark.usefixtures("bounded_clock")

GAP = 1800.0  # the process is gone this long: more than any lane window of these scenarios
KEY = "vonk-forge/a"


TIMEOUTS = TimeoutPolicy(
    first_start_seconds=600.0, floor_seconds=600.0, cap_seconds=600.0
)


@pytest.fixture
def gateway():
    gateway = Gateway()
    yield gateway
    gateway.stop()


def _send(number: signal.Signals, clock: Any, ready: Callable[[], bool]) -> list[int]:
    """Deliver the real signal, once, at the first pause of the fake clock where ``ready``."""
    sent: list[int] = []

    def hook(_now: float) -> None:
        if not sent and ready():
            sent.append(0)
            os.kill(os.getpid(), number)

    clock.hooks.append(hook)
    return sent


def _phase(sweep: Any, key: str = KEY) -> str | None:
    slot = sweep.state.slots.get(key)
    return slot["phase"] if slot else None


class Parked:
    """An executor whose smoke never ends: the process dies with its smoke in flight."""

    def submit(self, _fn: Any, *_args: Any) -> Future[Any]:
        return Future()

    def shutdown(self, **_kwargs: Any) -> None:
        pass


def _calls_after(fleet: Any, start: int) -> list[tuple[str, ...]]:
    return [c for _, c in fleet.calls[start:]]


def _mid_loading(tmp_path: Path, gateway: Gateway):
    sweep, fleet, clock = make_sweep(
        tmp_path,
        [FakeRecipe("a", load_seconds=900)],
        [FakeModel("m1")],
        gateway=gateway,
        restore_owner=2,
        timeouts=TIMEOUTS,
    )
    start = clock.now()
    sent = _send(
        signal.SIGTERM,
        clock,
        lambda: _phase(sweep) == "loading" and clock.now() - start > 200,
    )
    return sweep, fleet, clock, sent, lambda: None


def _mid_smoke(tmp_path: Path, gateway: Gateway):
    sweep, fleet, clock = make_sweep(
        tmp_path,
        [FakeRecipe("a")],
        [FakeModel("m1")],
        gateway=gateway,
        restore_owner=2,
        timeouts=TIMEOUTS,
    )
    sweep.executor = Parked()
    sent = _send(
        signal.SIGTERM,
        clock,
        lambda: _phase(sweep) == "smoking" and KEY in sweep.futures,
    )
    return sweep, fleet, clock, sent, lambda: None


def _mid_job(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
):
    recipe = FakeRecipe("a", adapter="artifact-job")
    sweep, fleet, clock = make_sweep(
        tmp_path, [recipe], [FakeModel("m1")], restore_owner=2, timeouts=TIMEOUTS
    )
    submitted = fleet._recipe_job

    def running(a: list[str]) -> tuple[int, Any]:
        code, document = submitted(a)
        if a[0] == "submit":
            document["state"] = "running"  # the Controller works on the job
        return code, document

    fleet._recipe_job = running
    asleep = smoke_job.smoke_job
    waiting: list[int] = []
    gone = threading.Event()
    request.addfinalizer(gone.set)

    def watch(_seconds: float) -> None:  # the smoke thread polls the running job
        waiting.append(0)
        gone.wait(30)
        raise RuntimeError("this process is gone")

    monkeypatch.setattr(
        sweep_smoke, "smoke_job", partial(asleep, sleep=watch, now=lambda: 0.0)
    )
    sent = _send(
        signal.SIGTERM,
        clock,
        lambda: _phase(sweep) == "smoking" and bool(waiting),
    )

    def finished_while_away() -> None:
        monkeypatch.setattr(sweep_smoke, "smoke_job", asleep)
        for job in fleet.jobs.values():
            job["state"] = "succeeded"

    return sweep, fleet, clock, sent, finished_while_away


@pytest.mark.parametrize("where", ["loading", "smoke", "job"])
def test_a_detached_sweep_leaves_its_work_running_and_the_next_process_finishes_it(
    where: str,
    tmp_path: Path,
    gateway: Gateway,
    monkeypatch: pytest.MonkeyPatch,
    request: pytest.FixtureRequest,
) -> None:
    if where == "loading":
        first, fleet, clock, sent, away = _mid_loading(tmp_path, gateway)
    elif where == "smoke":
        first, fleet, clock, sent, away = _mid_smoke(tmp_path, gateway)
    else:
        first, fleet, clock, sent, away = _mid_job(tmp_path, monkeypatch, request)
    # The signal arrives; the process leaves at once without touching the Controller.
    seen = len(fleet.calls)
    assert first.run() == 143
    assert sent
    saved = json.loads((tmp_path / "state.json").read_text())
    assert saved["slots"][KEY]["phase"] == (
        "loading" if where == "loading" else "smoking"
    )
    assert not fleet.writes(2)  # the owner profile is not restored by a detach
    assert not [c for c in _calls_after(fleet, seen) if c[:2] == ("profile", "cancel")]
    assert any(app["state"] == "running" for app in fleet.apps.values()) == (
        where == "loading"
    )

    # A fresh process, long after: it adopts the lane and ends it with a verdict.
    clock.hooks.clear()
    clock.t += GAP
    away()
    before = len(fleet.calls)
    again, _, _ = make_sweep(
        tmp_path,
        [FakeRecipe("a", load_seconds=900)]
        if where == "loading"
        else [FakeRecipe("a", adapter="artifact-job")]
        if where == "job"
        else [FakeRecipe("a")],
        [FakeModel("m1")],
        fleet=fleet,
        restore_owner=2,
        timeouts=TIMEOUTS,
    )
    applications: list[Any] = []
    facts = again._chat_facts

    def record(recipe: Any, alias: str, application: Any) -> Any:
        applications.append(application)
        return facts(recipe, alias, application)

    monkeypatch.setattr(again, "_chat_facts", record)
    assert again.run() == 0
    if (
        where == "smoke"
    ):  # the adopted lane's smoke gets the document of the launch that ran
        assert applications
        assert all(applications)
    entry = again.state.recipes[KEY]
    assert entry["status"] == "passed"
    assert entry["attempts"] == 1
    later = _calls_after(fleet, before)
    assert not [c for c in later if c[:2] == ("profile", "cancel")]
    assert not [c for c in later if c[:2] == ("profile", "add")]  # not placed again
    assert fleet.writes(2)  # the finished run restores the owner profile
    if where == "job":  # the job the first process submitted is the one that finished
        assert [step for step, _ in fleet.job_calls].count("submit") == 1
    rows = [
        json.loads(line)
        for line in (tmp_path / "results.jsonl").read_text().splitlines()
    ]
    assert [
        r["status"] for r in rows if r["recipe"] == KEY and r["step"] == "smoke"
    ] == ["passed"]


def test_a_detach_inside_a_pass_leaves_the_last_deliberate_save(
    tmp_path: Path, gateway: Gateway, monkeypatch: pytest.MonkeyPatch
) -> None:
    sweep, fleet, _ = make_sweep(
        tmp_path,
        [FakeRecipe("a")],
        [FakeModel("m1")],
        gateway=gateway,
        restore_owner=2,
        timeouts=TIMEOUTS,
    )
    run = sweep.vk.run
    sent: list[int] = []

    def watched(*args: Any, **kwargs: Any) -> Any:
        recorded = sweep.state.recipes.get(KEY, {}).get("status") == "passed"
        if (
            recorded
            and not sent
            and threading.current_thread() is threading.main_thread()
        ):
            sent.append(0)  # the pass has counted its attempt and is reading the fleet
            os.kill(os.getpid(), signal.SIGTERM)
        return run(*args, **kwargs)

    monkeypatch.setattr(sweep.vk, "run", watched)
    assert sweep.run() == 143
    assert sent
    again, _, _ = make_sweep(
        tmp_path,
        [FakeRecipe("a")],
        [FakeModel("m1")],
        fleet=fleet,
        restore_owner=2,
        timeouts=TIMEOUTS,
    )
    assert again.run() == 0
    assert again.state.recipes[KEY]["status"] == "passed"
    assert (
        again.state.recipes[KEY]["attempts"] == 1
    )  # the half-recorded pass was not saved


def test_ctrl_c_still_cancels_the_load_and_restores_the_owner_profile(
    tmp_path: Path, gateway: Gateway
) -> None:
    sweep, fleet, clock = make_sweep(
        tmp_path,
        [FakeRecipe("a", load_seconds=900)],
        [FakeModel("m1")],
        gateway=gateway,
        restore_owner=2,
        timeouts=TIMEOUTS,
    )
    sent = _send(signal.SIGINT, clock, lambda: _phase(sweep) == "loading")
    assert sweep.run() == 130
    assert sent
    assert [c for c in fleet.writes(90) if c[:2] == ("profile", "cancel")]
    assert fleet.writes(2)
    saved = json.loads((tmp_path / "state.json").read_text())
    assert saved["recipes"][KEY]["status"] == "pending"
    assert saved["slots"] == {}


def _recipes() -> list[FakeRecipe]:
    return [FakeRecipe(name, (f"m{i}",)) for i, name in enumerate("abc", 1)]


def _models() -> list[FakeModel]:
    return [FakeModel(f"m{i}") for i in (1, 2, 3)]


def test_a_pause_file_drains_lanes_in_flight_starts_nothing_and_restores_the_owner(
    tmp_path: Path, gateway: Gateway
) -> None:
    sweep, fleet, clock = make_sweep(
        tmp_path, _recipes(), _models(), gateway=gateway, restore_owner=2
    )
    paused: list[int] = []

    def pause(_now: float) -> None:
        if not paused and sweep.state.slots:
            paused.append(len(sweep.state.slots))
            (tmp_path / PAUSE_FILE).write_text("")

    clock.hooks.append(pause)
    assert sweep.run() == 0
    statuses = {k: e["status"] for k, e in sweep.state.recipes.items()}
    assert paused
    # Exactly the lanes in flight when the file appeared reached a verdict; the rest never started.
    assert sorted(statuses.values()).count("passed") == paused[0]
    assert sorted(statuses.values()).count("pending") == 3 - paused[0]
    assert fleet.writes(2)  # the owner profile is back
    assert json.loads((tmp_path / "status.json").read_text())["stop"] == "drain"

    # Removing the file lets the next run carry on with what is left.
    (tmp_path / PAUSE_FILE).unlink()
    again, _, _ = make_sweep(
        tmp_path, _recipes(), _models(), fleet=fleet, restore_owner=2
    )
    assert again.run() == 0
    assert {e["status"] for e in again.state.recipes.values()} == {"passed"}


def test_removing_the_pause_file_during_a_drain_resumes_placement(
    tmp_path: Path, gateway: Gateway
) -> None:
    sweep, _, clock = make_sweep(tmp_path, _recipes(), _models(), gateway=gateway)
    pause = tmp_path / PAUSE_FILE

    created: list[int] = []
    modes: list[StopMode] = []

    def toggle(_now: float) -> None:
        if not modes or modes[-1] is not sweep.stop_mode:
            modes.append(sweep.stop_mode)
        if sweep.state.slots and not created:
            created.append(0)
            pause.write_text("")
        elif sweep.stop_mode is StopMode.DRAIN:
            pause.unlink(missing_ok=True)  # lanes are still in flight: carry on

    clock.hooks.append(toggle)
    assert sweep.run() == 0
    assert {e["status"] for e in sweep.state.recipes.values()} == {"passed"}
    assert modes[:3] == [StopMode.RUN, StopMode.DRAIN, StopMode.RUN]


def test_a_run_started_with_the_pause_file_places_nothing_and_keeps_the_pins(
    tmp_path: Path, gateway: Gateway
) -> None:
    sweep, fleet, _ = make_sweep(
        tmp_path, _recipes(), _models(), gateway=gateway, restore_owner=2
    )
    (tmp_path / PAUSE_FILE).write_text("")
    assert sweep.run() == 0
    assert {e["status"] for e in sweep.state.recipes.values()} == {"pending"}
    assert not [c for c in fleet.writes(90) if c[1] in ("add", "load", "cancel")]
    assert not [c for c in fleet.writes(91) if c[1] == "remove"]  # no model unpinned


def test_an_owner_window_ignores_the_pause_file(tmp_path: Path) -> None:
    window = Window(WindowKind.SOAK, frozenset({KEY}))
    sweep, _, _ = make_sweep(
        tmp_path, [FakeRecipe("a")], [FakeModel("m1")], window=window
    )
    (tmp_path / PAUSE_FILE).write_text("")
    sweep.observe_stop()
    assert sweep.stop_mode is StopMode.RUN


def test_a_mode_that_ends_the_run_stays_as_it_is() -> None:
    for ending in (StopMode.DETACH, StopMode.CANCEL):
        assert all(stop_after(ending, event) is ending for event in StopEvent)

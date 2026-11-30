"""An owner window holds a passed lane: a soak measures it, fault trials time its heal."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from sweep_fakes import (
    GB,
    FakeModel,
    FakeRecipe,
    Gateway,
    ImmediateCatalogExecutor,
    make_sweep,
)

from recipe_tooling.qualification import documents
from recipe_tooling.qualification.documents import ROOT, recipe_api
from spark_sweep.fault import FaultKind
from spark_sweep.window import Window, WindowKind

pytest_plugins = ["sweep_bounds"]

SINGLE = "agents-a1-nvfp4-r0b0tlab-vllm-single"
DUAL = "qwen3-6-35b-a3b-fp8-eugr-vllm-dual"  # an mp dual
RAN = "a" * 64
KEY = "vonk-forge/a"


@pytest.fixture
def gateway():
    gateway = Gateway()
    yield gateway
    gateway.stop()


class Crash(BaseException):
    """The sweep process dies (not an interrupt): its state is all that is left."""


def rows(tmp_path: Path, step: str) -> list[dict[str, Any]]:
    return [
        row
        for line in (tmp_path / "results.jsonl").read_text().splitlines()
        if (row := json.loads(line)).get("step") == step
    ]


def soak_sweep(tmp_path: Path, gateway: Gateway, fake: FakeRecipe, **overrides: Any):
    window = Window(
        WindowKind.SOAK,
        frozenset({KEY}),
        soak_minimum_seconds=3000.0,
        soak_maximum_seconds=4 * 3600.0,
    )
    settings = {"window": window, "restore_owner": 1, "poll_seconds": 60.0}
    sweep, fleet, clock = make_sweep(
        tmp_path,
        [fake],
        [FakeModel("m1")],
        gateway=gateway,
        **{**settings, **overrides},
    )
    sweep.defs._recipe_apis["a"] = recipe_api(SINGLE, ROOT)
    sweep.executor = ImmediateCatalogExecutor()  # requests answer within their pass
    return sweep, fleet, clock


def single(observed: int) -> FakeRecipe:
    detail = documents.recipe(SINGLE).model_dump(mode="json", by_alias=True)
    return FakeRecipe(
        "a", memory=100 * GB, observed_memory=observed, content=RAN, detail=detail
    )


def held_for(sweep: Any, at: float) -> float | None:
    slot = sweep.state.slots.get(KEY)
    started = slot.get("hold_started_at") if slot else None
    return None if started is None else at - started


@pytest.mark.usefixtures("bounded_clock")
def test_a_soak_measures_the_settled_peak_then_gives_the_sparks_back(
    tmp_path: Path, gateway: Gateway
) -> None:
    fake = single(80 * GB)
    sweep, fleet, clock = soak_sweep(tmp_path, gateway, fake)

    def fill(at: float) -> None:
        held = held_for(sweep, at)
        if held is not None and held > 1200:
            fake.observed_memory = 90 * GB  # the cache filled, then stays

    clock.hooks.append(fill)
    sweep.run()

    [smoke] = rows(tmp_path, "smoke")
    [soak] = rows(tmp_path, "soak")
    assert smoke["status"] == "passed"
    assert (soak["status"], soak["end"]) == ("settled", "settled")
    assert soak["soak_seconds"] >= 3000
    # The Spark's use at the plateau (the fake's 4 GB OS share included).
    [row] = soak["measured_memory"]
    assert (row["role"], row["steady_bytes"]) == ("entrypoint", 94 * GB)
    assert sweep.state.recipes[KEY]["status"] == "passed"
    # The live evidence carries the raise, as the publisher will.
    assert {
        (row.role, row.steady_bytes)
        for row in sweep.qualification_evidence[KEY].measured_memory
    } == {("entrypoint", 94 * GB)}
    # The load reused each long prefix, through the gateway with the run's alias.
    prompts = [
        body["messages"][0]["content"]
        for body in gateway.bodies
        if str(body["messages"][0].get("content", "")).startswith("Document ")
    ]
    assert len(prompts) > len(set(prompts)) > 1
    assert soak["requests"]["ok"] > 0
    # It ends on its own and loads the owner's profile 1 last.
    last = [(p, c) for p, c in fleet.calls if c[:2] == ("profile", "load")][-1]
    assert last[0] == 1
    assert "--yes" in last[1]


@pytest.mark.usefixtures("bounded_clock")
@pytest.mark.parametrize("ended_by", ["owner", "interrupt"])
def test_an_owner_load_or_an_interrupt_ends_the_soak_and_keeps_the_pass(
    tmp_path: Path, gateway: Gateway, ended_by: str
) -> None:
    sweep, fleet, clock = soak_sweep(tmp_path, gateway, single(80 * GB))
    ended = []

    def end(at: float) -> None:
        held = held_for(sweep, at)
        if held is not None and held > 1800 and not ended:
            ended.append(at)
            if ended_by == "interrupt":
                raise KeyboardInterrupt
            fleet.owner_load(2, 600)

    clock.hooks.append(end)
    sweep.run()

    [soak] = rows(tmp_path, "soak")
    assert soak["end"] == "preempted"
    assert soak["measured_memory"]  # measured up to the end
    assert not rows(tmp_path, "requeue")
    assert sweep.state.recipes[KEY]["status"] == "passed"
    if ended_by == "interrupt":  # the owner's own load supersedes the restore
        last = [(p, c) for p, c in fleet.calls if c[:2] == ("profile", "load")][-1]
        assert last[0] == 1


@pytest.mark.usefixtures("bounded_clock")
def test_the_same_command_after_a_failed_try_loads_the_recipe_again(
    tmp_path: Path, gateway: Gateway
) -> None:
    fake = single(80 * GB)
    fake.fail_load = "runtime_process_exited: exit_cause=bad_arguments exception=boom"
    fake.fail_phase = "start"
    sweep, fleet, _ = soak_sweep(tmp_path, gateway, fake)
    sweep.run()
    assert sweep.state.recipes[KEY]["status"] == "failed"
    assert not rows(tmp_path, "soak")

    fake.fail_load = None  # the owner fixed it and starts the same window again
    again, _, _ = soak_sweep(tmp_path, gateway, fake, fleet=fleet)
    again.run()

    [soak] = rows(tmp_path, "soak")
    assert soak["measured_memory"]
    assert again.state.recipes[KEY]["status"] == "passed"


@pytest.mark.usefixtures("bounded_clock")
def test_a_hold_whose_saved_state_is_unreadable_ends_and_gives_the_sparks_back(
    tmp_path: Path, gateway: Gateway
) -> None:
    sweep, fleet, clock = soak_sweep(tmp_path, gateway, single(80 * GB))

    def lose(at: float) -> None:
        slot = sweep.state.slots.get(KEY)
        if slot and slot.get("soak"):
            del slot["soak"]

    clock.hooks.append(lose)
    sweep.run()

    [soak] = rows(tmp_path, "soak")
    assert soak["status"] == "unmeasured"
    assert sweep.state.recipes[KEY]["status"] == "passed"
    last = [(p, c) for p, c in fleet.calls if c[:2] == ("profile", "load")][-1]
    assert last[0] == 1


@pytest.mark.usefixtures("bounded_clock")
@pytest.mark.parametrize("resumed", [True, False])
def test_a_restarted_window_resumes_the_soak_a_plain_sweep_ends_it(
    tmp_path: Path, gateway: Gateway, resumed: bool
) -> None:
    fake = single(80 * GB)
    sweep, fleet, clock = soak_sweep(tmp_path, gateway, fake)

    def spike_then_crash(at: float) -> None:
        held = held_for(sweep, at)
        if held is None:
            return
        fake.observed_memory = 95 * GB if 600 <= held < 1200 else 90 * GB
        if held > 1500:
            raise Crash

    clock.hooks.append(spike_then_crash)
    with pytest.raises(Crash):
        sweep.run()
    clock.hooks.clear()
    fake.observed_memory = 90 * GB

    again, _, _ = soak_sweep(
        tmp_path, gateway, fake, fleet=fleet, **({} if resumed else {"window": None})
    )
    again.run()

    [soak] = rows(tmp_path, "soak")
    assert sweep.state.recipes[KEY]["status"] == "passed"
    if not resumed:
        # Only the owner starts a window: a sweep without it ends the hold at once.
        assert soak["end"] == "window-closed"
        return
    assert (soak["status"], soak["end"]) == ("settled", "settled")
    # The spike before the crash came back from the saved samples.
    assert soak["measured_memory"][0]["steady_bytes"] == 99 * GB
    assert len(rows(tmp_path, "smoke")) == 1  # the same run, not a second try


class FakeInjector:
    def __init__(self, calls: list[tuple[Any, ...]], clock: Any) -> None:
        self.calls = calls
        self.clock = clock

    def inject(
        self, kind: FaultKind, node: str, seconds: int, target: str | None
    ) -> str | None:
        self.calls.append((kind, node, target, self.clock.now()))
        return None


@pytest.mark.usefixtures("bounded_clock")
def test_fault_trials_time_the_exit_and_the_heal_of_a_dual(
    tmp_path: Path, gateway: Gateway
) -> None:
    detail = documents.recipe(DUAL).model_dump(mode="json", by_alias=True)
    fake = FakeRecipe("a", node_count=2, content=RAN, detail=detail)
    window = Window(WindowKind.FAULT, frozenset({KEY}), fault_seconds=60)
    sweep, fleet, clock = make_sweep(
        tmp_path,
        [fake],
        [FakeModel("m1")],
        gateway=gateway,
        window=window,
        restore_owner=1,
        poll_seconds=5.0,
    )
    injected: list[tuple[Any, ...]] = []
    sweep.choose_injector = lambda node: FakeInjector(injected, clock)
    reads: list[tuple[str, int | None, str]] = []

    def health(node: str, port: int | None, path: str) -> int:
        reads.append((node, port, path))
        if not injected or injected[-1][0] != FaultKind.PARTITION:
            return 200
        since = clock.now() - injected[-1][3]
        # Rank 0 exits 20 s into the partition; the platform starts the run again (a new
        # run id), serving a minute after the restore.
        for run in fleet.runs:
            run["ready"] = not 20 <= since < 120
            if since >= 20 and not run["run_id"].startswith("again-"):
                run["run_id"] = f"again-{run['run_id']}"
        return 0 if 20 <= since < 120 else 200

    sweep.read_health = health
    sweep.run()

    [(partition, node, _, _), (pause, paused_on, target, _)] = injected
    assert (partition, node) == (FaultKind.PARTITION, "spark-b")
    assert (pause, paused_on) == (FaultKind.PAUSE, "spark-b")
    assert str(target).startswith("again-")  # the run serving now, not the first one
    # Rank 0's own interface, read on rank 0's Spark.
    [interface] = documents.recipe(DUAL).interfaces
    assert {(node, port, path) for node, port, path in reads} == {
        ("spark-a", 8000, interface.health_path)  # pyright: ignore[reportAttributeAccessIssue]
    }
    partition, pause = rows(tmp_path, "fault")
    assert partition["status"] == "passed"
    assert partition["backend"] == "mp"
    assert 20 <= partition["fault"]["exit_after_s"] <= 25
    assert partition["fault"]["serving_after_s"] >= 120
    assert pause["status"] == "passed"
    assert pause["fault"]["exit_after_s"] is None
    assert sweep.state.recipes[KEY]["status"] == "passed"
    last = [(p, c) for p, c in fleet.calls if c[:2] == ("profile", "load")][-1]
    assert last[0] == 1

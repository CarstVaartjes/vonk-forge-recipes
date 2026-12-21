"""The owner window: holds, soaks and fault trials of a passed lane."""

from __future__ import annotations

import json
import subprocess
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
from test_admission_maximum_cap import record

from recipe_tooling.qualification import documents
from recipe_tooling.qualification.documents import ROOT, recipe_api
from recipe_tooling.qualification.evidence_retention import retained
from recipe_tooling.qualification.evidence_store import merge_evidence
from recipe_tooling.qualification.memory_need.evidence import (
    measured_peak_bytes,
    published_measured_peaks,
)
from spark_sweep import fault, memory, soak_load
from spark_sweep.chat_probe import ChatFacts
from spark_sweep.fault import (
    FaultKind,
    FaultVerdict,
    LabScriptInjector,
    ManualInjector,
    Observation,
    Trial,
    TrialPhase,
)
from spark_sweep.qualification import history_evidence
from spark_sweep.soak import (
    SETTLE_TOLERANCE_BYTES,
    WINDOW_SECONDS,
    SoakOutcome,
    SoakSamples,
    notes,
    reclaimable_cache,
)
from spark_sweep.window import Window, WindowKind
from vonk_forge_contracts import (
    QualificationMeasuredRoleMemory,
    RecipeQualificationEvidence,
)
from vonk_forge_contracts.api import ChatApi

# ----------------------------------------------------------------------------
# An owner window holds a passed lane: a soak measures it, fault trials time its heal.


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


# ----------------------------------------------------------------------------
# A soak raises a role's measured steady peak through the evidence a smoke already writes.


TOTAL = 130 * GB


ALIAS = "served"


# A single-role recipe whose prefix cache fills on demand, long after its smoke.
SLUG = "qwen4-35b-a3b-exlr8-k4-kindlingai-tessera-single"


RECIPE = documents.recipe(SLUG)


DIGEST = documents.recipe_digest(SLUG)


SOAK_KEY = f"vonk-forge/{SLUG}"


[ROLE] = RECIPE.topology.roles


DECLARED = ROLE.resources.memory.peak_bytes


APPLICATION = {
    "progress": {
        "intended_profile": {
            "assignments": [
                {"alias": ALIAS, "nodes": [{"node_id": "n1", "role": "entrypoint"}]}
            ]
        }
    }
}


def fleet(
    used: int, loaded: tuple[str, ...] = (ALIAS,), run_state: str = "running"
) -> dict[str, Any]:
    return {
        "nodes": [
            {
                "id": "n1",
                "loaded": [
                    {"alias": alias, "run_state": run_state} for alias in loaded
                ],
                "inventory": {
                    "host_settings": {
                        "swap": {"total_bytes": 16 * GB, "free_bytes": 15 * GB}
                    }
                },
                "telemetry": {
                    "sample": {
                        "memory_total_bytes": TOTAL,
                        "memory_available_bytes": TOTAL - used,
                    }
                },
            }
        ]
    }


def sample(at: float, samples: SoakSamples, document: dict[str, Any]) -> SoakSamples:
    observed = memory.observe(document, samples.node_ids, ALIAS, samples.declared_bytes)
    return samples.add(at, observed)


def soak(
    *curve: int, loaded: tuple[str, ...] = (ALIAS,), every: int = 1
) -> SoakSamples:
    """One sample in every ``every``-th window, ``curve`` the Spark's use in each."""
    samples = SoakSamples(
        started_at=0.0, alias=ALIAS, node_ids=("n1",), declared_bytes=DECLARED
    )
    for index, used in enumerate(curve):
        samples = sample(index * every * WINDOW_SECONDS, samples, fleet(used, loaded))
    return samples


def soak_row(samples: SoakSamples) -> dict[str, Any]:
    rows = memory.measurement(samples.observed(), APPLICATION, ALIAS, RECIPE, DIGEST)
    return {
        "recipe": SOAK_KEY,
        "step": "soak",
        "status": samples.outcome(),
        "measured_memory": [row.model_dump(mode="json") for row in rows],
    }


def test_a_settled_soak_raises_the_published_steady_peak() -> None:
    smoke = RecipeQualificationEvidence(
        recipe_key=SOAK_KEY,
        records=(record(RECIPE, DIGEST),),
        measured_memory=(
            QualificationMeasuredRoleMemory(
                content_sha256=DIGEST, role="entrypoint", steady_bytes=90 * GB
            ),
        ),
    )
    samples = soak(110 * GB, 118 * GB)
    # A sweep restart reads the samples back from its state and carries on.
    samples = SoakSamples.model_validate_json(samples.model_dump_json())
    for window, used in enumerate((125 * GB, 126 * GB, 126 * GB, 125 * GB), start=2):
        samples = sample(window * WINDOW_SECONDS, samples, fleet(used))
    assert samples.outcome() == SoakOutcome.SETTLED

    measured = history_evidence(soak_row(samples))
    assert measured is not None
    assert measured.records == ()  # never a verdict
    evidence = retained(merge_evidence(smoke, measured), RECIPE, DIGEST)
    [published] = published_measured_peaks(RECIPE, DIGEST, evidence)
    # Above the declaration and under the admission maximum: admission reserves it.
    assert DECLARED < measured_peak_bytes(126 * GB) == published.peak_bytes
    # Above the declaration: the soak's envelope note says so.
    assert [note["case"] for note in notes(samples)] == ["memory-envelope"]


def test_a_rise_in_the_final_quarter_is_growing_and_still_measured() -> None:
    step = 2 * SETTLE_TOLERANCE_BYTES
    samples = soak(*(90 * GB + window * step for window in range(8)))
    assert samples.outcome() == SoakOutcome.GROWING
    assert "memory-growth" in {note["case"] for note in notes(samples)}
    [row] = soak_row(samples)["measured_memory"]
    # A lower bound, and still safe to raise.
    assert row["steady_bytes"] == 90 * GB + 7 * step


def test_a_short_soak_cannot_tell_a_plateau() -> None:
    assert soak(90 * GB, 90 * GB, 90 * GB).outcome() == SoakOutcome.TOO_SHORT
    # Three windows sampled over a long span are still three points of the curve.
    assert soak(90 * GB, 90 * GB, 90 * GB, every=5).outcome() == SoakOutcome.TOO_SHORT


def test_the_peak_keeps_the_sample_it_was_read_in() -> None:
    observed = soak(90 * GB, 99 * GB, 95 * GB, 94 * GB).observed()
    assert observed is not None
    [peak] = observed["nodes"]
    assert peak["used_bytes"] == 99 * GB
    assert (peak["swap_total_bytes"], peak["swap_used_bytes"]) == (16 * GB, GB)


def test_samples_shared_restarting_or_after_the_run_left_are_not_the_runs() -> None:
    shared = soak(100 * GB, 100 * GB, 100 * GB, 100 * GB, loaded=(ALIAS, "other"))
    gone = soak(5 * GB, 5 * GB, 5 * GB, 5 * GB, loaded=())
    restarting = SoakSamples(
        started_at=0.0, alias=ALIAS, node_ids=("n1",), declared_bytes=1
    )
    for window in range(4):
        restarting = sample(
            window * WINDOW_SECONDS, restarting, fleet(120 * GB, run_state="starting")
        )
    for samples in (shared, gone, restarting):
        assert samples.outcome() == SoakOutcome.UNMEASURED
        assert history_evidence(soak_row(samples)) is None


def test_a_spare_ram_cache_is_told_from_a_fixed_store_by_its_build_context(
    tmp_path: Path,
) -> None:
    context = tmp_path / RECIPE.execution.build.context.path
    context.mkdir(parents=True)
    (context / "kv-store.yaml").write_text("store:\n  kind: spare_ram\n")
    assert reclaimable_cache(RECIPE, tmp_path)
    (context / "kv-store.yaml").write_text("store:\n  kind: mem\n")
    assert not reclaimable_cache(RECIPE, tmp_path)
    # The tessera build context ships no spare-RAM store config.
    assert not reclaimable_cache(RECIPE, documents.ROOT)
    # A build context this source cannot read is unknown: nothing is published on it.
    assert reclaimable_cache(RECIPE, tmp_path / "missing")


def test_the_load_plan_reuses_each_long_prefix_and_stays_within_half_the_window() -> (
    None
):
    facts = ChatFacts(api=ChatApi.model_construct(reasoning=None), launch=RECIPE)
    window = soak_load.context_tokens(RECIPE)
    assert window
    bodies = [soak_load.request(index, ALIAS, facts) for index in range(12)]
    prefixes = [body["messages"][0]["content"] for body in bodies if body]
    assert len(prefixes) == 12
    turns = soak_load.TURNS
    assert len(set(prefixes)) == 12 // turns  # each prefix is sent TURNS times in a row
    assert all(prefixes[i] == prefixes[i - i % turns] for i in range(12))
    assert max(len(p.split()) for p in prefixes) <= window // 2 + 2
    assert all(body["max_tokens"] <= 64 for body in bodies if body)
    assert bodies[5] == soak_load.request(5, ALIAS, facts)  # a restart resends the same


# ----------------------------------------------------------------------------
# A fault trial's verdict follows its timeline; the lab script takes nothing outside its set.


T0 = 1000.0


def trial(kind: FaultKind = FaultKind.PARTITION) -> Trial:
    return fault.start(
        Trial(kind=kind, seconds=60, node="b", health_node="a", load_seconds=600),
        T0 - 10,
    )


def run(timeline: Trial, until: float, health: Any, *, answered: bool = True) -> Trial:
    """Observe every 5 s from the baseline on; inject at T0 when the baseline holds.

    ``answered``: whether chats are answered from T0 on (rank 0 healthy or not).
    """
    at = T0 - 10
    while at <= until and timeline.phase not in fault.TERMINAL:
        code = health(at)
        timeline = fault.advance(
            timeline,
            Observation(
                at=at,
                health=code,
                serving=code == 200,
                request_ok=code == 200 and (answered or at <= T0),
            ),
        )
        if fault.ready(timeline) and at >= T0:
            timeline = fault.injected(timeline, at)
        at += 5
    return timeline


def exits(after: float, back: float) -> Any:
    return lambda at: 0 if T0 + after <= at < T0 + back else 200


def test_a_partition_passes_when_rank_0_exits_within_30_s_and_serves_again() -> None:
    done = run(trial(), T0 + 900, exits(20, 180))
    assert done.phase is TrialPhase.RECOVERED
    assert fault.verdict(done) is FaultVerdict.PASSED
    assert fault.summary(done)["exit_after_s"] == 20


def always_healthy(_at: float) -> int:
    return 200


@pytest.mark.parametrize(
    ("health", "answered"),
    [
        (exits(60, 300), True),  # exits and heals, but after a minute
        (always_healthy, False),  # health answers while requests hang (mp, F-1)
    ],
)
def test_a_partition_fails_when_rank_0_exits_late_or_never(
    health: Any, answered: bool
) -> None:
    done = run(trial(), T0 + 900, health, answered=answered)
    assert done.injected_at is not None
    assert fault.verdict(done) is FaultVerdict.FAILED


def test_a_pause_passes_when_the_run_serves_again_without_an_exit() -> None:
    done = run(trial(FaultKind.PAUSE), T0 + 900, always_healthy)
    assert done.phase is TrialPhase.RECOVERED
    assert done.exited_at is None
    assert fault.verdict(done) is FaultVerdict.PASSED


def test_a_restarted_sweep_carries_the_trial_on_from_its_saved_state() -> None:
    partial = run(trial(), T0 + 30, exits(20, 180))
    assert partial.phase is TrialPhase.EXITED
    saved = Trial.model_validate_json(partial.model_dump_json())
    done = run(saved.model_copy(update={"observations": []}), T0 + 900, exits(20, 180))
    assert fault.verdict(done) is FaultVerdict.PASSED
    assert done.exited_at == partial.exited_at


def test_an_injection_that_was_refused_ends_unobserved_at_its_deadline() -> None:
    refused = trial().model_copy(update={"detail": "no terminal"})
    done = run(refused, T0 + 900, always_healthy)
    assert done.phase is TrialPhase.EXPIRED
    assert fault.verdict(done) is FaultVerdict.UNOBSERVED


def test_the_injectors_run_the_one_script_with_the_owners_root() -> None:
    calls: list[tuple[list[str], Any]] = []

    def runner(argv: list[str], **options: Any) -> subprocess.CompletedProcess[str]:
        calls.append((argv, options.get("timeout")))
        if argv[0] == "ssh" and "-t" in argv:
            raise subprocess.TimeoutExpired(argv, options["timeout"])
        return subprocess.CompletedProcess(argv, 0, "", "")

    lab = LabScriptInjector(runner)
    assert lab.inject(FaultKind.PAUSE, "spark-b", 60, "run-1") is None
    assert calls[-1][0][-6:] == ["sudo", "-n", fault.LAB_SCRIPT, "pause", "60", "run-1"]
    calls.clear()
    # Without a terminal for the password nothing runs and nothing is injected.
    unattended = ManualInjector(runner, interactive=lambda: False)
    assert unattended.inject(FaultKind.PARTITION, "spark-b", 60, None) is not None
    assert not calls
    # With one, the copy goes to the login user's home and every step is bounded: a sudo
    # that never finishes is not an injection.
    manual = ManualInjector(runner, interactive=lambda: True)
    assert manual.inject(FaultKind.PARTITION, "spark-b", 60, None) is not None
    (copy, copy_timeout), (_, sudo_timeout) = calls
    assert copy[-1] == f"spark-b:{fault.MANUAL_COPY}"
    assert copy_timeout == sudo_timeout == fault.MAXIMUM_FAULT_SECONDS


@pytest.mark.parametrize(
    "arguments",
    [
        [],
        ["reboot", "10"],
        ["partition-links", "0"],
        ["partition-links", "301"],
        ["partition-links", "10", "enp1s0f1np1"],
        ["pause", "sshd", "10"],
        ["pause", "vonk-$(id)", "10"],
        ["pause", "vonk-a", "1e3"],
    ],
)
def test_the_lab_script_refuses_anything_outside_its_set(arguments: list[str]) -> None:
    done = subprocess.run(
        ["bash", str(fault.SCRIPT_SOURCE), *arguments],
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    assert done.returncode == 2

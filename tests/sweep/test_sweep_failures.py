"""Failure handling: classes, retry, timeouts, evidence, clusters, model-level causes."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from repo_root import FIXTURES
from sweep_fakes import FakeModel, FakeRecipe, Gateway, make_sweep

from spark_sweep import policy, workload_exit
from spark_sweep.catalog import parse_fleet
from spark_sweep.policy import TimeoutPolicy
from spark_sweep.smoke import HttpConfig
from spark_sweep.sweep_contract import RunExit, SweepFailureClass, WorkloadExitCause
from spark_sweep.vonkctl import VonkctlTimeout
from vonk_forge_contracts import QualificationCauseCode

# Vendored verbatim from vonk-forge: control/tests/test_vonkctl_json_contract.py produces it from
# what `vonkctl --json fleet` prints.
RUN_EXITS_SOURCE = (
    "https://github.com/CarstVaartjes/vonk-forge/blob/7e3fd2729369965a889d8df8a1b5d6d2135958f9/"
    "schemas/vonkctl/vectors/fleet-run-exits-v1.json"
)
RUN_EXITS = FIXTURES / "fleet-run-exits-v1.json"

pytest_plugins = ["sweep_bounds"]
pytestmark = pytest.mark.usefixtures("bounded_clock")


@pytest.fixture
def gateway():
    gateway = Gateway()
    yield gateway
    gateway.stop()


def _entry(sweep, slug: str) -> dict[str, Any]:
    return sweep.state.recipes[f"vonk-forge/{slug}"]


def test_failed_load_is_recorded_with_phase_class_and_evidence(
    tmp_path: Path, gateway: Gateway
) -> None:
    good = FakeRecipe("good", ("m1",))
    bad = FakeRecipe(
        "bad",
        ("m2",),
        fail_load="runtime_process_exited: exit_cause=bad_arguments exception=container exited with code 1: unsupported kernel",
        fail_phase="start",
    )
    sweep, fleet, _ = make_sweep(
        tmp_path, [good, bad], [FakeModel("m1"), FakeModel("m2")], gateway=gateway
    )
    sweep.run()
    assert _entry(sweep, "good")["status"] == "passed"  # the other lane is unaffected
    failed = _entry(sweep, "bad")
    assert failed["status"] == "failed"
    assert (failed["phase"], failed["failure_class"]) == ("start", "start")
    assert "unsupported kernel" in failed["error"]
    assert Path(failed["evidence_bundle"]).exists()  # `fleet evidence` was downloaded
    line = next(
        json.loads(x)
        for x in (tmp_path / "results.jsonl").read_text().splitlines()
        if '"failed"' in x
    )
    assert line["recipe"] == "vonk-forge/bad"
    assert line["phase"] == "start"
    assert line["evidence"]
    # A failed recipe is stopped and removed from the lane profile.
    assert fleet.profiles[90]["assignments"] == []


def test_transient_failure_recovers_beyond_the_old_attempt_limit(
    tmp_path: Path, gateway: Gateway
) -> None:
    flaky = FakeRecipe(
        "flaky",
        fail_load="runtime_process_exited: exit_cause=unclassified",
        fail_phase="start",
    )
    sweep, fleet, clock = make_sweep(
        tmp_path, [flaky], [FakeModel("m1")], gateway=gateway
    )

    def recover(_now):
        attempts = sweep.state.recipes.get(flaky.key, {}).get("attempts", 0)
        # Alike exits end in a verdict at three; these differ, so they keep being retried.
        causes = ("exit_cause=unclassified", "exit_cause=start_refused")
        fleet.recipes[flaky.key].fail_load = (
            "" if attempts >= 4 else f"runtime_process_exited: {causes[attempts % 2]}"
        )

    clock.hooks.append(recover)
    sweep.run()
    entry = _entry(sweep, "flaky")
    assert entry["status"] == "passed"
    assert entry["attempts"] >= 4


def test_non_transient_failure_is_not_retried(tmp_path: Path, gateway: Gateway) -> None:
    oom = FakeRecipe(
        "oom",
        fail_load="runtime_process_exited: exit_cause=oom_killed exception=CUDA error: out of memory",
        fail_phase="start",
    )
    sweep, _, _ = make_sweep(tmp_path, [oom], [FakeModel("m1")], gateway=gateway)
    sweep.run()
    assert _entry(sweep, "oom")["attempts"] == 1
    assert _entry(sweep, "oom")["failure_class"] == "oom"


def test_load_timeout_cancels_the_application(tmp_path: Path, gateway: Gateway) -> None:
    slow = FakeRecipe("slow", load_seconds=10**6)
    sweep, fleet, _ = make_sweep(
        tmp_path,
        [slow],
        [FakeModel("m1")],
        gateway=gateway,
        timeouts=TimeoutPolicy(first_start_seconds=300),
    )
    sweep.run()
    entry = _entry(sweep, "slow")
    assert (entry["status"], entry["phase"]) == ("deferred", "timeout")
    assert any(c[:2] == ("profile", "cancel") for p, c in fleet.calls if p == 90)


def test_smoke_failure_is_a_smoke_phase_failure(
    tmp_path: Path, gateway: Gateway
) -> None:
    gateway.broken.add("broken")
    sweep, _, _ = make_sweep(
        tmp_path, [FakeRecipe("broken")], [FakeModel("m1")], gateway=gateway
    )
    sweep.run()
    entry = _entry(sweep, "broken")
    assert (entry["status"], entry["phase"], entry["failure_class"]) == (
        "deferred",
        "smoke",
        "smoke-request",
    )


def test_an_expired_gateway_key_is_not_the_recipes_fault_and_heals_with_a_new_key(
    tmp_path: Path, gateway: Gateway
) -> None:

    key_file = tmp_path / "sweep.key"
    key_file.write_text("sk-expired\n")
    gateway.key = "sk-renewed"
    sweep, _, clock = make_sweep(
        tmp_path,
        [FakeRecipe("good", ("m1",))],
        [FakeModel("m1")],
        gateway=gateway,
        http=HttpConfig(key_file=key_file),
    )
    seen: list[str] = []

    def operator(_: float) -> None:
        # Once the gateway has refused the key, the recipe carries no verdict;
        # the operator then puts a renewed key in the file.
        if gateway.refused and not seen:
            seen.append(sweep.state.recipes["vonk-forge/good"]["status"])
            key_file.write_text("sk-renewed\n")

    clock.hooks.append(operator)
    sweep.run()

    assert gateway.refused
    assert seen
    assert seen[0] not in ("failed", "deferred")
    assert _entry(sweep, "good")["status"] == "passed"
    assert not sweep.state.data["infra"]


def test_recipes_needing_more_sparks_are_skipped_not_tested(
    tmp_path: Path, gateway: Gateway
) -> None:
    big = FakeRecipe("big", node_count=4)
    sweep, fleet, _ = make_sweep(
        tmp_path, [big, FakeRecipe("ok")], [FakeModel("m1")], gateway=gateway
    )
    sweep.run()
    assert _entry(sweep, "big")["status"] == "skipped"
    assert "needs 4 Sparks" in _entry(sweep, "big")["reason"]
    assert not any(
        "big" in " ".join(c) for _, c in fleet.calls if c[:2] == ("recipe", "download")
    )


def test_model_level_download_failure_still_tests_siblings_independently(
    tmp_path: Path, gateway: Gateway
) -> None:
    lead = FakeRecipe(
        "lead",
        ("m1",),
        fail_download="sha256 mismatch for model-00001.safetensors",
        fail_download_code="model.digest_mismatch",
    )
    sibling = FakeRecipe("sibling", ("m1",), engine="sglang")
    other = FakeRecipe("other", ("m2",))
    sweep, fleet, _ = make_sweep(
        tmp_path,
        [lead, sibling, other],
        [FakeModel("m1"), FakeModel("m2")],
        gateway=gateway,
    )
    sweep.run()
    assert _entry(sweep, "lead")["failure_class"] == "model-integrity"
    assert _entry(sweep, "sibling")["status"] == "passed"
    assert "inherited_from" not in _entry(sweep, "sibling")
    assert _entry(sweep, "other")["status"] == "passed"
    downloads = [c[2] for _, c in fleet.calls if c[:2] == ("recipe", "download")]
    assert "vonk-forge/sibling" in downloads


def test_build_policy_failure_does_not_condemn_siblings(
    tmp_path: Path, gateway: Gateway
) -> None:
    lead = FakeRecipe("lead", ("m1",), fail_download="policy")
    sibling = FakeRecipe("sibling", ("m1",), engine="sglang")
    sweep, _, _ = make_sweep(
        tmp_path, [lead, sibling], [FakeModel("m1")], gateway=gateway
    )
    sweep.run()
    assert _entry(sweep, "lead")["failure_class"] == "build-policy"
    assert _entry(sweep, "sibling")["status"] == "passed"


def test_same_root_cause_forms_one_cluster(tmp_path: Path, gateway: Gateway) -> None:
    recipes = [
        FakeRecipe(
            "a",
            ("m1",),
            fail_load="runtime_process_exited: exit_cause=bad_arguments exception=kernel image 123 not found for device 7",
            fail_phase="start",
        ),
        FakeRecipe(
            "b",
            ("m2",),
            fail_load="runtime_process_exited: exit_cause=bad_arguments exception=kernel image 456 not found for device 9",
            fail_phase="start",
        ),
        FakeRecipe(
            "c",
            ("m3",),
            fail_load="runtime_process_exited: exit_cause=bad_arguments exception=driver mismatch",
            fail_phase="start",
        ),
    ]
    sweep, _, _ = make_sweep(
        tmp_path,
        recipes,
        [FakeModel("m1"), FakeModel("m2"), FakeModel("m3")],
        gateway=gateway,
    )
    sweep.run()
    report = json.loads((tmp_path / "report.json").read_text())
    sizes = sorted(len(c["recipes"]) for c in report["failure_clusters"])
    assert sizes == [1, 2]


def test_a_bad_checkpoint_download_pushes_its_siblings_to_the_back_but_still_tests_them(
    tmp_path: Path, gateway: Gateway
) -> None:
    lead = FakeRecipe(
        "lead",
        ("m1",),
        fail_download="invalid model: corrupt safetensors header",
        fail_download_code="model.digest_mismatch",
    )
    sibling = FakeRecipe("sibling", ("m1",), engine="sglang")
    others = [FakeRecipe(f"other{i}", (f"m{i + 2}",)) for i in range(3)]
    sweep, fleet, _ = make_sweep(
        tmp_path,
        [lead, sibling, *others],
        [FakeModel(f"m{i + 1}") for i in range(4)],
        gateway=gateway,
        sparks=("spark-a",),
    )
    sweep.run()
    order = [c[2] for p, c in fleet.calls if p == 90 and c[:2] == ("profile", "add")]
    assert order[-1] == "vonk-forge/sibling"  # siblings last
    assert sweep.state.recipes["vonk-forge/lead"]["failure_class"] == "model-integrity"
    assert (
        sweep.state.recipes["vonk-forge/sibling"]["status"] == "passed"
    )  # still tested, not condemned


def test_a_transport_unknown_download_recovers_without_recipe_blame(
    tmp_path: Path, gateway: Gateway
) -> None:
    flaky = FakeRecipe(
        "flaky",
        fail_download="connection reset by peer",
        fail_download_code="controller.transport_timeout",
    )
    sweep, fleet, clock = make_sweep(
        tmp_path, [flaky], [FakeModel("m1")], gateway=gateway
    )

    def repair(now: float) -> None:
        if now >= 1_000_000 + 200:
            fleet.recipes[flaky.key].fail_download = None

    clock.hooks.append(repair)
    assert sweep.run() == 0
    entry = _entry(sweep, "flaky")
    assert entry["status"] == "passed"
    assert not sweep.state.data["model_failures"]
    assert not [
        json.loads(line)
        for line in (tmp_path / "results.jsonl").read_text().splitlines()
        if json.loads(line)["status"] == "failed"
    ]


def test_a_controller_that_stops_answering_costs_a_pass_not_the_sweep(
    tmp_path: Path, gateway: Gateway
) -> None:
    sweep, fleet, clock = make_sweep(
        tmp_path, [FakeRecipe("a")], [FakeModel("m1")], gateway=gateway
    )
    real = fleet.runner
    outage = {"until": clock.now() + 100}

    def runner(argv, timeout):
        if clock.now() < outage["until"] and "library" in argv:
            raise VonkctlTimeout(argv, None, "vonkctl timed out")
        return real(argv, timeout)

    sweep.vk.runner = runner
    assert sweep.run() == 0
    assert _entry(sweep, "a")["status"] == "passed"
    assert any(
        "library page failed" in e["message"] for e in sweep.state.data["events"]
    )


@pytest.mark.parametrize(
    "detail",
    ["CUDA error: out of memory", "sha256 mismatch for model-00001.safetensors"],
)
def test_generic_platform_fault_never_blames_recipe_or_siblings(
    tmp_path: Path, gateway: Gateway, detail: str
) -> None:
    lead = FakeRecipe("lead", fail_download=detail)
    sibling = FakeRecipe("sibling", engine="sglang")
    sweep, fleet, clock = make_sweep(
        tmp_path, [lead, sibling], [FakeModel("m1")], gateway=gateway
    )

    def bounded(_now: float) -> None:
        assert clock.sleeps < 200, (
            "platform fault must finish this pass without a terminal loop"
        )

    clock.hooks.append(bounded)
    assert sweep.run() == 0
    entry = _entry(sweep, "lead")
    assert entry["status"] == "deferred"
    assert entry["failure_class"] == "download"
    assert detail in entry["error"]
    assert _entry(sweep, "sibling")["status"] == "passed"
    assert not sweep.state.data["model_failures"]
    assert "vonk-forge/sibling" in [
        c[2] for _, c in fleet.calls if c[:2] == ("recipe", "download")
    ]


def _vector_exit(cause: str) -> dict[str, Any]:
    vector = json.loads(RUN_EXITS.read_text())
    return next(i for i in vector["nodes"][0]["run_exits"] if i.get("cause") == cause)


def test_a_workload_that_exits_during_its_smoke_is_the_recipes_runtime_exit(
    tmp_path: Path, gateway: Gateway
) -> None:
    """The engine dies of its own exception mid-smoke (sweep 6e6e2ebc): the gateway answers 500,
    and the agent's exit report reaches the fleet view only after that failure was judged."""
    gateway.broken.add("crash")
    sweep, fleet, clock = make_sweep(
        tmp_path, [FakeRecipe("crash")], [FakeModel("m1")], gateway=gateway
    )
    crashed = _vector_exit("python_exception")
    first_request: list[float] = []

    def agent_reports(now: float) -> None:
        if gateway.requests and not first_request:
            first_request.append(now)
        if first_request and now >= first_request[0] + 30 and not fleet.run_exits:
            for run in fleet.runs:
                for node in run["node_ids"]:
                    fleet.run_exits[node] = [{**crashed, "run_id": run["run_id"]}]

    clock.hooks.append(agent_reports)
    sweep.run()
    entry = _entry(sweep, "crash")
    assert (entry["status"], entry["code"]) == (
        "failed",
        QualificationCauseCode.RUNTIME_EXIT,
    )
    assert entry["evidence"]["exit_cause"] == "python_exception"
    assert entry["evidence"]["failure_class"] == "smoke-request"


def test_an_exit_the_run_recovered_from_before_serving_is_not_its_smokes(
    tmp_path: Path, gateway: Gateway
) -> None:
    """A rank crashed during the load and was recovered under the same run id: a later 5xx
    from the live workload keeps its class."""
    gateway.broken.add("crash")
    sweep, fleet, clock = make_sweep(
        tmp_path, [FakeRecipe("crash")], [FakeModel("m1")], gateway=gateway
    )
    crashed = _vector_exit("python_exception")

    def crashed_during_load(_now: float) -> None:
        for run in fleet.runs:
            for node in run["node_ids"]:
                fleet.run_exits.setdefault(node, [{**crashed, "run_id": run["run_id"]}])

    clock.hooks.append(crashed_during_load)
    sweep.run()
    entry = _entry(sweep, "crash")
    assert (entry["status"], entry["failure_class"]) == ("deferred", "smoke-request")


def test_a_rank_killed_from_outside_decides_over_another_ranks_engine_exit() -> None:
    """The memory guard killed one rank; the other then died of its own exception."""
    guard = RunExit.model_validate(_vector_exit("host_memory_exhausted"))
    engine = RunExit.model_validate(_vector_exit("python_exception"))
    assert guard.trigger == "swap_nearly_full_and_filling"
    assert guard.killed_from_outside
    request = policy.classify("smoke", "", "HTTP 500", "smoke-request")
    failure = workload_exit.smoke_exit_failure(request, [engine, guard])
    assert failure is not None
    assert failure.klass == SweepFailureClass.PLATFORM_EXIT


def test_run_exits_read_as_typed_facts_and_an_unknown_cause_as_none() -> None:
    fleet = parse_fleet(json.loads(RUN_EXITS.read_text()), 0)
    assert [(item.cause, item.killed_from_outside) for item in fleet.exits] == [
        (WorkloadExitCause.PYTHON_EXCEPTION, False),
        (WorkloadExitCause.HOST_MEMORY_EXHAUSTED, True),
    ]


def test_a_failed_attempt_row_carries_no_timings_from_an_earlier_pass(
    tmp_path: Path, gateway: Gateway
) -> None:
    bad = FakeRecipe(
        "bad", fail_load="boom: exit_cause=bad_arguments", fail_phase="start"
    )
    sweep, _, _ = make_sweep(tmp_path, [bad], [FakeModel("m1")], gateway=gateway)
    sweep.state.entry(bad.key).update(timings={"load_s": 2647.5, "total_s": 3210.4})
    sweep.run()
    rows = [
        json.loads(x) for x in (tmp_path / "results.jsonl").read_text().splitlines()
    ]
    failed = [
        row
        for row in rows
        if row.get("recipe") == bad.key and row["status"] == "failed"
    ]
    assert failed
    assert all("timings" not in row for row in failed)

"""A fault trial's verdict follows its timeline; the lab script takes nothing outside its set."""

from __future__ import annotations

import subprocess
from typing import Any

import pytest

from spark_sweep import fault
from spark_sweep.fault import (
    FaultKind,
    FaultVerdict,
    LabScriptInjector,
    ManualInjector,
    Observation,
    Trial,
    TrialPhase,
)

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
    calls: list[list[str]] = []

    def runner(argv: list[str], **_: Any) -> subprocess.CompletedProcess[str]:
        calls.append(argv)
        return subprocess.CompletedProcess(argv, 0, "injected_at=1234.5\n", "")

    lab = LabScriptInjector(runner)
    assert lab.inject(FaultKind.PAUSE, "spark-b", 60, "run-1") == (1234.5, "")
    assert calls[-1][-6:] == ["sudo", "-n", fault.LAB_SCRIPT, "pause", "60", "run-1"]
    calls.clear()
    manual = ManualInjector(runner, interactive=lambda: False)
    at, why = manual.inject(FaultKind.PARTITION, "spark-b", 60, None)
    assert at is None
    assert "sudo bash /tmp/vonk-fault partition-links 60" in why
    assert not calls  # without a terminal for the password nothing runs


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

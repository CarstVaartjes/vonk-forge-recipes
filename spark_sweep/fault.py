"""Fault trials: inject a fault into a serving run and time how the platform heals it.

A trial is an explicit state machine (:class:`TrialPhase`, ``TRIAL_EDGES``, one transition
function :func:`advance`) over observations the sweep takes every pass: rank 0's
``/health`` read on its own Spark over ssh (the workload answers only on loopback and to
the NAS), whether the fleet still shows the run serving, and the outcome of the latest
short chat through the gateway. ``BASELINE`` (healthy, serving, a request answered) ->
``INJECTED`` (the injector's return is t0) -> ``RESTORED`` (t0 + the fault's seconds: the
restore timer fired) and, on the way, ``EXITED`` (rank 0 stopped answering or left the
fleet) -> ``RECOVERED`` (serving again and a request answered after the restore). A
durable deadline ends any other trial ``EXPIRED``.

The verdict is a pure function of the trial and the declared expectation: a partition of
a multi-Spark run must make rank 0 exit within ``PARTITION_EXIT_SECONDS`` (owner
2026-11-30, mp and Ray alike) and the run serve again; a pause passes when the run serves
again without an operator. A trial row is platform behaviour, never recipe evidence.

The fault itself needs root on the Spark. :class:`LabScriptInjector` calls the lab-only
``tools/lab/vonk-fault.sh`` once the owner installed it with its sudoers line;
:class:`ManualInjector` runs the same script with the owner's own sudo, in the terminal.
Either way the script schedules its own restore before it injects.
"""

from __future__ import annotations

import subprocess
import sys
from collections.abc import Callable, Sequence
from enum import StrEnum
from pathlib import Path
from typing import Protocol

from pydantic import BaseModel

#: Owner 2026-11-30: after a partition, rank 0 of an mp or Ray run exits within this.
PARTITION_EXIT_SECONDS = 30.0
#: The fault's own bound; the lab script refuses anything longer.
MAXIMUM_FAULT_SECONDS = 300
DEFAULT_FAULT_SECONDS = 180
#: Observations kept per trial (one per pass); the newest win.
OBSERVATION_LIMIT = 400
LAB_SCRIPT = "/usr/local/sbin/vonk-fault"
SCRIPT_SOURCE = Path(__file__).resolve().parents[1] / "tools/lab/vonk-fault.sh"
SSH = ("ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5")
SSH_FAILED = 255  # ssh's own exit status: the remote command never ran
HEALTHY = 200
# The owner's sudo runs the script from this copy in the login user's home.
MANUAL_COPY = "vonk-fault"


class FaultKind(StrEnum):
    PARTITION = "partition-links"  # both fabric links down on one Spark
    PAUSE = "pause"  # docker pause of one rank's container


class TrialPhase(StrEnum):
    BASELINE = "baseline"
    INJECTED = "injected"
    RESTORED = "restored"
    EXITED = "exited"
    RECOVERED = "recovered"
    EXPIRED = "expired"


TRIAL_EDGES: dict[TrialPhase, frozenset[TrialPhase]] = {
    TrialPhase.BASELINE: frozenset({TrialPhase.INJECTED}),
    TrialPhase.INJECTED: frozenset({TrialPhase.RESTORED, TrialPhase.EXITED}),
    TrialPhase.RESTORED: frozenset({TrialPhase.EXITED, TrialPhase.RECOVERED}),
    TrialPhase.EXITED: frozenset({TrialPhase.RECOVERED}),
    TrialPhase.RECOVERED: frozenset(),
    TrialPhase.EXPIRED: frozenset(),
}
TERMINAL = frozenset({TrialPhase.RECOVERED, TrialPhase.EXPIRED})


class FaultVerdict(StrEnum):
    PASSED = "passed"
    FAILED = "failed"
    UNOBSERVED = "unobserved"  # never injected: no healthy baseline, or no root


class Observation(BaseModel):
    at: float
    health: int  # rank 0's /health status; 0 when nothing answered on its port
    serving: bool  # the fleet shows the run on its Sparks, running
    request_ok: bool | None = None  # the latest chat that finished since the last pass


class Trial(BaseModel):
    """One fault on one run. Every field a restarted sweep needs is here."""

    kind: FaultKind
    seconds: int
    node: str  # the Spark the fault is injected on (ssh name)
    health_node: str  # rank 0's Spark (ssh name)
    target: str | None = None  # the paused run's id
    phase: TrialPhase = TrialPhase.BASELINE
    # Waiting for a baseline ends here (set when the trial starts); an injected
    # trial's deadline replaces it.
    deadline: float = 0.0
    load_seconds: float  # the run's learned load window: how long a restart may take
    injected_at: float | None = None
    exited_at: float | None = None
    recovered_at: float | None = None
    detail: str = ""
    observations: list[Observation] = []

    @property
    def restore_at(self) -> float | None:
        return None if self.injected_at is None else self.injected_at + self.seconds


def move(trial: Trial, to: TrialPhase, **facts: object) -> Trial:
    """The one writer of a trial's phase: an edge of ``TRIAL_EDGES``, or the deadline."""
    if to is not TrialPhase.EXPIRED and to not in TRIAL_EDGES[trial.phase]:
        raise ValueError(f"a trial cannot move from {trial.phase} to {to}")
    return trial.model_copy(update={"phase": to, **facts})


def start(trial: Trial, now: float) -> Trial:
    """The trial becomes the current one: its baseline may take one load window."""
    if trial.deadline:
        return trial
    return trial.model_copy(update={"deadline": now + trial.load_seconds})


def overdue(trial: Trial, now: float) -> Trial:
    """The trial past its deadline ends ``EXPIRED``, observed or not."""
    if trial.phase in TERMINAL or not trial.deadline or now < trial.deadline:
        return trial
    return move(trial, TrialPhase.EXPIRED)


def healthy(observation: Observation) -> bool:
    return observation.health == HEALTHY and observation.serving


def injected(trial: Trial, at: float) -> Trial:
    """The injector returned at ``at`` (t0): the trial runs to t0 + seconds + a reload."""
    return move(
        trial,
        TrialPhase.INJECTED,
        injected_at=at,
        deadline=at + trial.seconds + trial.load_seconds,
    )


def advance(trial: Trial, observation: Observation) -> Trial:
    """The trial after one more observation (the transition function)."""
    trial = trial.model_copy(
        update={"observations": [*trial.observations, observation][-OBSERVATION_LIMIT:]}
    )
    now = observation.at
    trial = overdue(trial, now)
    if trial.phase in TERMINAL:
        return trial
    if trial.phase is TrialPhase.BASELINE:
        return trial  # the sweep injects once :func:`ready` holds
    if (
        trial.phase in (TrialPhase.INJECTED, TrialPhase.RESTORED)
        and observation.health != HEALTHY
    ):
        # Rank 0 stopped answering on its own Spark: it exited (or is restarting).
        return move(trial, TrialPhase.EXITED, exited_at=now)
    restored = trial.restore_at is not None and now >= trial.restore_at
    if trial.phase is TrialPhase.INJECTED and restored:
        trial = move(trial, TrialPhase.RESTORED)
    if (
        trial.phase in (TrialPhase.RESTORED, TrialPhase.EXITED)
        and restored
        and healthy(observation)
        and observation.request_ok
    ):
        return move(trial, TrialPhase.RECOVERED, recovered_at=now)
    return trial


def ready(trial: Trial) -> bool:
    """A baseline to inject on: the latest observation is healthy and a request answered.

    A trial whose injection was refused (``detail``) is not tried again: it ends at its
    deadline, unobserved, with the reason in its row.
    """
    last = trial.observations[-1] if trial.observations else None
    return (
        trial.phase is TrialPhase.BASELINE
        and not trial.detail
        and last is not None
        and healthy(last)
        and last.request_ok is True
    )


def verdict(trial: Trial) -> FaultVerdict:
    """Pass or fail by the declared expectation of the fault."""
    if trial.injected_at is None:
        return FaultVerdict.UNOBSERVED
    if trial.phase is not TrialPhase.RECOVERED:
        return FaultVerdict.FAILED
    if trial.kind is FaultKind.PARTITION:
        exited = trial.exited_at is not None and (
            trial.exited_at - trial.injected_at <= PARTITION_EXIT_SECONDS
        )
        return FaultVerdict.PASSED if exited else FaultVerdict.FAILED
    return FaultVerdict.PASSED


def summary(trial: Trial) -> dict[str, object]:
    """The trial's row fields: the timeline relative to t0, the verdict's inputs."""

    def since(at: float | None) -> float | None:
        if at is None or trial.injected_at is None:
            return None
        return round(at - trial.injected_at, 1)

    answered = [o.request_ok for o in trial.observations if o.request_ok is not None]
    return {
        "kind": trial.kind,
        "seconds": trial.seconds,
        "node": trial.node,
        "phase": trial.phase,
        "exit_after_s": since(trial.exited_at),
        "serving_after_s": since(trial.recovered_at),
        "expected_exit_within_s": PARTITION_EXIT_SECONDS
        if trial.kind is FaultKind.PARTITION
        else None,
        "requests": {
            "ok": sum(1 for ok in answered if ok),
            "failed": sum(1 for ok in answered if not ok),
        },
        "detail": trial.detail or None,
    }


class FaultHold(BaseModel):
    """A faulting lane's durable state, kept in its slot (``slot["fault"]``)."""

    trials: list[Trial]
    current: int = 0
    api_base: str | None = None
    # Rank 0's interface: its port and health path, read on its Spark.
    port: int | None = None
    health_path: str | None = None
    backend: str | None = None  # topology.parallelism.backend, for the row


# --------------------------------------------------------------------- the Spark side

Runner = Callable[..., subprocess.CompletedProcess[str]]


def script_arguments(kind: FaultKind, seconds: int, target: str | None) -> list[str]:
    return [kind.value, str(seconds), *([target] if target else [])]


class Injector(Protocol):
    def inject(
        self, kind: FaultKind, node: str, seconds: int, target: str | None
    ) -> str | None:
        """Inject with its restore scheduled first; None when injected, else why not.

        t0 is the sweep's own clock when this returns, so the trial's timeline never
        mixes in the Spark's clock.
        """
        ...


class LabScriptInjector:
    """The owner-installed lab script, through its sudoers line (``sudo -n``)."""

    def __init__(self, runner: Runner = subprocess.run) -> None:
        self.runner = runner

    def available(self, node: str) -> bool:
        probe = self.runner(
            [*SSH, node, "sudo", "-n", "-l", LAB_SCRIPT],
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
        return probe.returncode == 0

    def inject(
        self, kind: FaultKind, node: str, seconds: int, target: str | None
    ) -> str | None:
        try:
            done = self.runner(
                [
                    *SSH,
                    node,
                    "sudo",
                    "-n",
                    LAB_SCRIPT,
                    *script_arguments(kind, seconds, target),
                ],
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
            )
        except (OSError, subprocess.SubprocessError) as error:
            return f"the lab script did not answer: {type(error).__name__}"
        if done.returncode != 0:
            return (done.stderr or done.stdout).strip()[-300:] or "refused"
        return None


class ManualInjector:
    """The owner's own sudo, typed in this terminal: the same script, copied for the run.

    It prints the exact commands, then runs them attached to the terminal so ``sudo``
    asks for the password. Without a terminal it injects nothing and says what to run.
    """

    def __init__(
        self,
        runner: Runner = subprocess.run,
        interactive: Callable[[], bool] = sys.stdin.isatty,
        script: Path = SCRIPT_SOURCE,
    ) -> None:
        self.runner = runner
        self.interactive = interactive
        self.script = script

    def commands(
        self, kind: FaultKind, node: str, seconds: int, target: str | None
    ) -> list[list[str]]:
        """Copy into the login user's home (never a world-writable directory), run it."""
        return [
            ["scp", "-q", str(self.script), f"{node}:{MANUAL_COPY}"],
            [
                "ssh",
                "-t",
                node,
                "sudo",
                "bash",
                f"~/{MANUAL_COPY}",
                *script_arguments(kind, seconds, target),
            ],
        ]

    def inject(
        self, kind: FaultKind, node: str, seconds: int, target: str | None
    ) -> str | None:
        commands = self.commands(kind, node, seconds, target)
        shown = " && ".join(" ".join(command) for command in commands)
        if not self.interactive():
            return f"no terminal for the owner's sudo: run the fault from a terminal ({shown})"
        print(
            f"\nfault {kind} on {node} for {seconds}s, with your sudo:\n  {shown}\n",
            flush=True,
        )
        for command in commands:
            try:
                done = self.runner(command, check=False, timeout=MAXIMUM_FAULT_SECONDS)
            except (OSError, subprocess.SubprocessError) as error:
                return f"{command[0]} did not finish: {type(error).__name__}"
            if done.returncode != 0:
                return f"{command[0]} did not succeed"
        return None


def choose_injector(node: str, runner: Runner = subprocess.run) -> Injector:
    """The lab script when the owner installed it on ``node``, else the owner's own sudo."""
    lab = LabScriptInjector(runner)
    try:
        return lab if lab.available(node) else ManualInjector(runner)
    except (OSError, subprocess.SubprocessError):
        return ManualInjector(runner)


def read_health(
    node: str, port: int, path: str, runner: Runner = subprocess.run
) -> int | None:
    """Rank 0's ``/health`` status, read on its own Spark (0: nothing answered).

    None when the Spark itself could not be read (ssh failed): nothing is judged on it.
    """
    try:
        done = runner(
            [
                *SSH,
                node,
                "curl",
                "-s",
                "-o",
                "/dev/null",
                "-m",
                "3",
                "-w",
                "%{http_code}",
                f"http://127.0.0.1:{port}{path}",
            ],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    code = done.stdout.strip()
    if done.returncode == SSH_FAILED or not code.isdigit():
        return None
    return int(code)


def plan(
    kinds: Sequence[FaultKind],
    seconds: int,
    *,
    node_count: int,
    inject_on: str,
    health_node: str,
    target: str | None,
    load_seconds: float,
) -> list[Trial]:
    """The window's trials for one run; a partition needs a second Spark to cut off."""
    return [
        Trial(
            kind=kind,
            seconds=seconds,
            node=inject_on,
            health_node=health_node,
            target=target if kind is FaultKind.PAUSE else None,
            load_seconds=load_seconds,
        )
        for kind in kinds
        if kind is not FaultKind.PARTITION or node_count > 1
    ]

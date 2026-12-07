"""Whose a failed start or smoke request is, decided by what the workload did.

One state machine for every start and smoke failure: ``ExitVerdict`` (the states),
``EXIT_EDGES`` (the moves) and ``exit_verdict`` (the one transition). A failure whose workload
the agent reported exited takes that exit's facts: an engine-side cause is the recipe's
``runtime_exit`` (``runtime_oom`` for its own memory), any other or unreadable cause is the
platform's ``platform-exit`` (three identical ones on one identity end it,
``Sweep._bound_identical_exit``). A smoke request that got no answer waits a bounded time for
the agent's word, which arrives after the request failed (it reports every 10 s); without one
the failure keeps its class.

The facts come from the Controller only: a start failure's assignment reason, or the
``vonkctl fleet loginfo --source runtime`` entries the Controller keeps for a rank whose
workload exited after its start (``preflight: exit_cause=...``). Workload output never is a
fact, even when it reads ``exit_cause=...``.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from pydantic import ValidationError

from vonk_forge_contracts import QualificationCauseCode

from .policy import Failure, classify
from .sweep_contract import (
    RuntimeLog,
    SweepFailureClass,
    WorkloadExitCause,
    WorkloadExitFacts,
    WorkloadFailureCode,
    WorkloadMemoryTrigger,
)
from .verdict import SMOKE_BUSY, SMOKE_TIMEOUT

#: A smoke request that got no answer: the engine behind the gateway may have died.
SMOKE_TRANSPORT_CLASSES = frozenset({"smoke-request", SMOKE_BUSY, SMOKE_TIMEOUT})
#: The causes that are the engine's own doing.
ENGINE_EXIT_CAUSES = frozenset(
    {
        WorkloadExitCause.BAD_ARGUMENTS,
        WorkloadExitCause.PYTHON_EXCEPTION,
        WorkloadExitCause.MISSING_FILE,
        WorkloadExitCause.UNSUPPORTED_GPU_ARCH,
        WorkloadExitCause.IMAGE_ARCH_MISMATCH,
    }
)
_FACT = re.compile(r"(?:^|\s)(exit_cause|trigger)=([a-z_]+)(?=\s|$)")
_LOG_FACT = re.compile(r"preflight: (exit_cause|trigger)=([a-z_]+)")


@dataclass(frozen=True)
class WorkloadExit:
    """The agent reported the workload process exited; ``facts`` is None when unreadable."""

    facts: WorkloadExitFacts | None

    @property
    def recipe_code(self) -> QualificationCauseCode | None:
        facts = self.facts
        if facts is None:
            return None
        if facts.exit_cause in ENGINE_EXIT_CAUSES:
            return QualificationCauseCode.RUNTIME_EXIT
        if facts.exit_cause == WorkloadExitCause.OOM_KILLED or (
            facts.exit_cause == WorkloadExitCause.HOST_MEMORY_EXHAUSTED
            and facts.trigger == WorkloadMemoryTrigger.NVIDIA_ALLOCATION_FAILURE
        ):
            return QualificationCauseCode.RUNTIME_OOM
        return None


def _exit(facts: list[tuple[str, str]]) -> WorkloadExit:
    try:
        if len({name for name, _ in facts}) != len(facts):
            raise ValueError("ambiguous exit facts")
        return WorkloadExit(WorkloadExitFacts.model_validate(dict(facts)))
    except (ValidationError, ValueError):
        return WorkloadExit(None)


def exit_from_reason(detail: str) -> WorkloadExit | None:
    """A start failure's reason: its leading exit facts, never the exception text after them."""
    facts_text = detail.split(" exception=", 1)[0]
    facts = _FACT.findall(facts_text)
    if not facts and WorkloadFailureCode.RUNTIME_PROCESS_EXITED not in facts_text:
        return None
    return _exit(facts)


def exit_from_log(document: Any, run_id: str) -> WorkloadExit | None:
    """The run's exit in one Spark's runtime log: whole ``preflight:`` lines only.

    Every entry the Controller narrates for a run id is that rank's workload exit; stderr and
    stdout lines are the workload's own words and never a fact.
    """
    try:
        log = RuntimeLog.model_validate(document)
    except ValidationError:
        return None
    lines = [entry.message for entry in log.entries if entry.evidence_id == run_id]
    if not lines:
        return None
    return _exit([(m[1], m[2]) for line in lines if (m := _LOG_FACT.fullmatch(line))])


class ExitVerdict(StrEnum):
    #: A request got no answer; the agent's word on the workload may still come.
    OBSERVING = "observing"
    #: The workload exited of the engine's own cause: the recipe's verdict.
    RECIPE_EXIT = "recipe-exit"
    #: The workload exited of another or an unreadable cause: the platform's.
    PLATFORM_EXIT = "platform-exit"
    #: No exit was reported: the failure keeps its own class.
    AS_SEEN = "as-seen"


#: The edges: every failure starts OBSERVING; the other states are its outcome.
EXIT_EDGES: dict[ExitVerdict, frozenset[ExitVerdict]] = {
    ExitVerdict.OBSERVING: frozenset(ExitVerdict),
    ExitVerdict.RECIPE_EXIT: frozenset(),
    ExitVerdict.PLATFORM_EXIT: frozenset(),
    ExitVerdict.AS_SEEN: frozenset(),
}


def exit_verdict(
    failure: Failure, exits: Iterable[WorkloadExit], *, observing: bool
) -> tuple[ExitVerdict, Failure]:
    """The one transition from OBSERVING: what a failure is, given the exits reported for it.

    Ranks that disagree: an engine-side cause on any rank is the verdict (one rank's crash takes
    the others down with it). ``observing``: the window for the agent's word is still open.
    """
    ordered = sorted(exits, key=lambda item: item.recipe_code is None)
    if ordered:
        exited = ordered[0]
        # ``classify`` names the new code itself; the one the failure had stays as failure_code.
        evidence: Mapping[str, Any] = {
            **{k: v for k, v in failure.evidence.items() if k != "code"},
            "failure_class": failure.klass,
            "failure_code": failure.code,
        }
        if exited.facts is not None:
            evidence = {
                **evidence,
                "exit_cause": str(exited.facts.exit_cause),
                "exit_trigger": str(exited.facts.trigger)
                if exited.facts.trigger
                else None,
            }
        code = exited.recipe_code
        state = ExitVerdict.RECIPE_EXIT if code else ExitVerdict.PLATFORM_EXIT
        outcome = classify(
            failure.phase,
            code or failure.code,
            failure.detail,
            klass="" if code else SweepFailureClass.PLATFORM_EXIT,
            evidence=evidence,
        )
    elif observing and failure.klass in SMOKE_TRANSPORT_CLASSES:
        state, outcome = ExitVerdict.OBSERVING, failure
    else:
        state, outcome = ExitVerdict.AS_SEEN, failure
    assert state in EXIT_EDGES[ExitVerdict.OBSERVING]
    return state, outcome


def classify_application_failure(
    phase: str, code: str, detail: str, *, evidence: Mapping[str, Any] | None = None
) -> Failure:
    """A failed application: its exit facts are read only at the workload start boundary.

    Assignment reasons carry the helper's token summary, not a recipe code. Explicit
    infrastructure codes and installation/admission failures stay platform-owned.
    """
    failure = classify(phase, code, detail, evidence=evidence)
    if phase not in {"start", "readiness"} or code not in WorkloadFailureCode:
        return failure
    exited = exit_from_reason(detail)
    return exit_verdict(failure, [exited] if exited else [], observing=False)[1]

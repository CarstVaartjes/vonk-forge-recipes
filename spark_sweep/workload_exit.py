"""Whose a failed start or smoke request is, decided by what its workload did.

One rule for both boundaries (``exit_failure``): a workload that exited of its engine's own
cause is the recipe's ``runtime_exit`` (``runtime_oom`` for its own memory); any other exit is
the platform's ``platform-exit``, and three identical ones on one identity end it
(``Sweep._bound_identical_exit``).

The facts are the Controller's typed ones only: a start failure's assignment reason, or the
fleet view's ``nodes[].run_exits`` for a workload that exited after its start
(``smoke_exit_failure``). Workload output never is a fact, even when it reads ``exit_cause=``.

An exit on a Spark whose memory is fragmented keeps its class, code and cause; when fragmented
memory can cause it, its evidence says so (``beside_fragmentation``) and the run is repeated
before its verdict counts (``verdict.disposition``).
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import replace
from typing import Any

from pydantic import ValidationError

from vonk_forge_contracts import QualificationCauseCode

from .catalog import Spark
from .policy import Failure, classify
from .sweep_contract import (
    RunExit,
    SweepFailureClass,
    WorkloadExitCause,
    WorkloadExitFacts,
    WorkloadFailureCode,
    WorkloadMemoryTrigger,
)
from .verdict import (
    ENGINE_ERROR,
    JOB_FAILED,
    MEMORY_FRAGMENTED,
    SMOKE_ASSERTION,
    SMOKE_BUSY,
    SMOKE_TIMEOUT,
)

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
# Triggers where the recipe's own memory use exhausted the host.
_RECIPE_MEMORY_TRIGGERS = frozenset(
    {
        WorkloadMemoryTrigger.NVIDIA_ALLOCATION_FAILURE,
        WorkloadMemoryTrigger.MEMORY_STALL,
    }
)
#: Causes fragmented memory cannot produce: the exit is its verdict at once on any Spark.
DETERMINISTIC_EXIT_CAUSES = frozenset(
    {
        WorkloadExitCause.BAD_ARGUMENTS,
        WorkloadExitCause.MISSING_FILE,
        WorkloadExitCause.UNSUPPORTED_GPU_ARCH,
        WorkloadExitCause.IMAGE_ARCH_MISMATCH,
    }
)
_FACT = re.compile(r"(?:^|\s)(exit_cause|trigger)=([a-z_]+)(?=\s|$)")


def recipe_code(facts: WorkloadExitFacts | None) -> QualificationCauseCode | None:
    """The recipe's code for an exit of its own doing; None for any other exit."""
    if facts is None:
        return None
    if facts.exit_cause in ENGINE_EXIT_CAUSES:
        return QualificationCauseCode.RUNTIME_EXIT
    if facts.exit_cause == WorkloadExitCause.OOM_KILLED or (
        facts.exit_cause == WorkloadExitCause.HOST_MEMORY_EXHAUSTED
        and facts.trigger in _RECIPE_MEMORY_TRIGGERS
    ):
        return QualificationCauseCode.RUNTIME_OOM
    return None


def fragmentable(failure: Failure) -> bool:
    """A workload's end fragmented memory can cause: a failed job, or typed exit facts
    (``exit_failure``) whose cause is not deterministic."""
    cause = failure.evidence.get("exit_cause")
    if cause is None:
        return failure.klass == JOB_FAILED
    # A kernel kill of the engine is the recipe's own, whatever the host shows.
    return (
        cause != WorkloadExitCause.OOM_KILLED and cause not in DETERMINISTIC_EXIT_CAUSES
    )


def beside_fragmentation(failure: Failure, sparks: Iterable[Spark]) -> Failure:
    """The failure, its evidence noting a run's Spark with fragmented memory that can cause it."""
    if fragmentable(failure) and any(spark.memory_fragmented for spark in sparks):
        return replace(failure, evidence={**failure.evidence, MEMORY_FRAGMENTED: True})
    return failure


def _reclassified(failure: Failure) -> dict[str, Any]:
    """Its evidence for a new class and code: the first class and code it had are kept."""
    return {
        "failure_class": failure.klass,
        "failure_code": failure.code,
        **{k: v for k, v in failure.evidence.items() if k != "code"},
    }


def exit_failure(
    phase: str,
    code: str,
    detail: str,
    facts: WorkloadExitFacts | None,
    evidence: Mapping[str, Any],
) -> Failure:
    """A failure whose workload exited: the recipe's or the platform's, by the exit's cause."""
    recipe = recipe_code(facts)
    if facts is not None:
        evidence = {
            **evidence,
            "exit_cause": str(facts.exit_cause),
            "exit_trigger": str(facts.trigger) if facts.trigger else None,
        }
    return classify(
        phase,
        recipe or code,
        detail,
        klass="" if recipe else SweepFailureClass.PLATFORM_EXIT,
        evidence=evidence,
    )


def unanswered(failure: Failure) -> bool:
    """A smoke request the engine did not answer: no reply, or a stream its death cut short."""
    return failure.klass in SMOKE_TRANSPORT_CLASSES or (
        failure.klass == SMOKE_ASSERTION
        and failure.evidence.get("assertion") == ENGINE_ERROR
    )


def smoke_exit_failure(failure: Failure, exits: Iterable[RunExit]) -> Failure | None:
    """A smoke request that got no answer, given its run's reported rank exits.

    None when the request got an answer or no rank's exit is known: the failure keeps its class.
    Ranks that disagree: an exit killed from outside decided the run (the Controller's
    ``decisive_first``), then an engine-side cause on any rank (one rank's crash takes the
    others down with it).
    """
    ordered = sorted(
        exits,
        key=lambda item: (
            not item.killed_from_outside,
            recipe_code(item.facts) is None,
        ),
    )
    if not unanswered(failure) or not ordered:
        return None
    # ``classify`` names the new code itself; the one the failure had stays as failure_code.
    return exit_failure(
        failure.phase,
        failure.code,
        failure.detail,
        ordered[0].facts,
        _reclassified(failure),
    )


def _reason_facts(found: list[tuple[str, str]]) -> WorkloadExitFacts | None:
    try:
        if len({name for name, _ in found}) != len(found):
            raise ValueError("ambiguous exit facts")
        return WorkloadExitFacts.model_validate(dict(found))
    except (ValidationError, ValueError):
        return None


def classify_application_failure(
    phase: str, code: str, detail: str, *, evidence: Mapping[str, Any] | None = None
) -> Failure:
    """A failed application: its exit facts are read only at the workload start boundary.

    Assignment reasons carry the helper's token summary, not a recipe code; exception text
    after it can itself contain ``exit_cause=...`` and is never a fact. Explicit
    infrastructure codes and installation/admission failures stay platform-owned.
    """
    if phase not in {"start", "readiness"} or code not in WorkloadFailureCode:
        return classify(phase, code, detail, evidence=evidence)
    facts_text = detail.split(" exception=", 1)[0]
    found = _FACT.findall(facts_text)
    if not found and WorkloadFailureCode.RUNTIME_PROCESS_EXITED not in facts_text:
        return classify(phase, code, detail, evidence=evidence)
    return exit_failure(
        phase,
        code,
        detail,
        _reason_facts(found),
        {**(evidence or {}), "controller_code": code},
    )

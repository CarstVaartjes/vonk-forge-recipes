"""The sweep's side of the repository evidence: history, state adoption and scheduling."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Collection, Iterable, Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from recipe_tooling.qualification import documents
from recipe_tooling.qualification.evidence_store import (
    catalog_recipe_keys,
    merge_evidence,
    read_evidence,
    write_evidence,
)
from recipe_tooling.qualification.identity import execution_key
from recipe_tooling.qualification.status import (
    QualificationEvidenceStep,
    QualificationSourceFailureClass,
    derive_status,
    published_status,
)
from vonk_forge_contracts import (
    QualificationBlame,
    QualificationCauseCode,
    QualificationDerivationInput,
    QualificationEvidenceRecord,
    QualificationIdentity,
    QualificationMeasuredRoleMemory,
    QualificationOutcome,
    QualificationPlatform,
    QualificationQualityNote,
    QualificationRuntimeImage,
    QualificationStatus,
    QualificationStatusView,
    QualificationSummary,
    QualificationTopology,
    QuickProbeResult,
    RecipeQualificationEvidence,
)
from vonk_forge_contracts.qualification_status import (
    QUALIFICATION_SUMMARIES,
)

from .catalog import Recipe, never_measured
from .identity import current_identity
from .lifecycle import RecipeStatus
from .smoke import STRUCTURED_OUTPUT_CASE
from .verdict import Blame
from .verdict import blame as sweep_blame


class HistoricalIdentity(BaseModel):
    content_sha256: str
    source_bundle_sha256: str | None = None
    runtime_image: QualificationRuntimeImage | None = None
    model_digests: tuple[str, ...] | None = None


class HistoricalQualityCheck(BaseModel):
    ok: bool
    # The sweep's own case id (never model output): it names which note a miss is.
    case: str


class HistoricalSmokeResult(BaseModel):
    quality: tuple[HistoricalQualityCheck, ...] = ()


class HistoricalResult(BaseModel):
    """Input projection only. Infrastructure fields are counted, never copied."""

    recipe: str
    status: RecipeStatus
    recorded_at: datetime
    content_sha256: str
    recipe_revision_id: str | None = None
    # The revision the review bound to the run; absent in older rows.
    ran_revision: str | None = None
    verdict_identity: HistoricalIdentity | None = None
    model_digests: tuple[str, ...] | None = None
    controller_release: str | None = None
    controller_version: str | None = None
    node_count: int | None = Field(default=None, ge=1)
    node_ids: tuple[str, ...] = ()
    quality: tuple[HistoricalQualityCheck, ...] = ()
    result: HistoricalSmokeResult = Field(default_factory=HistoricalSmokeResult)
    failure_class: str | None = None
    code: str | None = None
    # What a pass measured, as evidence rows keyed (content_sha256, role).
    measured_memory: tuple[QualificationMeasuredRoleMemory, ...] = ()


def quality_notes(
    checks: Iterable[HistoricalQualityCheck],
) -> tuple[QualificationQualityNote, ...]:
    """The published notes for the quality checks a run missed, in the enum's order.

    A structured-output miss says the route's capability fact is wrong; every other
    miss is the model's answer differing from the expected one.
    """
    found = {
        QualificationQualityNote.STRUCTURED_OUTPUT_NOT_HONOURED
        if check.case == STRUCTURED_OUTPUT_CASE
        else QualificationQualityNote.ANSWER_VARIANCE
        for check in checks
        if not check.ok
    }
    return tuple(note for note in QualificationQualityNote if note in found)


class HistoricalSoak(BaseModel):
    """A soak row's projection: what it measured, keyed (content, role); nothing else."""

    recipe: str
    measured_memory: tuple[QualificationMeasuredRoleMemory, ...] = ()


class HistoricalQuickProbe(BaseModel):
    """A quick probe row's projection: its result, keyed (content, suite); nothing else."""

    recipe: str
    quick_probe: QuickProbeResult | None = None


def history_evidence(value: Mapping[str, Any]) -> RecipeQualificationEvidence | None:
    """One history row as evidence: its verdict record and, for a pass, its measurements.

    A soak row adds measurements only and a quick probe row its result only: neither
    carries a record, so neither can change a status. A probe that measured no lane
    stays in the results log only: it never replaces earlier figures of its key.
    """
    if value.get("step") == QualificationEvidenceStep.QUICK_PROBE:
        probe = HistoricalQuickProbe.model_validate(value)
        if probe.quick_probe is None or not probe.quick_probe.measured:
            return None
        return RecipeQualificationEvidence(
            recipe_key=probe.recipe, quick_probe=(probe.quick_probe,)
        )
    if value.get("step") == QualificationEvidenceStep.SOAK:
        soak = HistoricalSoak.model_validate(value)
        if not soak.measured_memory:
            return None
        return RecipeQualificationEvidence(
            recipe_key=soak.recipe,
            measured_memory=tuple(sorted(soak.measured_memory, key=lambda m: m.key)),
        )
    record = from_history(value)
    if record is None:
        return None
    row = HistoricalResult.model_validate(value)
    return RecipeQualificationEvidence(
        recipe_key=row.recipe,
        records=(record,),
        measured_memory=tuple(sorted(row.measured_memory, key=lambda m: m.key))
        if record.outcome == QualificationOutcome.PASSED
        else (),
    )


def serving_rows(
    root: Path, evidence: RecipeQualificationEvidence, jobs: dict[str, bool]
) -> RecipeQualificationEvidence:
    """The evidence a log or state may add to the repo: a job recipe carries no measured rows.

    ``jobs`` memoizes the decision per recipe for one pass over many rows.
    """
    if not evidence.measured_memory:
        return evidence
    key = evidence.recipe_key
    if key not in jobs:
        slug = key.partition("/")[2]
        jobs[key] = (root / "recipes" / f"{slug}.json").is_file() and never_measured(
            documents.recipe(slug, root)
        )
    return (
        evidence.model_copy(update={"measured_memory": ()}) if jobs[key] else evidence
    )


def from_history(value: Mapping[str, Any]) -> QualificationEvidenceRecord | None:
    """Convert only actual verdicts; never copy free-form source strings to public data.

    Missing historical identity/context stays missing. In particular an image
    cannot be inferred from today's library or from the recipe's base image.
    """
    if value.get("step") != QualificationEvidenceStep.SMOKE:
        return None  # a cleanup/stop receipt is never hardware qualification
    if value.get("status") not in (
        RecipeStatus.PASSED,
        RecipeStatus.FAILED,
        RecipeStatus.DEFERRED,
    ):
        return None
    row = HistoricalResult.model_validate(value)
    if row.ran_revision and row.ran_revision != row.recipe_revision_id:
        return None  # the run executed other bytes than the identity this row names
    recorded = row.verdict_identity
    models = recorded.model_digests if recorded else row.model_digests
    identity = QualificationIdentity(
        content_sha256=recorded.content_sha256 if recorded else row.content_sha256,
        runtime_image=recorded.runtime_image if recorded else None,
        source_bundle_sha256=recorded.source_bundle_sha256 if recorded else None,
        model_digests=tuple(sorted(set(models or ()))),
        models_resolved=models is not None,
        required_sparks=row.node_count or len(row.node_ids) or None,
    )

    passed = row.status == RecipeStatus.PASSED
    blame = (
        None
        if passed
        else (
            QualificationBlame.RECIPE
            if row.status == RecipeStatus.FAILED
            and sweep_blame(row.failure_class or "", row.code) is Blame.RECIPE
            else QualificationBlame.PLATFORM
        )
    )
    causes = {
        None: (QualificationCauseCode.HARDWARE_PASS, QualificationSummary.PASSED),
        QualificationBlame.RECIPE: (
            QualificationCauseCode.RECIPE_FAILURE,
            QualificationSummary.RECIPE_FAILED,
        ),
        QualificationBlame.PLATFORM: (
            QualificationCauseCode.PLATFORM_FAILURE,
            QualificationSummary.PLATFORM_FAILED,
        ),
    }
    code, summary = causes[blame]
    if blame == QualificationBlame.RECIPE:
        try:
            candidate = QualificationCauseCode(row.code)
        except ValueError:
            fallback: dict[str, QualificationCauseCode] = {
                QualificationSourceFailureClass.SERVING_ASSERTION: QualificationCauseCode.SERVING_ASSERTION,
                QualificationSourceFailureClass.JOB_FAILED: QualificationCauseCode.JOB_FAILURE,
                QualificationSourceFailureClass.RECIPE_DATA: QualificationCauseCode.INVALID_DEFINITION,
            }
            candidate = fallback.get(
                row.failure_class or "", QualificationCauseCode.RECIPE_FAILURE
            )
        if candidate not in (
            QualificationCauseCode.HARDWARE_PASS,
            QualificationCauseCode.PLATFORM_FAILURE,
        ):
            code, summary = candidate, QUALIFICATION_SUMMARIES[candidate]
    # The digest links to source bytes without publishing an internal location/id.
    reference = hashlib.sha256(
        json.dumps(dict(value), sort_keys=True, default=str).encode()
    ).hexdigest()
    return QualificationEvidenceRecord(
        identity=identity,
        outcome=QualificationOutcome.PASSED if passed else QualificationOutcome.FAILED,
        blame=blame,
        cause_code=code,
        cause_summary=summary,
        tested_at=row.recorded_at,
        platform=QualificationPlatform(
            controller_source_sha=row.controller_release,
            controller_version=row.controller_version,
            spark_count=identity.required_sparks,
            topology=(
                QualificationTopology.SINGLE
                if identity.required_sparks == 1
                else QualificationTopology.MULTI
                if identity.required_sparks is not None
                else None
            ),
        ),
        evidence_refs=(reference,),
        quality_notes=quality_notes((*row.quality, *row.result.quality)),
    )


def adopt_state_evidence(
    data: Mapping[str, Any],
) -> dict[str, RecipeQualificationEvidence]:
    """One load-time adoption of saved verdicts; never bind them to today's catalog.

    Sparse requeue snapshots retain unknown provenance. The saved completion time
    (or, if absent, the state's observation time) orders them; this is not a new
    hardware measurement. Subsequent loads consume only the adopted evidence.
    """
    adopted: dict[str, RecipeQualificationEvidence] = {}
    for key, value in data.get("qualification_inputs", {}).items():
        try:
            adopted[key] = QualificationDerivationInput.model_validate(value).evidence
        except ValueError:
            continue  # an older shape cannot certify a recipe; the loop below still adopts its verdict
    for key, entry in data.get("recipes", {}).items():
        for saved in (entry.get("previous", {}), entry):
            if saved.get("status") not in (
                RecipeStatus.PASSED,
                RecipeStatus.FAILED,
                RecipeStatus.DEFERRED,
            ):
                continue
            # A sparse previous snapshot predates the current result. Never give
            # it the state's newer timestamp and thereby override a later failure.
            timestamp = saved.get("finished_at") or (
                data.get("updated_at", 0) if saved is entry else 0
            )
            try:
                record = from_history(
                    {
                        **saved,
                        "recipe": key,
                        "step": QualificationEvidenceStep.SMOKE,
                        "recorded_at": datetime.fromtimestamp(
                            timestamp, UTC
                        ).isoformat(),
                    }
                )
            except (ValueError, TypeError, OverflowError):
                continue  # unusable provenance cannot certify a recipe
            if record is not None:
                evidence = RecipeQualificationEvidence(
                    recipe_key=key, records=(record,)
                )
                adopted[key] = merge_evidence(
                    adopted.get(key, RecipeQualificationEvidence(recipe_key=key)),
                    evidence,
                )
    return adopted


class BackfillResult(BaseModel):
    read: int = 0
    imported: int = 0
    rejected: int = 0
    changed_files: int = 0


def read_state_evidence(path: Path) -> dict[str, RecipeQualificationEvidence]:
    """The sweep's merged evidence from its saved state, read only.

    State.load already adopted the saved verdicts, so only the persisted
    `qualification_evidence` is read. Never use State.load here (its recovery
    path mutates source state). An entry that does not validate is skipped; an
    unreadable file prints its cause and publishes history as before.
    """
    try:
        raw = json.loads(path.read_text(encoding="utf-8")).get(
            "qualification_evidence", {}
        )
    except (OSError, ValueError, AttributeError) as error:
        print(f"evidence: sweep state unreadable: {type(error).__name__}", flush=True)
        return {}
    found = {}
    for key, value in raw.items():
        try:
            found[key] = RecipeQualificationEvidence.model_validate(value)
        except ValueError:
            continue
    return found


def resolved_missing(
    local: RecipeQualificationEvidence, repo: RecipeQualificationEvidence
) -> tuple[QualificationEvidenceRecord, ...]:
    """The one rule: resolved local records (same identity and outcome) the repo lacks."""
    known = {(execution_key(r.identity), r.outcome) for r in repo.records}
    return tuple(
        r
        for r in local.records
        if r.identity.models_resolved
        and (execution_key(r.identity), r.outcome) not in known
    )


def read_history(
    paths: Iterable[Path], result: BackfillResult
) -> dict[str, RecipeQualificationEvidence]:
    """History rows merged per recipe, in file order; `result` counts them.

    The merge is a union, so evidence merged here and then into the repo equals
    merging each row into the repo.
    """
    merged: dict[str, RecipeQualificationEvidence] = {}
    for path in paths:
        # Read only. Never use State.load: its recovery path mutates source state.
        for line in path.read_text().splitlines():
            result.read += 1
            try:
                evidence = history_evidence(json.loads(line))
                if evidence is None:
                    continue
                key = evidence.recipe_key
            except (ValueError, TypeError, AttributeError):
                result.rejected += 1
                continue
            merged[key] = (
                merge_evidence(merged[key], evidence) if key in merged else evidence
            )
            result.imported += 1
    return merged


def backfill(
    paths: Iterable[Path],
    root: Path,
    extra: Mapping[str, RecipeQualificationEvidence] | None = None,
    read: Mapping[str, RecipeQualificationEvidence] | None = None,
) -> BackfillResult:
    """Append history rows and the sweep's merged evidence (`extra`) to the repo.

    `read` is history merged earlier by `read_history` (rotated logs); it is
    added before the rows of `paths`, as if those files came first.
    """
    result = BackfillResult()
    jobs: dict[str, bool] = {}
    grouped: dict[str, RecipeQualificationEvidence] = {}
    catalog = catalog_recipe_keys(root) if extra else set()
    for key, evidence in (extra or {}).items():
        if key not in catalog:
            continue  # withdrawn recipes are pruned
        previous = read_evidence(root, key)
        lacking = resolved_missing(evidence, previous)
        if lacking:  # resolved records only; nothing is rewritten, only appended
            grouped[key] = merge_evidence(
                previous,
                serving_rows(
                    root, evidence.model_copy(update={"records": lacking}), jobs
                ),
            )
    for history in (read or {}, read_history(paths, result)):
        for key, evidence in history.items():
            previous = grouped.get(key) or read_evidence(root, key)
            grouped[key] = merge_evidence(previous, serving_rows(root, evidence, jobs))
    for evidence in grouped.values():
        result.changed_files += int(write_evidence(root, evidence))
    return result


def local_status(
    evidence: RecipeQualificationEvidence,
    recipe: Recipe,
    fleet_size: int,
    *,
    testing_now: bool = False,
    identity: QualificationIdentity | None = None,
) -> QualificationStatusView:
    return derive_status(
        evidence,
        identity or current_identity(recipe),
        fleet_size,
        testing_now=testing_now,
    )


STATUS_ORDER = {
    QualificationStatus.FIX_TO_VERIFY: 0,
    QualificationStatus.UNTESTED: 1,
    QualificationStatus.BLOCKED_PLATFORM: 2,
    QualificationStatus.RECHECK: 3,
}


def scheduling_priority(view: QualificationStatusView) -> int:
    return STATUS_ORDER.get(view.status, 4)


def unpublishable_pass(
    view: QualificationStatusView | None,
    evidence: RecipeQualificationEvidence | None,
    identity: QualificationIdentity,
    *,
    release_known: bool,
) -> bool:
    """A local Working pass the catalog would not publish as Working, though a run could fix it.

    The published derivation is the contracts package's (the one the catalog uses), asked
    only for a locally Working recipe. A re-run can publish only when the catalog pins a
    runtime image and the Controller release is readable (a run recorded now would
    otherwise lack it); otherwise the pass is left alone.
    """
    if (
        view is None
        or evidence is None
        or view.status != QualificationStatus.WORKING
        or not release_known
        or identity.runtime_image is None
    ):
        return False
    try:
        published = published_status(evidence, identity)
    except (ValueError, TypeError):
        return False
    return published.status != QualificationStatus.WORKING


def pass_marker(recipe: Recipe, identity: QualificationIdentity) -> str:
    image = identity.runtime_image
    return f"{recipe.content_sha256}:{image.image_digest if image else ''}"


def unpublishable_requeue_due(
    view: QualificationStatusView | None,
    evidence: RecipeQualificationEvidence | None,
    identity: QualificationIdentity | None,
    recipe: Recipe,
    entry: Mapping[str, Any],
    release: str | None,
) -> bool:
    """A local pass the catalog would not publish, whose asked-for re-run has not settled."""
    return (
        identity is not None
        and evidence is not None
        and unpublishable_pass(
            view, evidence, identity, release_known=release is not None
        )
        and not rerun_settled(
            evidence,
            entry.get("unpublishable_requeue"),
            pass_marker(recipe, identity),
            release,
        )
    )


def merged_state_evidence(
    saved: Mapping[str, Any], root: Path
) -> dict[str, RecipeQualificationEvidence]:
    """The state's saved evidence merged over the checkout file: the one evidence `run` reads."""
    return {
        key: merge_evidence(
            read_evidence(root, key), RecipeQualificationEvidence.model_validate(value)
        )
        for key, value in saved.items()
    }


def recipe_evidence(
    state_evidence: Mapping[str, RecipeQualificationEvidence], root: Path, key: str
) -> RecipeQualificationEvidence | None:
    """The merged state evidence of a recipe, else its checkout file; unreadable is none."""
    try:
        return state_evidence.get(key) or read_evidence(root, key)
    except (ValueError, TypeError, OSError):
        return None


def recheck_named(names: Collection[str], key: str) -> bool:
    """``--recheck`` names this recipe, by key or by slug."""
    return key in names or key.partition("/")[2] in names


def recheck_due(
    names: Collection[str],
    key: str,
    content_sha256: str,
    evidence: RecipeQualificationEvidence | None,
    release: str | None,
) -> bool:
    """``--recheck`` names this recipe and its content has no record on the deployed release.

    Any record of this content on this release settles it, as in ``rerun_settled``: a try
    that ended platform-blamed is investigated, not retried by the flag (transient faults
    retry within the try). With the release unknown nothing is due: a run now could not
    record which release it proves.
    """
    if release is None or not recheck_named(names, key):
        return False
    return not any(
        r.identity.content_sha256 == content_sha256
        and r.platform.controller_source_sha == release
        for r in (evidence.records if evidence is not None else ())
    )


def rerun_settled(
    evidence: RecipeQualificationEvidence,
    requeue: object,
    marker: str,
    release: str | None,
) -> bool:
    """The re-run asked for under this marker recorded a verdict that stands.

    Until then the request stands (a pending requeue is never undone). A behavioural record
    (a pass, or a failure blamed on the recipe) made after the request on a known Controller
    release settles it. A record blamed on the platform says nothing about the recipe: it
    settles the request only for the Controller release it carries, so the recipe is asked
    again once a different release is deployed. A record without a release does not settle it.
    """
    if not isinstance(requeue, Mapping) or requeue.get("marker") != marker:
        return False
    asked = datetime.fromtimestamp(float(requeue["at"]), UTC)
    for r in evidence.records:
        carried = r.platform.controller_source_sha or r.platform.controller_version
        if r.tested_at <= asked or not carried:
            continue
        if r.blame != QualificationBlame.PLATFORM or carried == release:
            return True
    return False

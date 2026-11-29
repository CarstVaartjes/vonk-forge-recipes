"""A soak raises a role's measured steady peak through the evidence a smoke already writes."""

from __future__ import annotations

from typing import Any

from test_admission_maximum_cap import record

from recipe_tooling.qualification import documents
from recipe_tooling.qualification.evidence_retention import retained
from recipe_tooling.qualification.evidence_store import merge_evidence
from recipe_tooling.qualification.memory_need.evidence import (
    measured_peak_bytes,
    published_measured_peaks,
)
from spark_sweep import memory
from spark_sweep.qualification import history_evidence
from spark_sweep.soak import (
    SETTLE_TOLERANCE_BYTES,
    WINDOW_SECONDS,
    SoakOutcome,
    SoakSamples,
    notes,
)
from vonk_forge_contracts import (
    QualificationMeasuredRoleMemory,
    RecipeQualificationEvidence,
)

GB = 1_000_000_000
TOTAL = 130 * GB
ALIAS = "served"
# A gr8 recipe whose prefix store (mem:, 16 GB) fills on demand, long after its smoke.
SLUG = "inkling-2-mini-exlr8-kindlingai-gr8-single"
RECIPE = documents.recipe(SLUG)
DIGEST = documents.recipe_digest(SLUG)
KEY = f"vonk-forge/{SLUG}"
APPLICATION = {
    "progress": {
        "intended_profile": {
            "assignments": [
                {"alias": ALIAS, "nodes": [{"node_id": "n1", "role": "entrypoint"}]}
            ]
        }
    }
}


def fleet(used: int, loaded: tuple[str, ...] = (ALIAS,)) -> dict[str, Any]:
    return {
        "nodes": [
            {
                "id": "n1",
                "loaded": [{"alias": alias} for alias in loaded],
                "telemetry": {
                    "sample": {
                        "memory_total_bytes": TOTAL,
                        "memory_available_bytes": TOTAL - used,
                    }
                },
            }
        ]
    }


def soak(*curve: int, loaded: tuple[str, ...] = (ALIAS,)) -> SoakSamples:
    """One sample per window, ``curve`` the Spark's use in each."""
    samples = SoakSamples(
        started_at=0.0, alias=ALIAS, node_ids=("n1",), declared_bytes=88_600_000_000
    )
    for window, used in enumerate(curve):
        samples = samples.add(window * WINDOW_SECONDS, fleet(used, loaded))
    return samples


def soak_row(samples: SoakSamples) -> dict[str, Any]:
    rows = memory.measurement(samples.observed(), APPLICATION, ALIAS, RECIPE, DIGEST)
    return {
        "recipe": KEY,
        "step": "soak",
        "status": samples.outcome(),
        "measured_memory": [row.model_dump(mode="json") for row in rows],
    }


def test_a_settled_soak_raises_the_published_steady_peak() -> None:
    smoke = RecipeQualificationEvidence(
        recipe_key=KEY,
        records=(record(RECIPE, DIGEST),),
        measured_memory=(
            QualificationMeasuredRoleMemory(
                content_sha256=DIGEST, role="entrypoint", steady_bytes=90 * GB
            ),
        ),
    )
    samples = soak(90 * GB, 99 * GB)
    # A sweep restart reads the samples back from its state and carries on.
    samples = SoakSamples.model_validate_json(samples.model_dump_json())
    for window, used in enumerate((106 * GB, 108 * GB, 108 * GB, 107 * GB), start=2):
        samples = samples.add(window * WINDOW_SECONDS, fleet(used))
    assert samples.outcome() == SoakOutcome.SETTLED

    measured = history_evidence(soak_row(samples))
    assert measured is not None
    assert measured.records == ()  # never a verdict
    evidence = retained(merge_evidence(smoke, measured), RECIPE, DIGEST)
    [published] = published_measured_peaks(RECIPE, DIGEST, evidence)
    assert published.peak_bytes == measured_peak_bytes(108 * GB)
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


def test_samples_shared_or_after_the_run_left_are_not_the_runs() -> None:
    shared = soak(100 * GB, 100 * GB, 100 * GB, 100 * GB, loaded=(ALIAS, "other"))
    gone = soak(5 * GB, 5 * GB, 5 * GB, 5 * GB, loaded=())
    for samples in (shared, gone):
        assert samples.outcome() == SoakOutcome.UNMEASURED
        assert history_evidence(soak_row(samples)) is None

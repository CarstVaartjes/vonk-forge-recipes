"""A soak raises a role's measured steady peak through the evidence a smoke already writes."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from test_admission_maximum_cap import record

from recipe_tooling.qualification import documents
from recipe_tooling.qualification.evidence_retention import retained
from recipe_tooling.qualification.evidence_store import merge_evidence
from recipe_tooling.qualification.memory_need.evidence import (
    measured_peak_bytes,
    published_measured_peaks,
)
from spark_sweep import memory, soak_load
from spark_sweep.chat_probe import ChatFacts
from spark_sweep.qualification import history_evidence
from spark_sweep.soak import (
    SETTLE_TOLERANCE_BYTES,
    WINDOW_SECONDS,
    SoakOutcome,
    SoakSamples,
    notes,
    reclaimable_cache,
)
from vonk_forge_contracts import (
    QualificationMeasuredRoleMemory,
    RecipeQualificationEvidence,
)
from vonk_forge_contracts.api import ChatApi

GB = 1_000_000_000
TOTAL = 130 * GB
ALIAS = "served"
# A gr8 recipe whose prefix store (mem:, 16 GB) fills on demand, long after its smoke.
SLUG = "inkling-2-mini-exlr8-kindlingai-gr8-single"
RECIPE = documents.recipe(SLUG)
DIGEST = documents.recipe_digest(SLUG)
KEY = f"vonk-forge/{SLUG}"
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
    spare = documents.recipe("glm-5-3-flash-exlr8-kindlingai-gr8-single")
    assert reclaimable_cache(spare, documents.ROOT)
    # Inkling's prefix store is a fixed demand-zero mem: store: it stays, so it counts.
    assert not reclaimable_cache(RECIPE, documents.ROOT)
    # A build context this source cannot read is unknown: nothing is published on it.
    assert reclaimable_cache(RECIPE, tmp_path)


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

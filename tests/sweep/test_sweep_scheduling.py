"""Scheduling and placement: the pure policy, lanes, placement, the no-idle rule and the deadlock."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from repo_root import FIXTURES
from sweep_fakes import GB, FakeModel, FakeRecipe, Gateway, make_sweep

from recipe_tooling.qualification.evidence_store import write_evidence
from recipe_tooling.qualification.memory_need.constants import SPARK_MEMORY_BYTES
from spark_sweep import policy, prefetch, verdict
from spark_sweep.catalog import Model, Recipe, fetch_fleet, parse_fleet
from spark_sweep.identity import AcceptedRequest, content_identity, current_identity
from spark_sweep.plan import make_plan, retesting
from spark_sweep.prefetch import (
    PIN_PROFILE_MAX_ASSIGNMENTS,
    SWEEP_LABEL,
    PrefetchConfig,
)
from spark_sweep.report import build_status
from spark_sweep.sweep_support import CATALOG_SKIP, FLEET_SKIP, TAKEOVER_RETRY_SECONDS
from spark_sweep.vonkctl import VonkctlError, VonkctlTimeout
from vonk_forge_contracts import (
    QualificationCauseCode,
    QualificationEvidenceRecord,
    QualificationOutcome,
    QualificationPlatform,
    QualificationSummary,
    QualificationTopology,
    RecipeQualificationEvidence,
)

# ----------------------------------------------------------------------------
# The scheduling policy as pure functions.


CAP = SPARK_MEMORY_BYTES


def recipe(slug: str, digests: tuple[str, ...] = ("m",), **kw) -> Recipe:
    fields = {
        "key": f"vonk-forge/{slug}",
        "title": slug,
        "node_count": 1,
        "usage": ("chat",),
        "engine": "vllm",
        "creator": "",
        "model_digests": digests,
        "model_selectors": digests,
        "memory_bytes": 40 * GB,
        "image_bytes": 0,
        "artifact_bytes": 0,
        "ports": (8000,),
        "adapter": "openai",
        "aliases": (slug,),
        "content_sha256": "c1",
        "revision_id": "r1",
        "local": "cached",
        "updated_at": "",
        "base_image": "b",
    }
    fields.update(kw)
    return Recipe(**fields)


def keys(plans: list[policy.GroupPlan]) -> list[list[str]]:
    return [[k.split("/")[1] for k in p.recipes] for p in plans]


# -- value per byte --------------------------------------------------------------
def test_cached_models_come_first_small_first_then_most_recipes_per_new_byte() -> None:
    pending = (
        [recipe(f"x{i}", ("X",)) for i in range(4)]  # 100 GB for 4 recipes: 0.04 per GB
        + [recipe("y", ("Y",))]  # 10 GB for 1: 0.10 per GB
        + [recipe(f"z{i}", ("Z",)) for i in range(6)]  # 30 GB for 6: 0.20 per GB
        + [recipe("big-cached", ("C1",)), recipe("small-cached", ("C2",))]
    )
    sizes = {"X": 100 * GB, "Y": 10 * GB, "Z": 30 * GB, "C1": 90 * GB, "C2": 5 * GB}
    plans = policy.plan_groups(pending, sizes, present={"C1", "C2"})
    assert [sorted(p.digests) for p in plans] == [["C2"], ["C1"], ["Z"], ["Y"], ["X"]]
    assert keys(plans) == [
        ["small-cached"],
        ["big-cached"],
        [f"z{i}" for i in range(6)],
        ["y"],
        [f"x{i}" for i in range(4)],
    ]
    assert [p.new_bytes for p in plans] == [0, 0, 30 * GB, 10 * GB, 100 * GB]
    assert [p.cached for p in plans] == [True, True, False, False, False]


def test_a_recipe_sharing_part_of_a_model_set_is_unlocked_by_the_shared_part() -> None:
    pending = [
        recipe("only-b", ("B",)),
        recipe("a-and-b", ("A", "B")),
        recipe("far", ("F",)),
    ]
    sizes = {"A": 5 * GB, "B": 50 * GB, "F": 60 * GB}
    plans = policy.plan_groups(pending, sizes, present={"A"})
    assert keys(plans)[0] == [
        "only-b",
        "a-and-b",
    ]  # B alone unlocks both: two recipes for 50 GB
    assert plans[0].new_bytes == 50 * GB


def test_owner_priority_boost_outranks_a_cheaper_group() -> None:
    pending = [recipe("glm-5-3-flash", ("G",)), recipe("cheap", ("C",))]
    sizes = {"G": 80 * GB, "C": 10 * GB}
    plain = policy.plan_groups(pending, sizes, set())
    boosted = policy.plan_groups(
        pending, sizes, set(), policy.keyword_boost(["glm-5-3"], factor=100)
    )
    assert keys(plain)[0] == ["cheap"]
    assert keys(boosted)[0] == ["glm-5-3-flash"]


def test_build_sizes_prefers_the_model_size_and_falls_back_to_declared_artifact_bytes() -> (
    None
):

    recipes = [
        recipe("a", ("A",), artifact_bytes=7 * GB),
        recipe("b", ("B",), artifact_bytes=9 * GB),
    ]
    sizes = policy.build_sizes(recipes, {"A": Model("m/a", "A", 11 * GB, "cached")})
    assert sizes == {"A": 11 * GB, "B": 9 * GB}


def test_in_flight_and_cached_models_count_as_present() -> None:

    models = {
        "A": Model("a", "A", 1, "cached"),
        "B": Model("b", "B", 1, "preparing"),
        "C": Model("c", "C", 1, "not_cached"),
    }
    assert policy.present_models(models) == {"A", "B"}


# -- order -------------------------------------------------------------------------
def test_group_members_are_back_to_back_with_engine_and_base_image_locality() -> None:
    members = [
        recipe("v1", engine="vllm", base_image="b1"),
        recipe("s1", engine="sglang", base_image="b2"),
        recipe("v2", engine="vllm", base_image="b1"),
        recipe("v3", engine="vllm", base_image="b3"),
    ]
    other = recipe("o", ("O",))
    by_key = {r.key: r for r in [*members, other]}
    plans = policy.plan_groups([*members, other], {"m": GB, "O": 2 * GB}, {"m", "O"})
    order = [
        k.split("/")[1]
        for k in policy.order_queue(
            plans, by_key, ready=set(by_key), sizes={"m": GB, "O": 2 * GB}
        )
    ]
    assert order == [
        "s1",
        "v1",
        "v2",
        "v3",
        "o",
    ]  # model group together; engine, then base image, inside it


def _placement_order(rs, sizes, boost) -> list[str]:
    by_key = {r.key: r for r in rs}
    plans = policy.plan_groups(rs, sizes, set(sizes))
    ordered = policy.order_queue(
        plans, by_key, ready=set(by_key), sizes=sizes, boost=boost
    )
    return [k.split("/")[1] for k in ordered]


def test_boosted_recipe_places_before_smaller_ready_recipes() -> None:
    rs = [recipe("small", ("S",)), recipe("favourite", ("F",))]
    sizes = {"S": GB, "F": 9 * GB}
    assert _placement_order(rs, sizes, policy.no_boost) == ["small", "favourite"]
    priority = policy.make_priority(["favourite"], ())
    assert _placement_order(rs, sizes, priority) == ["favourite", "small"]


def test_boosted_dual_leads_ready_singles() -> None:
    rs = [
        recipe("small", ("S",)),
        recipe("favourite", ("F",), node_count=2),
    ]
    sizes = {"S": GB, "F": 9 * GB}
    assert _placement_order(rs, sizes, policy.no_boost) == ["small", "favourite"]
    priority = policy.make_priority(["favourite"], ())
    assert _placement_order(rs, sizes, priority) == ["favourite", "small"]


def test_recent_update_alone_does_not_change_placement_order() -> None:
    rs = [recipe("small", ("S",)), recipe("fresh", ("F",), updated_at="2026-11-01")]
    sizes = {"S": GB, "F": 9 * GB}
    now = datetime.fromisoformat("2026-11-02").timestamp()
    assert policy.make_boost([], (), now)(rs[1]) > 1.0  # it does boost the download
    placement = policy.make_priority([], ())
    assert _placement_order(rs, sizes, placement) == _placement_order(
        rs, sizes, policy.no_boost
    )


def test_revalidation_goes_after_new_work_including_suspect_siblings() -> None:
    rs = [recipe("new", ("N",)), recipe("old", ("O",)), recipe("sib", ("S",))]
    by_key = {r.key: r for r in rs}
    plans = policy.plan_groups(rs, {"N": GB, "O": GB, "S": GB}, {"N", "O", "S"})
    order = policy.order_queue(
        plans,
        by_key,
        ready=set(by_key),
        sizes={"N": GB, "O": GB, "S": GB},
        revalidate={"vonk-forge/old"},
        deprioritised={"vonk-forge/sib"},
    )
    assert [k.split("/")[1] for k in order] == ["new", "sib", "old"]


def test_variants_last_tests_one_recipe_per_model_first() -> None:
    rs = [
        recipe("a1", ("A",)),
        recipe("a2", ("A",)),
        recipe("b1", ("B",)),
        recipe("b2", ("B",)),
    ]
    by_key = {r.key: r for r in rs}
    plans = policy.plan_groups(rs, {"A": GB, "B": 2 * GB}, {"A", "B"})
    order = policy.order_queue(
        plans,
        by_key,
        ready=set(by_key),
        sizes={"A": GB, "B": 2 * GB},
        variants_last=True,
    )
    assert [k.split("/")[1] for k in order] == ["a1", "b1", "a2", "b2"]


# -- placement -------------------------------------------------------------------------
def bins(*used: int) -> list[policy.SparkBin]:
    return [policy.SparkBin(f"s{i}", f"spark-{i}", CAP, u) for i, u in enumerate(used)]


def alias(r: Recipe) -> str:
    return r.slug


def test_each_free_spark_gets_exactly_one_recipe() -> None:
    cands = [
        recipe("a", ports=(8001,)),
        recipe("b", ports=(8002,)),
        recipe("c", ports=(8003,)),
    ]
    placed = policy.place_singles(cands, bins(0, 0), alias)
    assert [(p.recipe.slug, p.spark_ids) for p in placed] == [
        ("a", ("s0",)),
        ("b", ("s1",)),
    ]


def test_a_single_owns_its_spark_even_when_another_recipe_would_fit() -> None:
    cands = [
        recipe("a", memory_bytes=40 * GB, ports=(8001,)),
        recipe("b", memory_bytes=40 * GB, ports=(8002,)),
    ]
    placed = policy.place_singles(cands, bins(0), alias)
    assert [p.spark_ids for p in placed] == [("s0",)]


def test_a_port_clash_or_too_little_memory_prevents_packing() -> None:
    clash = [recipe("a"), recipe("b")]  # both on 8000
    assert len(policy.place_singles(clash, bins(0), alias)) == 1
    big = [
        recipe("a", memory_bytes=70 * GB, ports=(1,)),
        recipe("b", memory_bytes=70 * GB, ports=(2,)),
    ]
    assert len(policy.place_singles(big, bins(0), alias)) == 1
    assert len(policy.place_singles(big, bins(0, 0), alias)) == 2


def test_a_single_within_the_whole_spark_is_placed_without_the_sweeps_reserve() -> None:
    # Declared memory is an estimate; only demand beyond the whole Spark is oversized.
    snug = recipe("snug", memory_bytes=CAP - 20_000_000)
    assert [p.spark_ids for p in policy.place_singles([snug], bins(0), alias)] == [
        ("s0",)
    ]
    oversized = recipe("oversized", memory_bytes=CAP + 1)
    assert policy.place_singles([oversized], bins(0), alias) == []


def test_placement_respects_queue_order() -> None:
    cands = [
        recipe("small", memory_bytes=30 * GB, ports=(1,)),
        recipe("huge", memory_bytes=100 * GB, ports=(2,)),
    ]
    placed = policy.place_singles(cands, bins(0, 0), alias)
    assert {p.recipe.slug: p.spark_ids for p in placed} == {
        "small": ("s0",),
        "huge": ("s1",),
    }
    assert [p.recipe.slug for p in placed] == [
        "small",
        "huge",
    ]  # but queue order is kept for the result


def test_running_recipes_are_respected_and_aliases_cannot_collide() -> None:
    running = [
        policy.SparkBin(
            "s0", "spark-0", CAP, 100 * GB, frozenset({8000}), frozenset({"a"})
        )
    ]
    assert (
        policy.place_singles(
            [recipe("b", ports=(9000,), memory_bytes=40 * GB)], running, alias
        )
        == []
    )
    assert (
        policy.place_singles(
            [recipe("a", ports=(9000,), memory_bytes=1 * GB)], running, alias
        )
        == []
    )


def test_a_dual_needs_every_spark_empty() -> None:
    d = recipe("d", node_count=2, memory_bytes=60 * GB)
    assert policy.place_dual([d], bins(0, 1)) is None
    placed = policy.place_dual([recipe("single"), d], bins(0, 0))
    assert placed is not None
    assert placed.recipe.slug == "d"
    assert placed.spark_ids == ("s0", "s1")


# -- timeouts -------------------------------------------------------------------------------
def test_timeout_is_a_flat_first_start_allowance_until_loads_have_been_measured() -> (
    None
):
    assert policy.load_timeout({}, "vllm", 30 * GB) == 3600


def test_timeout_learns_per_engine_and_scales_with_model_size() -> None:
    samples: dict[str, list[list[float]]] = {}
    policy.learn(samples, "vllm", 20 * policy.GIB, 600)  # 30 s per GiB
    small = policy.load_timeout(samples, "vllm", 20 * policy.GIB)
    large = policy.load_timeout(samples, "vllm", 40 * policy.GIB)
    assert small == pytest.approx(1800)
    assert large == pytest.approx(3600)
    # An engine never seen falls back to what the others taught.
    assert policy.load_timeout(samples, "sglang", 20 * policy.GIB) == pytest.approx(
        1800
    )
    # A fast engine does not drag the timeout under the floor, a slow one is capped.
    fast: dict[str, list[list[float]]] = {}
    policy.learn(fast, "x", 20 * policy.GIB, 20)
    assert policy.load_timeout(fast, "x", 20 * policy.GIB) == 1200
    slow: dict[str, list[list[float]]] = {}
    policy.learn(slow, "x", policy.GIB, 5000)
    assert policy.load_timeout(slow, "x", 10 * policy.GIB) == 7200


def test_learning_keeps_only_recent_samples() -> None:
    samples: dict[str, list[list[float]]] = {}
    for i in range(30):
        policy.learn(samples, "e", GB, float(i + 1))
    assert len(samples["e"]) == 20
    assert samples["e"][0][1] == 11.0


# -- failures --------------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("phase", "code", "detail", "klass"),
    [
        ("start", "recipe.runtime_oom", "runtime failed", "oom"),
        ("start", "recipe.runtime_exit", "runtime failed", "start"),
        ("download", "dockerfile.heredoc_forbidden", "invalid syntax", "build-policy"),
        (
            "review",
            "run-switch.resource.insufficient_capacity",
            "needs memory",
            "capacity",
        ),
        ("download", "storage.insufficient_capacity", "disk full", "capacity"),
        ("download", "model.digest_mismatch", "invalid bytes", "model-integrity"),
        ("download", "controller.transport_timeout", "transport lost", "network"),
        ("smoke", "controller.transport_timeout", "HTTP 503", "smoke-timeout"),
        ("install", "", "something unexpected", "install"),
        ("timeout", "load.timeout", "not serving after 3600s", "timeout"),
        ("readiness", "run.not_published", "timed out waiting", "readiness"),
    ],
)
def test_failures_are_classified_by_typed_cause(
    phase: str, code: str, detail: str, klass: str
) -> None:
    assert policy.classify(phase, code, detail).klass == klass


@pytest.mark.parametrize(
    "detail",
    [
        "CUDA error: out of memory",
        "container exited with code 137",
        "sha256 mismatch for model-00001.safetensors",
        "dockerfile.heredoc_forbidden: Dockerfile heredocs are not accepted",
        "connection reset by peer",
    ],
)
def test_platform_details_do_not_override_typed_attribution(detail: str) -> None:
    failure = policy.classify("download", "controller.unavailable", detail)
    assert failure.klass == "download"
    assert not failure.model_level
    # Platform prose never makes a wait or a recipe verdict: a definite, unattributed end.
    assert verdict.disposition(failure) is verdict.Disposition.FAIL
    assert detail in failure.describe()


def test_only_typed_transient_and_model_integrity_failures_receive_special_handling() -> (
    None
):
    def outcome(phase: str, code: str) -> verdict.Disposition:
        return verdict.disposition(policy.classify(phase, code, "x"))

    assert (
        outcome("download", "controller.transport_timeout")
        is verdict.Disposition.OBSERVE
    )
    assert (
        outcome("download", "storage.insufficient_capacity") is verdict.Disposition.WAIT
    )
    assert (
        outcome("smoke", "controller.transport_timeout") is verdict.Disposition.OBSERVE
    )
    assert outcome("timeout", "load.timeout") is verdict.Disposition.FAIL
    assert outcome("start", "recipe.runtime_oom") is verdict.Disposition.FAIL
    assert policy.classify("download", "model.digest_mismatch", "x").model_level
    assert not policy.classify("start", "recipe.runtime_oom", "x").model_level


def test_signatures_ignore_ids_digits_and_paths_so_one_cause_is_one_cluster() -> None:
    a = policy.classify(
        "start",
        "x",
        "kernel 123 failed on /var/lib/a/b/c at 0123456789abcdef0123 run 11111111-2222-3333-4444-555555555555",
    )
    b = policy.classify(
        "start",
        "x",
        "kernel 98 failed on /opt/z/y/x at fedcba9876543210fedc run aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee",
    )
    other = policy.classify("start", "x", "driver mismatch")
    assert a.cluster == b.cluster != other.cluster


def test_clusters_group_failed_recipes_biggest_first() -> None:
    entries = {
        "a": {"status": "failed", "cluster": "c1", "signature": "s1"},
        "b": {"status": "failed", "cluster": "c1", "signature": "s1"},
        "c": {"status": "failed", "cluster": "c2", "signature": "s2"},
        "d": {"status": "passed", "cluster": "c1", "signature": "s1"},
    }
    clusters = policy.cluster(entries)
    assert [(c.id, c.recipes) for c in clusters] == [("c1", ("a", "b")), ("c2", ("c",))]


def test_child_phases_map_to_failure_phases() -> None:
    assert policy.child_phase("container-build") == "build"
    assert policy.child_phase("runtime-install") == "install"
    assert policy.child_phase("final-verify") == "start"
    assert policy.child_phase("unknown") is None


# -- fixes feed back ---------------------------------------------------------------------------
# -- throughput ----------------------------------------------------------------------------------
def test_rate_is_smoothed_ignores_idle_samples_and_gives_an_eta() -> None:
    rate = policy.RateTracker(alpha=0.5)
    assert rate.eta_seconds(10 * GB) is None
    rate.add(0)
    assert rate.samples == 0
    rate.add(100e6)
    rate.add(300e6)
    assert rate.rate == pytest.approx(200e6)
    assert rate.eta_seconds(20 * GB) == pytest.approx(100)


def test_planning_the_whole_catalog_places_every_recipe_once() -> None:
    recipes = [
        recipe(
            f"r{i}", (f"m{i % 200}",) if i % 7 else (f"m{i % 200}", f"m{(i + 1) % 200}")
        )
        for i in range(300)
    ]
    sizes = {f"m{i}": (i + 1) * GB for i in range(200)}
    plans = policy.plan_groups(recipes, sizes, {f"m{i}" for i in range(0, 200, 9)})
    assert sorted(k for p in plans for k in p.recipes) == sorted(
        r.key for r in recipes
    )  # every recipe exactly once


def test_recently_updated_recipes_and_seed_lists_are_boosted() -> None:

    now = datetime(2026, 10, 2, tzinfo=UTC).timestamp()
    boost = policy.make_boost(["glm-5-3"], {"seeded"}, now, recent_days=3)
    fresh = recipe("fresh", updated_at="2026-10-01T12:00:00Z")
    stale = recipe("stale", updated_at="2026-09-01T00:00:00Z")
    assert boost(fresh) > boost(stale) == 1.0
    assert boost(recipe("glm-5-3-x", updated_at="")) == 4.0
    assert boost(recipe("seeded")) == 1000.0
    assert boost(recipe("odd", updated_at="not a date")) == 1.0
    plans = policy.plan_groups(
        [
            recipe("a", ("A",), updated_at="2026-09-01T00:00:00Z"),
            recipe("b", ("B",), updated_at="2026-10-01T23:00:00Z"),
        ],
        {"A": 10 * GB, "B": 12 * GB},
        set(),
        boost,
    )
    assert keys(plans)[0] == [
        "b"
    ]  # slightly bigger, but newer: ahead of the cheaper stale one


def test_ready_single_is_not_hidden_behind_duals_or_oversized_queue_heads() -> None:
    candidates = [recipe(f"dual-{i}", node_count=2) for i in range(5)]
    candidates += [recipe(f"large-{i}", memory_bytes=2 * CAP) for i in range(5)]
    fitting = recipe("fitting")
    candidates.append(fitting)
    placed = policy.place_singles(candidates, bins(0), alias)
    assert [item.recipe for item in placed] == [fitting]


def test_plan_counts_a_pass_the_catalog_says_to_recheck_as_pending() -> None:
    old = {"status": "passed", "content_sha256": "old"}
    rechecked = recipe("rechecked")
    working = recipe("working")
    plan = make_plan(
        [rechecked, working],
        {},
        1,
        {rechecked.key: old, working.key: old},
        policy.make_boost([], (), 0.0),
        retesting={rechecked.key},
    )
    assert plan["pending_recipes"] == 1
    assert [p["recipes"] for p in plan["next_models"]] == [[rechecked.key]]


def test_plan_counts_only_what_run_would_test() -> None:
    names = ("new", "deferred", "uncertain", "failed", "skipped", "regrown", "gone")
    new, deferred, uncertain, failed, skipped, regrown, gone = map(recipe, names)
    plan = make_plan(
        [new, deferred, uncertain, failed, skipped, regrown, gone],
        {},
        1,
        {
            deferred.key: {"status": "deferred", "failure_class": "platform"},
            uncertain.key: {"status": "deferred", "failure_class": "network"},
            failed.key: {"status": "failed"},
            skipped.key: {"status": "skipped", "reason_kind": CATALOG_SKIP},
            regrown.key: {"status": "skipped", "reason_kind": FLEET_SKIP},
        },
        policy.make_boost([], (), 0.0),
        authored={r.key for r in (new, deferred, uncertain, failed, skipped, regrown)},
    )
    # Run opens these before it places: a skip it undoes, an uncertain deferral it
    # reopens. A settled verdict waits for its retest rule; ``gone`` is not authored.
    assert sorted(k for p in plan["next_models"] for k in p["recipes"]) == sorted(
        [new.key, uncertain.key, skipped.key, regrown.key]
    )


def test_a_newer_controller_release_makes_a_platform_deferral_due(
    tmp_path: Path,
) -> None:
    blocked = recipe("blocked")
    state = {"recipes": {blocked.key: {"status": "deferred", "release": "old-api"}}}
    assert retesting([blocked], 1, state, tmp_path, deployed="old-api") == set()
    assert retesting([blocked], 1, state, tmp_path, deployed="new-api") == {blocked.key}


def _pass(identity, day: int) -> RecipeQualificationEvidence:
    return RecipeQualificationEvidence(
        recipe_key="vonk-forge/x",
        records=(
            QualificationEvidenceRecord(
                identity=identity,
                outcome=QualificationOutcome.PASSED,
                blame=None,
                cause_code=QualificationCauseCode.HARDWARE_PASS,
                cause_summary=QualificationSummary.PASSED,
                tested_at=datetime(2026, 10, 21 + day, tzinfo=UTC),
                platform=QualificationPlatform(
                    controller_source_sha="a" * 40,
                    controller_version="2.0.0",
                    agent_version="2.0.0",
                    spark_count=1,
                    topology=QualificationTopology.SINGLE,
                ),
            ),
        ),
    )


def test_retesting_reads_the_state_evidence_over_the_checkout_file(tmp_path) -> None:
    x = recipe("x", ("d" * 64,), content_sha256="e" * 64)
    current = current_identity(x)
    stale = current.model_copy(update={"content_sha256": "f" * 64})
    write_evidence(tmp_path, _pass(stale, 0))
    assert retesting([x], 1, {}, tmp_path) == {x.key}
    saved = {x.key: _pass(current, 1).model_dump(mode="json")}
    assert retesting([x], 1, {"qualification_evidence": saved}, tmp_path) == set()


# ----------------------------------------------------------------------------
# Queue priority and independent Spark lanes, using only the fake clock.


def test_model_cached_image_missing_groups_do_not_starve_model_downloads(
    tmp_path: Path,
) -> None:
    window = 16
    warm = [FakeRecipe(f"warm-{i}", (f"m{i}",)) for i in range(window + 1)]
    cold = FakeRecipe("cold", ("missing",))
    sweep, fleet, clock = make_sweep(
        tmp_path,
        [*warm, cold],
        [FakeModel(f"m{i}", local="cached") for i in range(window + 1)]
        + [FakeModel("missing")],
        prefetch=PrefetchConfig(group_window=window, pin_profile=None),
    )
    sweep.preflight()
    sweep.refresh_catalog()
    # Models are cached; recipes are not cached because their images are missing.
    assert all(sweep.recipes[r.key].local == "not_cached" for r in warm)
    sweep.tick()
    plans = sweep.prefetcher.last_plans
    assert all(p.new_bytes == 0 for p in plans[: window + 1])
    assert cold.key in [c[2] for _, c in fleet.calls if c[:2] == ("recipe", "download")]
    assert sweep.state.downloads[cold.key]["kind"] == "model"
    assert not sweep.state.slots
    assert not any(e.get("status") == "passed" for e in sweep.state.recipes.values())
    assert clock.sleeps == 0


def test_cached_singles_run_together_before_cached_duals_and_downloads(
    tmp_path: Path,
) -> None:
    recipes = [
        FakeRecipe("large", ("large",), local="cached", memory=100 * GB),
        FakeRecipe("small", ("small",), local="cached", memory=30 * GB),
        FakeRecipe("dual", ("dual",), local="cached", node_count=2),
        FakeRecipe("cold", ("cold",)),
        FakeRecipe("giant", ("giant",)),
    ]
    sweep, fleet, clock = make_sweep(
        tmp_path,
        recipes,
        [
            FakeModel("large", bytes=100 * GB, local="cached"),
            FakeModel("small", bytes=GB, local="cached"),
            FakeModel("dual", bytes=GB, local="cached"),
            FakeModel("cold", bytes=GB),
            FakeModel("giant", bytes=1000 * GB),
        ],
    )
    sweep.preflight()
    sweep.refresh_catalog()
    sweep.tick()
    assert sweep.queue == [
        "vonk-forge/small",
        "vonk-forge/large",
        "vonk-forge/dual",
        "vonk-forge/cold",
        "vonk-forge/giant",
    ]
    slots = sweep.state.slots
    assert set(slots) == {"vonk-forge/small", "vonk-forge/large"}
    assert {tuple(slot["node_ids"]) for slot in slots.values()} == {
        ("spk_a",),
        ("spk_b",),
    }
    assert {slot["started_at"] for slot in slots.values()} == {clock.now()}
    assert {run["recipe"] for run in fleet.runs} == set(slots)
    assert clock.sleeps == 0


def test_dual_waits_for_both_lanes_without_refilling_a_free_lane(
    tmp_path: Path,
) -> None:
    recipes = [
        FakeRecipe("a", ("a",), local="cached"),
        FakeRecipe("b", ("b",), local="cached"),
        FakeRecipe("dual", ("dual",), local="cached", node_count=2),
        FakeRecipe("later", ("later",)),
    ]
    sweep, fleet, clock = make_sweep(
        tmp_path,
        recipes,
        [FakeModel(r.digests[0], local="cached") for r in recipes],
    )
    sweep.preflight()
    sweep.refresh_catalog()
    sweep.tick()
    assert set(sweep.state.slots) == {recipes[0].key, recipes[1].key}
    # A later single becomes ready while the two initial lanes drain.
    fleet.recipes[recipes[3].key].local = "cached"
    sweep.refresh_catalog()
    sweep.queue = [recipes[2].key, recipes[3].key]
    sweep.state.slots[recipes[0].key]["phase"] = "finished"
    sweep.enqueue_finished_cleanup()
    sweep.cleanup_finished()
    sweep.observe_cleanup()
    sweep.schedule(clock.now())
    assert recipes[2].key not in sweep.state.slots
    assert recipes[3].key not in sweep.state.slots
    assert sweep.state.data["mode"] == "single"
    sweep.state.slots[recipes[1].key]["phase"] = "finished"
    sweep.enqueue_finished_cleanup()
    sweep.cleanup_finished()
    sweep.observe_cleanup()
    sweep.schedule(clock.now())
    assert set(sweep.state.slots) == {recipes[2].key}
    assert set(sweep.state.slots[recipes[2].key]["node_ids"]) == {"spk_a", "spk_b"}
    assert sweep.state.data["mode"] == "dual"
    assert clock.sleeps == 0


# ----------------------------------------------------------------------------
# Placement uses the existing fleet installation evidence, without pinning lanes.


def observed_bins(
    tmp_path: Path, catalog: list[Recipe], installed: list[list[str]]
) -> list[policy.SparkBin]:
    sweep, fleet, _ = make_sweep(tmp_path, [], [])
    sweep.recipes = {r.key: r for r in catalog}
    document = fleet._fleet()
    for node, revisions in zip(document["nodes"], installed, strict=True):
        node["installed"] = [
            {
                "recipe_revision_id": revision,
                "complete": True,
                "expected_rank_count": 1,
            }
            for revision in revisions
        ]
    sweep.fleet = parse_fleet(document, CAP)
    before = len(fleet.calls)
    bins = sweep._bins()
    assert len(fleet.calls) == before  # locality needs no further Controller read
    return bins


def test_variant_uses_the_spark_with_all_its_models(tmp_path: Path) -> None:
    installed = recipe("installed", ("a", "b"), revision_id="installed")
    variant = recipe("variant", ("a", "b"), revision_id="variant")
    bins = observed_bins(tmp_path, [installed, variant], [[], ["installed"]])
    placed = policy.place_singles([variant], bins, alias)
    assert [p.spark_ids for p in placed] == [("spk_b",)]


def test_partial_model_set_loses_to_the_complete_set(tmp_path: Path) -> None:
    partial = recipe("partial", ("a",), revision_id="partial")
    complete = recipe("complete", ("a", "b"), revision_id="complete")
    variant = recipe("variant", ("a", "b"), revision_id="variant")
    bins = observed_bins(
        tmp_path, [partial, complete, variant], [["partial"], ["complete"]]
    )
    placed = policy.place_singles([variant], bins, alias)
    assert [p.spark_ids for p in placed] == [("spk_b",)]


def test_exact_installed_runtime_breaks_a_model_locality_tie(tmp_path: Path) -> None:
    sibling = recipe("sibling", revision_id="sibling")
    target = recipe("target", revision_id="target")
    bins = observed_bins(tmp_path, [sibling, target], [["sibling"], ["target"]])
    placed = policy.place_singles([target], bins, alias)
    assert [p.spark_ids for p in placed] == [("spk_b",)]


def test_model_locality_outweighs_image_hint(tmp_path: Path) -> None:
    target = recipe("target", revision_id="target")
    bins = observed_bins(tmp_path, [target], [[], ["target"]])
    # Model and image hints can disagree after an observation changes.
    bins[0] = replace(bins[0], installed_revisions=frozenset({"target"}))
    placed = policy.place_singles([target], bins, alias)
    assert [p.spark_ids for p in placed] == [("spk_b",)]


@pytest.mark.parametrize("next_model", ["other", "download"])
def test_other_lane_takes_next_local_model_or_download(
    tmp_path: Path, next_model: str
) -> None:
    head = recipe("head", ("a",), revision_id="head")
    variant = recipe("variant", ("a",), revision_id="variant")
    other = recipe("other", ("other",), revision_id="other")
    next_recipe = recipe("next", (next_model,), revision_id="next")
    bins = observed_bins(
        tmp_path, [head, variant, other, next_recipe], [["other"], ["head"]]
    )
    placed = policy.place_singles([head, variant, next_recipe], bins, alias)
    assert [(p.recipe.slug, p.spark_ids) for p in placed] == [
        ("head", ("spk_b",)),
        ("next", ("spk_a",)),
    ]
    # On the next round the skipped variant is head, even if its owner stays busy.
    bins[1] = replace(bins[1], aliases=frozenset({"head"}))
    placed = policy.place_singles([variant, next_recipe], bins, alias)
    assert [(p.recipe.slug, p.spark_ids) for p in placed] == [("variant", ("spk_a",))]


def test_no_idle_lane_when_only_variants_remain(tmp_path: Path) -> None:
    head = recipe("head", revision_id="head")
    variant = recipe("variant", revision_id="variant")
    bins = observed_bins(tmp_path, [head, variant], [[], ["head"]])
    placed = policy.place_singles([head, variant], bins, alias)
    assert [(p.recipe.slug, p.spark_ids) for p in placed] == [
        ("head", ("spk_b",)),
        ("variant", ("spk_a",)),
    ]


def test_unknown_inventory_preserves_queue_and_id_order(tmp_path: Path) -> None:
    candidates = [recipe(slug, revision_id=slug) for slug in ("head", "next")]
    bins = observed_bins(tmp_path, candidates, [[], ["unknown-revision"]])
    placed = policy.place_singles(candidates, list(reversed(bins)), alias)
    assert [(p.recipe.slug, p.spark_ids) for p in placed] == [
        ("head", ("spk_a",)),
        ("next", ("spk_b",)),
    ]


@pytest.mark.parametrize(("complete", "width"), [(False, 1), (None, 1), (True, 2)])
def test_incomplete_or_dual_installations_do_not_claim_a_whole_model(
    tmp_path: Path, complete: bool | None, width: int
) -> None:
    target = recipe("target", revision_id="target")
    sweep, fleet, _ = make_sweep(tmp_path, [], [])
    sweep.recipes = {target.key: target}
    document = fleet._fleet()
    document["nodes"][1]["installed"] = [
        {
            "recipe_revision_id": "target",
            "complete": complete,
            "expected_rank_count": width,
        }
    ]
    sweep.fleet = parse_fleet(document, CAP)
    placed = policy.place_singles([target], sweep._bins(), alias)
    assert [p.spark_ids for p in placed] == [("spk_a",)]


def test_affinity_never_overrides_fit_or_ports(tmp_path: Path) -> None:
    target = recipe("target", revision_id="target")
    bins = observed_bins(tmp_path, [target], [[], ["target"]])
    for blocked in (
        replace(bins[1], capacity=target.memory_bytes - 1),
        replace(bins[1], ports=frozenset(target.ports)),
    ):
        placed = policy.place_singles([target], [bins[0], blocked], alias)
        assert [p.spark_ids for p in placed] == [("spk_a",)]


# ----------------------------------------------------------------------------
# A large recipe runs alone: the sweep never loads two recipes past one Spark's memory.
#
# Application fad7d2ec held FLUX.2 Klein (36e9 declared) and Gemma 4 26B Mia (103.4e9)
# on spark-2297; with the reserve that is beyond one Spark, so the load looped for hours.


GEMMA = FakeRecipe("gemma", memory=103_400_000_000, local="cached")


def scenario(tmp_path: Path, beside: FakeRecipe):
    sweep, fleet, clock = make_sweep(
        tmp_path, [beside, GEMMA], [FakeModel("m1", local="cached")]
    )
    sweep.preflight()
    sweep.refresh_catalog()
    assert sweep._take_over(clock.now())
    # An assignment already in the sweep profile on spark-a that no lane accounts for.
    fleet.profiles[sweep.cfg.sweep_profile]["assignments"].append(
        {
            "recipe_selector": f"vonk-forge/{beside.slug}",
            "spark_ids": ["spark-a"],
            "assignment_name": f"{beside.slug}-stray",
            "desired_state": "running",
        }
    )
    gemma = sweep.recipes["vonk-forge/gemma"]
    before = len(fleet.calls)
    sweep._apply([policy.Placement(gemma, ("spk_a",))], clock.now())
    return sweep, fleet, gemma, fleet.calls[before:]


def loads(sweep, calls, *, review: bool = False) -> list[Any]:
    return [
        command
        for profile, command in calls
        if profile == sweep.cfg.sweep_profile
        and command[:2] == ("profile", "load")
        and ("--review" in command) is review
    ]


def test_flux_and_gemma_never_share_a_spark(tmp_path: Path) -> None:
    flux = FakeRecipe("flux", memory=36 * GB, local="cached")
    sweep, fleet, gemma, calls = scenario(tmp_path, flux)
    assert gemma.key not in sweep.state.slots  # waits for the next free slot
    assert not loads(sweep, calls, review=True)  # never even proposed
    assert not loads(sweep, calls)
    names = {
        a["assignment_name"]
        for a in fleet.profiles[sweep.cfg.sweep_profile]["assignments"]
    }
    assert sweep._alias(gemma) not in names  # the edit is rolled back
    assert sweep._alias(gemma) in sweep.state.data["own_aliases"]
    assert sweep.state.status(gemma.key) != "failed"


def test_two_recipes_that_fit_together_still_share_a_spark(tmp_path: Path) -> None:
    small = FakeRecipe("small", memory=10 * GB, local="cached")
    sweep, _, gemma, calls = scenario(tmp_path, small)
    assert gemma.key in sweep.state.slots
    assert len(loads(sweep, calls)) == 1


# ----------------------------------------------------------------------------
# The owner's explicit boost reaches placement through the sweep's own tick.


MODELS = [  # the favourite's model is the biggest, so size order alone would put it last
    FakeModel("m1", GB, local="cached"),
    FakeModel("m2", 80 * GB, local="cached"),
    FakeModel("m3", local="cached"),
]


def _sweep(tmp_path: Path, recipes: list[FakeRecipe], **overrides):
    sweep, _, clock = make_sweep(tmp_path, recipes, MODELS, **overrides)
    sweep.preflight()
    sweep.refresh_catalog()
    return sweep, clock


def _lane_taken_then_all(sweep, clock, ticks: int = 3) -> None:
    sweep._tick()  # the "busy" recipe takes one lane
    sweep.cfg = replace(sweep.cfg, only=())
    sweep.refresh_catalog()
    for _ in range(ticks):
        clock.sleep(10)
        sweep._tick()


def test_boosted_favourite_is_placed_before_a_smaller_ready_single(
    tmp_path: Path,
) -> None:
    busy = FakeRecipe("busy", ("m3",), local="cached", load_seconds=5000)
    small = FakeRecipe("small", ("m1",), local="cached", load_seconds=5000)
    favourite = FakeRecipe("favourite", ("m2",), local="cached", load_seconds=5000)
    sweep, clock = _sweep(
        tmp_path, [busy, small, favourite], only=("busy",), boost=("favourite",)
    )
    _lane_taken_then_all(sweep, clock, 1)
    assert favourite.key in sweep.state.slots
    assert small.key not in sweep.state.slots


def test_without_a_boost_the_smaller_single_is_placed_first(tmp_path: Path) -> None:
    busy = FakeRecipe("busy", ("m3",), local="cached", load_seconds=5000)
    small = FakeRecipe("small", ("m1",), local="cached", load_seconds=5000)
    favourite = FakeRecipe("favourite", ("m2",), local="cached", load_seconds=5000)
    sweep, clock = _sweep(tmp_path, [busy, small, favourite], only=("busy",))
    _lane_taken_then_all(sweep, clock, 1)
    assert sweep.queue.index(small.key) < sweep.queue.index(favourite.key)
    assert favourite.key not in sweep.state.slots


def test_boosted_dual_holds_the_free_lane_for_itself(tmp_path: Path) -> None:
    """An explicit owner boost may reserve the free lane for a dual; nothing else may."""
    busy = FakeRecipe("busy", ("m1",), local="cached", load_seconds=5000)
    dual = FakeRecipe("favourite", ("m2",), local="cached", node_count=2)
    single = FakeRecipe("later", ("m3",), local="cached", load_seconds=5000)
    sweep, clock = _sweep(
        tmp_path, [busy, dual, single], only=("busy",), boost=("favourite",)
    )
    _lane_taken_then_all(sweep, clock)
    assert dual.key not in sweep.state.slots
    assert single.key not in sweep.state.slots
    assert dual.key in build_status(sweep)["dual_reservation"]


def test_boosted_dual_goes_before_a_boosted_single_when_both_lanes_are_free(
    tmp_path: Path,
) -> None:
    single = FakeRecipe("fav-single", ("m1",), local="cached", load_seconds=5000)
    dual = FakeRecipe("fav-dual", ("m2",), local="cached", node_count=2)
    sweep, _ = _sweep(tmp_path, [single, dual], boost=("fav",))
    sweep._tick()
    assert dual.key in sweep.state.slots
    assert single.key not in sweep.state.slots


def test_unboosted_dual_at_the_head_does_not_hold_the_free_lane(
    tmp_path: Path,
) -> None:
    busy = FakeRecipe("busy", ("m1",), local="cached", load_seconds=5000)
    dual = FakeRecipe("plain", ("m2",), local="cached", node_count=2)
    single = FakeRecipe("later", ("m3",), local="cached", load_seconds=5000)
    sweep, clock = _sweep(tmp_path, [busy, dual, single], only=("busy",))
    _lane_taken_then_all(sweep, clock, 0)
    sweep.queue = [dual.key, single.key]  # the dual is at the head
    sweep.schedule(clock.now())
    assert single.key in sweep.state.slots
    assert dual.key not in sweep.state.slots
    assert not sweep.state.data.get("dual_reservation")


def test_recent_update_alone_leaves_a_free_lane_to_the_single(tmp_path: Path) -> None:
    busy = FakeRecipe("busy", ("m1",), local="cached", load_seconds=5000)
    dual = FakeRecipe(
        "fresh",
        ("m2",),
        local="cached",
        node_count=2,
        updated="1970-01-12T00:00:00Z",  # inside the recent window of the fake clock
    )
    single = FakeRecipe("later", ("m3",), local="cached", load_seconds=5000)
    sweep, clock = _sweep(tmp_path, [busy, dual, single], only=("busy",))
    assert sweep.boost(sweep.recipes[dual.key]) > 1.0  # it does download early
    _lane_taken_then_all(sweep, clock)
    assert single.key in sweep.state.slots
    assert not sweep.state.data.get("dual_reservation")


# ----------------------------------------------------------------------------
# The sweep never idles while ready work fits a free lane.
#
# On hardware a dual's admission stalled; its lane failed and cancelled the application detached,
# but the Controller kept holding it, so the sweep's load record stayed `running` forever and no
# lane was scheduled again for over an hour.


@pytest.fixture
def gateway():
    gateway = Gateway()
    yield gateway
    gateway.stop()


def _orphan(sweep) -> None:
    sweep.state.data["loads"]["stale-request"] = {
        "request_key": "stale-request",
        "app_id": "app-stale",
        "seq": 0,
        "submitted_at": 0.0,
        "state": "running",
    }


def test_a_load_whose_lanes_ended_does_not_block_scheduling(
    tmp_path: Path, gateway: Gateway
) -> None:
    recipes = [FakeRecipe("a", ("m1",)), FakeRecipe("b", ("m2",))]
    sweep, fleet, _ = make_sweep(
        tmp_path, recipes, [FakeModel("m1"), FakeModel("m2")], gateway=gateway
    )
    _orphan(sweep)
    assert sweep.run() == 0
    assert {e["status"] for e in sweep.state.recipes.values()} == {"passed"}
    assert sweep.state.data["loads"] == {}
    # The Controller has no such application (by id or by request key): it is forgotten,
    # there is nothing to cancel.
    reads = [c for _, c in fleet.calls if "stale-request" in c]
    assert reads
    assert not [c for c in reads if c[:2] == ("profile", "cancel")]


def test_a_load_with_a_live_lane_is_kept(tmp_path: Path, gateway: Gateway) -> None:
    sweep, _, _ = make_sweep(
        tmp_path, [FakeRecipe("a", ("m1",))], [FakeModel("m1")], gateway=gateway
    )
    _orphan(sweep)
    sweep.state.slots["a"] = {
        "request_key": "stale-request",
        "phase": "loading",
        "node_ids": [],
    }
    sweep.release_orphan_load()
    assert sweep.state.data["loads"]


def test_idle_with_ready_work_raises_an_alert(tmp_path: Path, gateway: Gateway) -> None:
    sweep, _, _ = make_sweep(
        tmp_path, [FakeRecipe("a", ("m1",))], [FakeModel("m1")], gateway=gateway
    )
    sweep.sparks = lambda: [SimpleNamespace(id="spk_a", name="spark-a")]
    sweep.ready_candidates = lambda: [object()]
    now = sweep.clock.now()
    sweep.check_idle(now)
    assert not sweep.state.data.get("alerts")
    sweep.check_idle(now + sweep.cfg.idle_alert_seconds + 1)
    assert sweep.state.data["alerts"]
    assert "IDLE WITH READY WORK" in sweep.state.data["alerts"][0]
    sweep.ready_candidates = list
    sweep.check_idle(now + 2 * sweep.cfg.idle_alert_seconds)
    assert sweep.state.data["alerts"] == []


def test_an_idle_lane_names_the_cleanup_that_keeps_it_from_placement(
    tmp_path: Path, gateway: Gateway
) -> None:
    # Wrong implementation: the alert counted a lane free that placement skipped
    # (an old terminal cleanup record holds every Spark running a workload that is
    # not the sweep's) and blamed "placement review or lane admission" for hours.
    sweep, fleet, clock = make_sweep(
        tmp_path,
        [FakeRecipe("a", ("m1",), local="cached")],
        [FakeModel("m1", local="cached")],
        gateway=gateway,
    )
    sweep.preflight()
    sweep.refresh_catalog()
    fleet.runs.append(
        {
            "alias": "owners-model",
            "recipe": "external",
            "run_id": "run-owner",
            "node_ids": ["spk_b"],
            "ready": True,
        }
    )
    sweep.fleet = fetch_fleet(sweep.vk, sweep.cfg.default_spark_memory)
    sweep.state.data["cleanup_loads"]["old"] = {
        "request_key": "old",
        "app_id": "c1eanup0-old",
        "terminal_receipt": {"state": "cancelled"},
    }
    assert [b.id for b in sweep._bins()] == ["spk_a"]
    sweep.state.slots["a"] = {
        "alias": "a",
        "phase": "loading",
        "node_ids": ["spk_a"],
        "request_key": "k",
    }
    sweep.ready_candidates = lambda: [object()]
    now = clock.now()
    sweep.check_idle(now)
    sweep.check_idle(now + sweep.cfg.idle_alert_seconds + 1)
    (alert,) = sweep.state.data["alerts"]
    assert "1 idle lane(s)" in alert
    assert "c1eanup0" in alert
    assert "owners-model" in alert


def test_incremental_profile_fake_preserves_and_waits_for_exact_running_child(
    tmp_path: Path, gateway: Gateway
) -> None:
    slow = FakeRecipe("slow", load_seconds=600)
    fast = FakeRecipe("fast", load_seconds=60)
    _, fleet, clock = make_sweep(
        tmp_path, [slow, fast], [FakeModel("m1")], gateway=gateway
    )
    assignment = {
        "assignment_name": "slow",
        "recipe_selector": slow.key,
        "spark_ids": ["spark-a"],
        "desired_state": "running",
    }
    first_profile = {"assignments": [assignment]}
    _, first = fleet._load(90, first_profile, ["--yes", "--request-key", "first"])
    original = fleet.apps[first["id"]]
    child = original["assign"][0]
    run_id = fleet.runs[0]["run_id"]
    clock.sleep(20)
    second_profile = {
        "assignments": [
            assignment,
            {
                "assignment_name": "fast",
                "recipe_selector": fast.key,
                "spark_ids": ["spark-b"],
                "desired_state": "running",
            },
        ]
    }
    _, review = fleet._load(90, second_profile, ["--review"])
    adopted = review["effects"]["adopted"]
    assert len(adopted) == 1
    assert adopted[0]["application_id"] == original["id"]
    assert adopted[0]["plan_digest"] == original["plan_digest"]
    assert adopted[0]["assignment_ids"] == child["assignment_ids"]
    assert adopted[0]["node_ids"] == fleet.runs[0]["node_ids"]
    _, second = fleet._load(90, second_profile, ["--yes", "--request-key", "second"])
    incremental = fleet.apps[second["id"]]
    assert incremental["assign"][0] is child
    assert original["state"] == "running"
    assert fleet.runs[0]["run_id"] == run_id
    clock.sleep(60)
    fleet._tick()
    assert original["state"] == incremental["state"] == "running"
    assert not child["resolved"]
    clock.sleep(520)
    fleet._tick()
    assert original["state"] == incremental["state"] == "succeeded"
    assert fleet.runs[0]["run_id"] == run_id


@pytest.mark.parametrize("adoption_bound", [True, False])
def test_free_lane_starts_only_with_bound_unchanged_effects(
    tmp_path: Path, gateway: Gateway, adoption_bound: bool
) -> None:
    recipes = [
        FakeRecipe("a-slow", ("m1",), local="cached", load_seconds=1200),
        FakeRecipe("b-fast", ("m2",), local="cached", load_seconds=60),
        FakeRecipe("c-next", ("m3",), local="cached", load_seconds=60),
    ]
    sweep, fleet, clock = make_sweep(
        tmp_path,
        recipes,
        [FakeModel(f"m{i}", local="cached") for i in range(1, 4)],
        gateway=gateway,
    )
    original_run = []
    actual_load = fleet._load

    def load(n: int, data: dict[str, Any], a: list[str]) -> tuple[int, Any]:
        code, document = actual_load(n, data, a)
        if "--review" in a and not adoption_bound:
            document["effects"].pop("adopted", None)
        return code, document

    fleet._load = load

    def observe(_now: float) -> None:
        running = [run for run in fleet.runs if run["recipe"] == recipes[0].key]
        if running:
            if not original_run:
                original_run.append(running[0]["run_id"])
            assert running[0]["run_id"] == original_run[0]

    clock.hooks.append(observe)
    assert sweep.run() == 0
    assert {entry["status"] for entry in sweep.state.recipes.values()} == {"passed"}
    slow_child = next(
        item
        for app in fleet.apps.values()
        for item in app.get("assign", [])
        if item["alias"] == "a-slow"
    )
    next_started = min(
        app["created"]
        for app in fleet.apps.values()
        if any(item["alias"] == "c-next" for item in app.get("assign", []))
    )
    if adoption_bound:
        assert next_started < slow_child["at"], (
            "a bound unchanged child permits free-lane work"
        )
    else:
        assert next_started >= slow_child["at"], (
            "an unbound child must not be cancelled by overlap"
        )
        # A bound application survives a rolled-back edit; the review re-plans.
        assert "unchanged loading effects are not bound for adoption" in str(
            sweep.state.data["events"]
        )
    assert original_run


@pytest.mark.parametrize("previous_lane", ["finished", "loading"])
def test_cached_lane_starts_before_blocked_preparation_maintenance(
    tmp_path: Path,
    gateway: Gateway,
    monkeypatch: pytest.MonkeyPatch,
    previous_lane: str,
) -> None:

    recipes = [
        FakeRecipe("slow", ("m1",), local="cached", load_seconds=1200),
        FakeRecipe("ready", ("m2",), local="cached", load_seconds=60),
    ]
    sweep, fleet, clock = make_sweep(
        tmp_path,
        recipes,
        [FakeModel("m1", local="cached"), FakeModel("m2", local="cached")],
        gateway=gateway,
    )
    sweep.preflight()
    sweep.refresh_catalog()
    original_request = None
    original_application = None
    if previous_lane == "loading":
        sweep.cfg.only = ("slow",)
        sweep.tick()
        original_request = sweep.state.slots[recipes[0].key]["request_key"]
        original_application = sweep.state.data["loads"][original_request]["app_id"]
        sweep.cfg.only = ()
    else:
        sweep.state.slots["retired"] = {
            "request_key": "old-request",
            "phase": "finished",
            "alias": "already-absent",
            "node_ids": ["spk_a"],
            "started_at": clock.now(),
        }
    tracked = {
        "request_key": "00000000-0000-4000-8000-000000000001",
        "operation_id": "00000000-0000-4000-8000-000000000002",
        "state": "queued",
    }
    sweep.state.downloads[recipes[1].key] = dict(tracked)
    before = clock.now()
    observed = []

    def blocked_maintenance(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        observed.append([run["recipe"] for run in fleet.runs])
        clock.sleep(240)
        raise VonkctlError(("recipe", "progress"), None, "controller.transport_timeout")

    monkeypatch.setattr(sweep.prefetcher, "tick", blocked_maintenance)
    sweep.tick()
    assert observed
    assert recipes[1].key in observed[0]
    slot = sweep.state.slots[recipes[1].key]
    request = slot["request_key"]
    load = sweep.state.data["loads"][request]
    assert fleet.apps[load["app_id"]]["created"] == before
    assert fleet.apps[load["app_id"]]["request_key"] == request
    assert sweep.state.downloads[recipes[1].key] == tracked
    assert "retired" not in sweep.state.slots
    assert sweep.state.data["cleanup"] == {}
    if original_request is not None:
        assert original_application is not None
        assert sweep.state.slots[recipes[0].key]["request_key"] == original_request
        assert (
            sweep.state.data["loads"][original_request]["app_id"]
            == original_application
        )
        assert fleet.apps[original_application]["state"] == "running"


def test_cached_lane_starts_before_blocked_cleanup_and_reused_alias_is_retained(
    tmp_path: Path, gateway: Gateway, monkeypatch: pytest.MonkeyPatch
) -> None:

    recipe = FakeRecipe("ready", local="cached", load_seconds=60)
    sweep, fleet, clock = make_sweep(
        tmp_path, [recipe], [FakeModel("m1", local="cached")], gateway=gateway
    )
    sweep.preflight()
    sweep.refresh_catalog()
    for key, alias in (("old-reused", "ready"), ("old-unused", "old-unused")):
        sweep.state.slots[key] = {
            "request_key": "old-request",
            "phase": "finished",
            "alias": alias,
            "node_ids": [],
            "started_at": clock.now(),
        }
    original_runner = sweep.vk.runner
    observed = []

    def cleanup_wait(argv: Sequence[str], timeout: float) -> tuple[int, str, str]:
        if "profile" in argv:
            command = list(argv)[list(argv).index("profile") :]
            if command[:2] == ["profile", "remove"]:
                observed.append(command[2])
                if command[2] == "old-unused":
                    # The receipt and released occupancy are on disk before this wait.

                    saved = json.loads(sweep.state.path.read_text())
                    slot = saved["slots"][recipe.key]
                    request = slot["request_key"]
                    assert saved["loads"][request]["app_id"] in fleet.apps
                    assert "old-reused" not in saved["slots"]
                    clock.sleep(240)
                    raise VonkctlTimeout(argv, None, "controller.transport_timeout")
        return original_runner(argv, timeout)

    monkeypatch.setattr(sweep.vk, "runner", cleanup_wait)
    before = clock.now()
    sweep.tick()
    assert observed == ["old-unused"]  # never remove the reused live assignment
    slot = sweep.state.slots[recipe.key]
    load = sweep.state.data["loads"][slot["request_key"]]
    assert fleet.apps[load["app_id"]]["created"] == before
    assert sweep.state.data["cleanup"][slot["alias"]] == {
        "attempts": 0,
        "next_check": 0.0,
    }
    assert "old-unused" not in sweep.state.data["cleanup"]


def _ready(tmp_path: Path, gateway: Gateway, recipes: list[FakeRecipe]):
    sweep, fleet, clock = make_sweep(
        tmp_path,
        recipes,
        [FakeModel("m1", local="cached")],
        gateway=gateway,
    )
    sweep.preflight()
    sweep.refresh_catalog()
    sweep.fleet = fetch_fleet(sweep.vk, sweep.cfg.default_spark_memory)
    sweep.queue = list(sweep.recipes)
    return sweep, fleet, clock


def _review_calls(fleet: Any) -> int:
    return sum(1 for _, c in fleet.calls if c[:3] == ("profile", "load", "--review"))


@pytest.mark.parametrize("memory", [125_000_000_000, 10**15])
def test_a_ready_single_is_admitted_on_the_free_spark_while_another_lane_loads(
    tmp_path: Path, gateway: Gateway, memory: int
) -> None:
    # Wrong implementation: the sweep's own reserve (or an oversized declaration) kept a
    # ready single off the free Spark that the Controller's review admits.
    first = FakeRecipe("first", ("m1",), local="cached")
    second = FakeRecipe("second", ("m1",), local="cached", memory=memory)
    sweep, _, clock = _ready(tmp_path, gateway, [first, second])
    sweep._apply([policy.Placement(sweep.recipes[first.key], ("spk_a",))], clock.now())
    assert sweep.state.slots[first.key]["node_ids"] == ["spk_a"]
    sweep.schedule(clock.now())
    assert sweep.state.slots[second.key]["node_ids"] == ["spk_b"]


def test_a_refused_review_is_not_asked_again_inside_the_defer_delay(
    tmp_path: Path, gateway: Gateway
) -> None:
    only = FakeRecipe("only", ("m1",), local="cached", memory=10**15)
    sweep, fleet, clock = _ready(tmp_path, gateway, [only])
    refusal = {
        "allowed": False,
        "waits_for_preparation": False,
        "effects": {"adopted": [], "runs": []},
        "admission_decisions": [
            {
                "alias": sweep._alias(sweep.recipes[only.key]),
                "allowed": False,
                "blockers": [
                    {
                        "code": "run-switch.resource.insufficient_capacity",
                        "detail": "spk_a lacks memory",
                    }
                ],
            }
        ],
        "reasons": [],
    }
    fleet.observations.append((("profile", "load", "--review"), 2, refusal))
    sweep.schedule(clock.now())
    assert only.key not in sweep.state.slots
    assert _review_calls(fleet) == 1
    clock.sleep(sweep.cfg.defer_delay / 4)
    sweep.schedule(clock.now())
    assert _review_calls(fleet) == 1


def _storage_shortfall(sweep: Any, key: str, spark_ids: list[str]) -> dict[str, Any]:
    review = json.loads((FIXTURES / "sweep-storage-shortfall.json").read_text())
    review["resolved_assignments"] = [
        {
            "id": "id-only",
            "alias": sweep._alias(sweep.recipes[key]),
            "desired_state": "running",
            "recipe_revision_id": f"rev-{sweep.recipes[key].content_sha256}",
        }
    ]
    for blocker in review["assessments"][0]["assessment"]["blockers"]:
        blocker["node_ids"] = spark_ids
    return review


def test_a_head_blocked_on_disk_on_one_spark_is_placed_on_the_clean_one(
    tmp_path: Path, gateway: Gateway
) -> None:
    only = FakeRecipe("only", ("m1",), local="cached", memory=10**15)
    sweep, fleet, clock = _ready(tmp_path, gateway, [only])
    key = only.key
    review = _storage_shortfall(sweep, key, ["spk_a"])
    review["resolved_assignments"][0]["recipe_revision_id"] = f"rev-{only.content}"
    fleet.observations.append((("profile", "load", "--review"), 0, review))
    sweep.schedule(clock.now())
    assert sweep.state.entry(key)["storage_wait"] is not None
    assert key not in sweep.state.slots
    sweep.schedule(clock.now())
    assert sweep.state.slots[key]["node_ids"] == ["spk_b"]


def test_a_head_blocked_on_disk_on_every_free_spark_names_the_wait(
    tmp_path: Path, gateway: Gateway
) -> None:
    only = FakeRecipe("only", ("m1",), local="cached")
    sweep, fleet, clock = _ready(tmp_path, gateway, [only])
    key = only.key
    review = _storage_shortfall(sweep, key, ["spk_a", "spk_b"])
    review["resolved_assignments"][0]["recipe_revision_id"] = f"rev-{only.content}"
    fleet.observations.append((("profile", "load", "--review"), 0, review))
    sweep.schedule(clock.now())
    sweep.schedule(clock.now())
    wait = sweep.state.entry(key)["storage_wait"]
    retry = datetime.fromtimestamp(wait["next_check"], UTC).isoformat()
    detail = review["assessments"][0]["assessment"]["blockers"][0]["detail"]
    holds = sweep._lane_holds()
    for spark in ("spark-a", "spark-b"):
        node = "spk_a" if spark == "spark-a" else "spk_b"
        assert holds[node] == (
            f"ready {key} waits for disk on {spark}: {detail}; reviewed again at {retry}"
        )
    assert key not in sweep.state.slots


# ----------------------------------------------------------------------------
# Offline workloads and unknown clearing bookkeeping cannot hold free online lanes.


@pytest.mark.parametrize("offline", [True, False])
def test_bounded_clearing_admits_ready_online_work(
    tmp_path: Path, offline: bool
) -> None:
    gateway = Gateway()
    try:
        recipes = [FakeRecipe(slug, local="cached") for slug in ("first", "next")]
        sweep, fleet, clock = make_sweep(
            tmp_path,
            recipes,
            [FakeModel("m1", local="cached")],
            gateway=gateway,
            stop_at_end=False,  # inspect offline cleanup still pending; no final stop requested
        )
        fleet.runs.append(
            {
                "alias": "external",
                "recipe": "external",
                "run_id": "run-external",
                "node_ids": ["spk_b"],
                "ready": True,
            }
        )
        if offline:
            fleet.offline_nodes.add("spk_b")
        else:
            fleet.cleanup_projection = False
        started = clock.now()
        alerts = []
        clock.hooks.append(
            lambda _now: alerts.extend(sweep.state.data.get("alerts", []))
        )
        assert sweep.run() == 0
        assert {entry["status"] for entry in sweep.state.recipes.values()} == {"passed"}
        if offline:
            assert sweep.state.data["takeover_budget"]["attempts"] >= 1
            assert sweep.state.data["takeover_fallback"]
        else:
            assert sweep.state.data["takeover_budget"]["attempts"] == 0
            assert not sweep.state.data.get("takeover_fallback")
        assert not alerts
        placements = [
            item for app in fleet.apps.values() for item in app.get("assign", [])
        ]
        assert {item["alias"] for item in placements} >= {"first", "next"}
        if offline:
            assert all(
                run["node_ids"] == ["spk_a"]
                for run in fleet.runs
                if run["recipe"] in {recipe.key for recipe in recipes}
            )
            assert any(run["run_id"] == "run-external" for run in fleet.runs)
        first_started = min(
            app["created"] for app in fleet.apps.values() if app.get("assign")
        )
        assert first_started - started <= 60
        if offline:
            # No empty sweep load is submitted to clear the offline workload.
            assert not any(
                item["kind"] == "takeover" for item in sweep.state.data["own_loads"]
            )
    finally:
        gateway.stop()


def test_clearing_status_names_offline_blocker_and_budget_survives_restart(
    tmp_path: Path,
) -> None:
    recipe = FakeRecipe("ready", local="cached")
    sweep, fleet, clock = make_sweep(
        tmp_path, [recipe], [FakeModel("m1", local="cached")]
    )
    fleet.offline_nodes.add("spk_b")
    fleet.runs.append(
        {
            "alias": "external",
            "recipe": "external",
            "run_id": "external",
            "node_ids": ["spk_b"],
            "ready": True,
        }
    )
    sweep.preflight()
    sweep.refresh_catalog()
    assert sweep._take_over(clock.now())
    sweep.state.save()
    restarted, _, _ = make_sweep(
        tmp_path, [recipe], [FakeModel("m1", local="cached")], fleet=fleet
    )
    restarted.preflight()
    restarted.refresh_catalog()
    assert restarted.state.data["takeover_budget"]["attempts"] == 1
    assert restarted._take_over(clock.now())
    assert restarted.state.data["takeover_budget"]["attempts"] == 1
    restarted.cached_models = restarted._cached_models()
    restarted.queue = [recipe.key]
    restarted.check_idle(clock.now())
    restarted.check_idle(clock.now() + restarted.cfg.idle_alert_seconds + 1)
    assert "clearing waits on offline spark-b" in restarted.state.data["alerts"][0]
    clock.sleep(TAKEOVER_RETRY_SECONDS)
    restarted._take_over(clock.now())
    assert restarted.state.data["takeover_budget"]["attempts"] == 2
    assert restarted._take_over(clock.now())
    assert [lane.id for lane in restarted._bins()] == ["spk_a"]


def test_clearing_budget_ceiling_only_falls() -> None:
    assert 0 < TAKEOVER_RETRY_SECONDS <= 30


# ----------------------------------------------------------------------------
# Fleet-dependent skips are derived and heal; the pin profile respects the contract limit.


def _status(sweep, slug: str) -> str:
    return sweep.state.recipes[f"vonk-forge/{slug}"]["status"]


def test_restart_with_a_spark_not_online_in_the_snapshot_keeps_duals_pending(
    tmp_path: Path, gateway: Gateway
) -> None:
    dual = FakeRecipe("dual", node_count=2)
    sweep, fleet, _ = make_sweep(
        tmp_path, [dual, FakeRecipe("one")], [FakeModel("m1")], gateway=gateway
    )
    fleet.flaky_fleet_reads = 6  # the restart's early reads see one Spark reconnecting
    sweep.run()
    assert _status(sweep, "dual") == "passed"
    assert _status(sweep, "one") == "passed"


def test_a_spark_not_online_in_the_snapshot_is_a_wait_not_a_skip(
    tmp_path: Path, gateway: Gateway
) -> None:
    dual = FakeRecipe("dual", node_count=2)
    sweep, fleet, _ = make_sweep(tmp_path, [dual], [FakeModel("m1")], gateway=gateway)
    fleet.flaky_fleet_reads = 2  # preflight reads once, the first pass reads again
    sweep.preflight()
    sweep.refresh_catalog()  # the snapshot shows 1 of 2 enrolled online: a wait
    assert _status(sweep, "dual") == "pending"
    assert sweep.lanes_short(sweep.recipes["vonk-forge/dual"]) == 1
    sweep.refresh_catalog()  # the fleet is whole again: placeable
    assert _status(sweep, "dual") == "pending"
    assert sweep.lanes_short(sweep.recipes["vonk-forge/dual"]) == 0
    assert "reason" not in sweep.state.recipes["vonk-forge/dual"]


def test_old_state_with_fleet_size_skips_heals_on_the_next_pass(
    tmp_path: Path, gateway: Gateway
) -> None:
    dual = FakeRecipe("dual", node_count=2)
    sweep, _, _ = make_sweep(tmp_path, [dual], [FakeModel("m1")], gateway=gateway)
    sweep.state.entry("vonk-forge/dual").update(
        status="skipped",
        reason="not testable on this fleet: needs 2 Sparks, 1 usable",
    )  # as an older sweep wrote it: no reason_kind
    sweep.state.data["schema"] = 1
    sweep.state.save()
    again, _, _ = make_sweep(tmp_path, [dual], [FakeModel("m1")], gateway=gateway)
    again.run()
    assert _status(again, "dual") == "passed"


def test_a_skip_that_is_not_about_the_fleet_is_left_alone(
    tmp_path: Path, gateway: Gateway
) -> None:
    sweep, _, _ = make_sweep(
        tmp_path, [FakeRecipe("a")], [FakeModel("m1")], gateway=gateway
    )
    sweep.preflight()
    sweep.refresh_catalog()
    sweep.state.entry("vonk-forge/a").update(status="skipped", reason="owner said so")
    sweep.refresh_catalog()
    sweep.heal_fleet_skips()
    assert _status(sweep, "a") == "skipped"


def test_more_pin_candidates_than_the_contract_allows_are_capped(
    tmp_path: Path, gateway: Gateway, monkeypatch: pytest.MonkeyPatch
) -> None:
    limit = 5  # the contract's 64, scaled down so the fake fleet reaches it
    monkeypatch.setattr(prefetch, "PIN_PROFILE_MAX_ASSIGNMENTS", limit)
    recipes = [FakeRecipe(f"r{i}", (f"m{i}",)) for i in range(14)]
    models = [FakeModel(f"m{i}") for i in range(14)]
    sweep, fleet, clock = make_sweep(
        tmp_path,
        recipes,
        models,
        gateway=gateway,
        prefetch=PrefetchConfig(
            pin_profile=91, max_model_downloads=14, pins_per_tick=20
        ),
    )
    fleet.max_assignments = limit
    sizes: list[int] = []
    clock.hooks.append(
        lambda _t: sizes.append(len(fleet.profiles.get(91, {}).get("assignments", [])))
    )
    sweep.run()
    assert max(sizes) == limit  # filled to the limit, never past it
    assert sweep.prefetcher.pin_error is None
    assert sweep.prefetcher.pin_failures == 0
    assert {e["status"] for e in sweep.state.recipes.values()} == {"passed"}


def test_the_contract_limit_is_64() -> None:
    assert PIN_PROFILE_MAX_ASSIGNMENTS == 64


def test_the_pin_profile_is_counted_on_the_real_document_not_on_our_bookkeeping(
    tmp_path: Path, gateway: Gateway, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Untracked leftovers (a timed-out add the Controller applied, a lost state) and foreign
    assignments count against the contract limit: the submitted document never exceeds it."""

    limit = 6
    monkeypatch.setattr(prefetch, "PIN_PROFILE_MAX_ASSIGNMENTS", limit)
    recipes = [FakeRecipe(f"r{i}", (f"m{i}",)) for i in range(10)]
    models = [FakeModel(f"m{i}") for i in range(10)]
    sweep, fleet, clock = make_sweep(
        tmp_path,
        recipes,
        models,
        gateway=gateway,
        prefetch=PrefetchConfig(
            pin_profile=91, max_model_downloads=10, pins_per_tick=20
        ),
    )

    def assignment(name: str, key: str) -> dict[str, Any]:
        return {
            "recipe_selector": key,
            "spark_ids": ["spark-a"],
            "assignment_name": name,
            "desired_state": "installed",
        }

    fleet.max_assignments = limit
    fleet.profiles[91] = {
        "revision": 1,
        "latest": None,
        "labels": {SWEEP_LABEL[0]: SWEEP_LABEL[1]},
        "assignments": [assignment(f"keep-{i}", "vonk-forge/r0") for i in range(2)]
        + [assignment(f"pin-stale{i}", "vonk-forge/gone") for i in range(4)],
    }  # full at the limit, and none of it in the sweep's state
    sizes: list[int] = []
    clock.hooks.append(lambda _t: sizes.append(len(fleet.profiles[91]["assignments"])))
    sweep.run()
    assert max(sizes) <= limit
    assert sweep.prefetcher.pin_error is None
    names = {a["assignment_name"] for a in fleet.profiles[91]["assignments"]}
    assert {"keep-0", "keep-1"} <= names  # foreign assignments are never removed
    assert not any(n.startswith("pin-stale") for n in names)
    assert {e["status"] for e in sweep.state.recipes.values()} == {"passed"}


# ----------------------------------------------------------------------------
# The production deadlock: assets ready, fleet fit blocked by someone else's workload.
#
# The sweep once treated the library's cache state, fit or readiness as "download finished". While
# the owner's workload filled the Sparks nothing could ever look ready, downloads were requested
# again and again, and both lanes stayed idle.


OWNER = {
    "alias": "owner-glm",
    "recipe": "x",
    "run_id": "run-owner",
    "node_ids": ["spk_a", "spk_b"],
    "ready": True,
}


def _downloads(fleet) -> list[str]:
    return [c[2] for _, c in fleet.calls if c[:2] == ("recipe", "download")]


def test_a_finished_download_stands_even_when_the_library_still_says_not_cached(
    tmp_path: Path, gateway: Gateway
) -> None:
    recipes = [FakeRecipe("a", ("m1",)), FakeRecipe("b", ("m2",))]
    sweep, fleet, _ = make_sweep(
        tmp_path, recipes, [FakeModel("m1"), FakeModel("m2")], gateway=gateway
    )
    fleet.runs.append(dict(OWNER))
    fleet.library_lag = True  # the listing never catches up
    fleet.assessments = True  # and its advisory fit/readiness say blocked while the owner's workload runs
    assert sweep.run() == 0
    assert {e["status"] for e in sweep.state.recipes.values()} == {"passed"}
    assert sorted(_downloads(fleet)) == [
        "vonk-forge/a",
        "vonk-forge/b",
    ]  # each asked for exactly once
    assert all(
        r["alias"] != "owner-glm" for r in fleet.runs
    )  # the sweep took the fleet over to test


def test_a_cached_recipe_of_a_partly_fetched_model_runs_without_any_download(
    tmp_path: Path, gateway: Gateway
) -> None:
    """The livelock shape: the recipe row is cached, its model row never is (it uses a few
    files of a larger model), and nothing may be fetched for it."""
    recipes = [FakeRecipe("a", ("m1",), local="cached", partial_files=True)]
    sweep, fleet, _ = make_sweep(
        tmp_path, recipes, [FakeModel("m1", local="not_cached")], gateway=gateway
    )
    assert sweep.run() == 0
    assert sweep.state.recipes["vonk-forge/a"]["status"] == "passed"
    assert fleet.models["m1"].local == "not_cached"
    assert _downloads(fleet) == []


def _download_requests(fleet) -> list[tuple[Any, ...]]:
    return [
        c
        for _, c in fleet.calls
        if c[:2] in (("recipe", "download"), ("recipe", "retry"))
    ]


@pytest.mark.parametrize("state", ["none", "failed", "succeeded", "retired"])
def test_a_ready_recipe_never_gets_a_download_or_retry_request(
    tmp_path: Path, state: str
) -> None:
    """The row says cached, the model row never will: no download, no retry, in any history."""
    fake = FakeRecipe(
        "a",
        ("m1",),
        local="not_cached" if state == "failed" else "cached",
        partial_files=True,
        fail_download="invalid recipe input" if state == "failed" else None,
        fail_download_code="recipe.invalid_definition",
    )
    sweep, fleet, clock = make_sweep(
        tmp_path,
        [fake],
        [FakeModel("m1", local="not_cached")],
        prefetch=PrefetchConfig(pin_profile=None),
    )
    sweep.preflight()
    sweep.refresh_catalog()
    recipe = sweep.recipes[fake.key]
    if state == "failed":  # a real terminal receipt from the Controller
        sweep.prefetcher._request(recipe, "model")
        clock.sleep(fleet.download_seconds + 1)
        sweep.prefetcher._poll()
        assert sweep.state.downloads[recipe.key]["state"] == "failed"
        assert sweep.state.downloads[recipe.key]["operation_id"]
        sweep._schedule_retest(recipe.key, "scheduled-retest")
        fleet.recipes[recipe.key].local = "cached"
        fleet.recipes[recipe.key].fail_download = None
        sweep.refresh_catalog()
        recipe = sweep.recipes[fake.key]
    elif state != "none":
        sweep.state.downloads[recipe.key] = {
            "state": state,
            "kind": "model",
            "operation_id": "old",
            "done_at": clock.now(),
            "retry_at": 0,
            "next_check": 0,
        }
    assert recipe.local == "cached"
    before = len(_download_requests(fleet))
    clock.sleep(10**5)
    if state in ("none", "failed"):  # not vacuous: a cold recipe would be requested
        assert sweep.prefetcher._can_request(
            replace(recipe, local="not_cached"), clock.now()
        )
    sweep.prefetcher.tick(
        sweep.recipes,
        sweep.models,
        [recipe],
        sweep.sizes,
        sweep._present(),
        sweep.boost,
        sweep._cached_models(),
    )
    assert sweep.prefetcher.last_plans
    assert len(_download_requests(fleet)) == before


def test_a_cached_recipe_waiting_for_lanes_keeps_its_eviction_pin(
    tmp_path: Path,
) -> None:
    """Its model row is not_cached and nothing is active, yet its assets are on the NAS and
    untested: they must be protected while the recipe waits to be placed."""
    sweep, _, _ = make_sweep(
        tmp_path,
        [FakeRecipe("a", ("m1",), local="cached", partial_files=True)],
        [FakeModel("m1", local="not_cached")],
    )
    sweep.preflight()
    sweep.refresh_catalog()
    recipe = sweep.recipes["vonk-forge/a"]
    plans = sweep.prefetcher.plan_queue(
        [recipe], sweep.sizes, sweep._present(), sweep.boost
    )
    pins = sweep.prefetcher.desired_pins(plans, sweep.recipes, sweep._present())
    assert pins == [recipe.key]


def test_a_review_blocked_by_a_workload_that_is_back_clears_the_fleet_instead_of_failing_the_recipe(
    tmp_path: Path, gateway: Gateway
) -> None:
    sweep, fleet, clock = make_sweep(
        tmp_path, [FakeRecipe("a", memory=100 * GB)], [FakeModel("m1")], gateway=gateway
    )
    brought_back = []

    def owner_returns(
        now: float,
    ) -> None:  # a foreign workload reappears right after the takeover
        if sweep.state.data.get("took_over") and not brought_back and not fleet.runs:
            fleet.runs.append(dict(OWNER, memory=120 * GB))
            brought_back.append(now)

    clock.hooks.append(owner_returns)
    real = fleet._load

    def blocking_load(n, data, a):  # the review sees the foreign 120 GB and refuses
        if (
            "--review" in a
            and any(i["desired_state"] == "running" for i in data["assignments"])
            and any(r["alias"] == "owner-glm" for r in fleet.runs)
        ):
            return 2, {
                "allowed": False,
                **fleet.review_assignments(data),
                "effects": {"runs": []},
                "admission_decisions": [
                    {
                        "alias": "a",
                        "allowed": False,
                        "blockers": [
                            {
                                "code": "run-switch.resource.insufficient_capacity",
                                "detail": "memory",
                            }
                        ],
                    }
                ],
            }
        return real(n, data, a)

    fleet._load = blocking_load
    assert sweep.run() == 0
    assert (
        sweep.state.recipes["vonk-forge/a"]["status"] == "passed"
    )  # not a `review` failure


def test_a_state_file_with_finished_downloads_resumes_without_asking_again(
    tmp_path: Path, gateway: Gateway
) -> None:
    recipes = [FakeRecipe("a1", ("m1",)), FakeRecipe("a2", ("m1",), engine="sglang")]
    first, fleet, _ = make_sweep(
        tmp_path, recipes, [FakeModel("m1")], gateway=gateway, limit=0
    )

    first.refresh_catalog()
    first.state.downloads["vonk-forge/a1"] = {
        "accepted_content": AcceptedRequest(
            request_key="old-request", recipe=first.recipes["vonk-forge/a1"]
        ).model_dump(mode="json"),
        "state": "succeeded",
        "kind": "model",
        "attempt": 6,
        "done_at": fleet.clock.now(),
        "operation_id": "old",
    }
    fleet.library_lag = True  # and the library still says not cached, as in production
    first.state.save()
    sweep, _, _ = make_sweep(tmp_path, recipes, [FakeModel("m1")], fleet=fleet)
    assert sweep.run() == 0
    assert {e["status"] for e in sweep.state.recipes.values()} == {"passed"}
    assert _downloads(fleet) == [
        "vonk-forge/a2"
    ]  # the sibling pulled its image; a1 was not asked for again


SWAP_REFUSAL = {
    "allowed": False,
    "effects": {"runs": []},
    "admission_decisions": [
        {
            "alias": "a",
            "allowed": False,
            "blockers": [
                {
                    "code": "run-switch.resource.insufficient_swap",
                    "detail": "swap",
                },
                {"code": "run-switch.run_admission_blocked", "detail": "blocked"},
                {"code": "run.insufficient_swap", "detail": "swap"},
            ],
        }
    ],
}


def test_a_swap_shortfall_in_a_review_waits_instead_of_failing_the_recipe(
    tmp_path: Path, gateway: Gateway
) -> None:
    sweep, fleet, _clock = make_sweep(
        tmp_path, [FakeRecipe("a", memory=100 * GB)], [FakeModel("m1")], gateway=gateway
    )
    real = fleet._load
    refusals: list[tuple[str, ...]] = []

    def short_of_swap(n, data, a):
        if (
            "--review" in a
            and any(i["desired_state"] == "running" for i in data["assignments"])
            and len(refusals) < 2
        ):
            refusals.append(a)
            return 2, {**SWAP_REFUSAL, **fleet.review_assignments(data)}
        return real(n, data, a)

    fleet._load = short_of_swap
    assert sweep.run() == 0
    entry = sweep.state.recipes["vonk-forge/a"]
    assert entry["status"] == "passed"
    assert entry.get("attempts", 0) == 1  # only the real attempt
    assert len(refusals) == 2
    rows = [
        json.loads(line)
        for line in (tmp_path / "results.jsonl").read_text().splitlines()
    ]
    waits = [r for r in rows if r.get("status") == "waiting"]
    assert len(waits) >= 2
    assert {r.get("disposition") for r in waits} == {"wait"}
    assert not any(r.get("status") == "failed" for r in rows)
    assert not any(r.get("status") == "deferred" for r in rows)
    # no fleet clearing was requested for it
    assert not entry.get("review_freeing")
    assert not any("clearing the fleet" in str(r.get("reason")) for r in rows)


def test_a_pass_records_the_swap_each_spark_reported_and_the_declared_values(
    tmp_path: Path, gateway: Gateway
) -> None:
    recipe = FakeRecipe("a", memory=100 * GB, load_peak=110 * GB, minimum_swap=8 * GB)
    sweep, fleet, _clock = make_sweep(
        tmp_path, [recipe], [FakeModel("m1")], gateway=gateway
    )
    fleet.swap = {node_id: (64 * GB, 62 * GB) for node_id, _ in fleet.sparks[:1]}
    assert sweep.run() == 0
    rows = [
        json.loads(line)
        for line in (tmp_path / "results.jsonl").read_text().splitlines()
    ]
    memory = next(r["memory"] for r in rows if r.get("status") == "passed")
    assert memory["load_peak_bytes"] == 110 * GB
    assert memory["minimum_swap_bytes"] == 8 * GB
    reported = [n for n in memory["nodes"] if n["swap_total_bytes"] is not None]
    assert [(n["swap_total_bytes"], n["swap_used_bytes"]) for n in reported] == [
        (64 * GB, 2 * GB)
    ]
    assert all(
        n["swap_total_bytes"] is None and n["swap_used_bytes"] is None
        for n in memory["nodes"]
        if n not in reported
    )


def _refusal(
    *codes: str,
    reading: int | None = None,
    resolved: dict[str, Any] | None = None,
) -> tuple[int, dict[str, Any]]:
    """A review refusal with the blockers in the order given (the Controller sorts them).

    ``reading`` puts a live number in each detail, as the Controller's swap detail does.
    """
    return 2, {
        "allowed": False,
        **(resolved or {}),
        "effects": {"runs": []},
        "admission_decisions": [
            {
                "alias": "a",
                "allowed": False,
                "blockers": [
                    {
                        "code": c,
                        "detail": f"{c} detail"
                        + ("" if reading is None else f" {reading} in use"),
                    }
                    for c in codes
                ],
            }
        ],
    }


def _refuse_reviews(fleet, codes: tuple[str, ...], *, times: int | None) -> list[int]:
    """Refuse the first ``times`` lane reviews (every one for ``None``) with ``codes``."""
    real = fleet._load
    refusals: list[int] = []

    def refusing(n, data, a):
        if (
            "--review" in a
            and any(i["desired_state"] == "running" for i in data["assignments"])
            and (times is None or len(refusals) < times)
        ):
            refusals.append(1)
            return _refusal(*codes, resolved=fleet.review_assignments(data))
        return real(n, data, a)

    fleet._load = refusing
    return refusals


def _rows(tmp_path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in (tmp_path / "results.jsonl").read_text().splitlines()
    ]


def _waits_then_admits(
    tmp_path: Path, gateway: Gateway, codes: tuple[str, ...]
) -> None:
    sweep, fleet, _ = make_sweep(
        tmp_path, [FakeRecipe("a", memory=100 * GB)], [FakeModel("m1")], gateway=gateway
    )
    refusals = _refuse_reviews(fleet, codes, times=2)
    assert sweep.run() == 0
    entry = sweep.state.recipes["vonk-forge/a"]
    assert entry["status"] == "passed"
    assert entry.get("attempts", 0) == 1  # only the real attempt
    assert len(refusals) == 2
    rows = _rows(tmp_path)
    waits = [r for r in rows if r.get("status") == "waiting"]
    assert len(waits) >= 2
    assert {r.get("disposition") for r in waits} == {"wait"}
    assert not any(r.get("status") in ("failed", "deferred") for r in rows)
    assert not entry.get("review_freeing")
    assert not any("clearing the fleet" in str(r.get("reason")) for r in rows)


def test_a_review_blocked_by_a_stopping_run_waits_instead_of_ending_the_recipe(
    tmp_path: Path, gateway: Gateway
) -> None:
    _waits_then_admits(
        tmp_path,
        gateway,
        ("resource.resident_usage_unknown", "run-switch.run_admission_blocked"),
    )


@pytest.mark.parametrize(
    "codes",
    [
        ("node.gpu_requires_reset", "run-switch.run_admission_blocked"),
        ("run-switch.run_admission_blocked", "run.stale_inventory"),
        ("run-switch.resource.insufficient_reservation_budget",),
        ("run-switch.resource.capacity_unknown",),
    ],
)
def test_a_review_blocker_the_sweep_cannot_clear_waits_whatever_leads(
    tmp_path: Path, gateway: Gateway, codes: tuple[str, ...]
) -> None:
    _waits_then_admits(tmp_path, gateway, codes)


def test_a_memory_shortfall_behind_the_wrapper_takes_the_capacity_path(
    tmp_path: Path, gateway: Gateway
) -> None:
    sweep, fleet, _ = make_sweep(
        tmp_path, [FakeRecipe("a", memory=100 * GB)], [FakeModel("m1")], gateway=gateway
    )
    refusals = _refuse_reviews(
        fleet, ("run-switch.run_admission_blocked", "run.insufficient_memory"), times=1
    )
    assert sweep.run() == 0
    entry = sweep.state.recipes["vonk-forge/a"]
    assert entry["status"] == "passed"
    assert len(refusals) == 1
    assert entry["review_freeing"] == 1
    assert any(
        "clearing the fleet and trying again" in str(r.get("reason"))
        for r in _rows(tmp_path)
    )


@pytest.mark.parametrize("reverse", [False, True])
def test_a_final_word_decides_in_any_order(
    tmp_path: Path, gateway: Gateway, reverse: bool
) -> None:
    codes = (
        "run-switch.resource.demand_exceeds_capacity",
        "run-switch.resource.insufficient_swap",
    )
    sweep, fleet, _ = make_sweep(
        tmp_path, [FakeRecipe("a", memory=100 * GB)], [FakeModel("m1")], gateway=gateway
    )
    _refuse_reviews(fleet, codes[::-1] if reverse else codes, times=None)
    sweep.run()
    entry = sweep.state.recipes["vonk-forge/a"]
    assert entry["status"] == "deferred"
    assert entry["attempts"] == 1
    assert entry["code"] == "run-switch.resource.demand_exceeds_capacity"
    ended = [r for r in _rows(tmp_path) if r.get("status") == "deferred"]
    assert ended
    assert {r.get("disposition") for r in ended} == {"fail"}


@pytest.mark.parametrize("live_reading", [False, True])
def test_a_long_review_wait_escalates_and_clears_when_the_review_admits(
    tmp_path: Path, gateway: Gateway, live_reading: bool
) -> None:

    codes = ("resource.resident_usage_unknown", "run-switch.run_admission_blocked")
    sweep, fleet, clock = make_sweep(
        tmp_path,
        [FakeRecipe("a", memory=100 * GB), FakeRecipe("b", memory=100 * GB)],
        [FakeModel("m1")],
        gateway=gateway,
    )
    start = clock.now()
    window = sweep.cfg.idle_alert_seconds
    real = fleet._load
    alerts: list[str] = []

    def refuse_until_late(n, data, a):
        if (
            "--review" in a
            and any(i["desired_state"] == "running" for i in data["assignments"])
            and clock.now() < start + window + 120
        ):
            return _refusal(
                *codes,
                reading=int(clock.now()) if live_reading else None,
                resolved=fleet.review_assignments(data),
            )
        return real(n, data, a)

    def observe(now: float) -> None:
        alerts.extend(
            a for a in build_status(sweep)["alerts"] if a.startswith("ESCALATION")
        )

    fleet._load = refuse_until_late
    clock.hooks.append(observe)
    assert sweep.run() == 0
    assert any(
        "review-wait:resource.resident_usage_unknown" in a
        and "resource.resident_usage_unknown detail" in a
        for a in alerts
    ), alerts
    assert {e["status"] for e in sweep.state.recipes.values()} == {"passed"}
    assert not any(
        source.startswith("review-wait") for source in sweep.state.data["infra"]
    )
    assert not [a for a in build_status(sweep)["alerts"] if a.startswith("ESCALATION")]
    assert not any(e.get("review_watch") for e in sweep.state.recipes.values())


def _resume_with_stored(tmp_path: Path, gateway: Gateway, code: str):
    recipe = FakeRecipe("a", memory=100 * GB)
    first, fleet, _ = make_sweep(tmp_path, [recipe], [FakeModel("m1")], gateway=gateway)
    first.refresh_catalog()
    first.state.entry(recipe.key).update(
        status="deferred",
        phase="review",
        failure_class="fit",
        code=code,
        attempts=1,
        verdict_identity=content_identity(first.recipes[recipe.key]).model_dump(
            mode="json"
        ),
    )
    first.state.save()
    resumed, _, _ = make_sweep(tmp_path, [recipe], [FakeModel("m1")], fleet=fleet)
    return resumed, recipe


def test_a_stored_fit_outcome_on_a_controller_wait_reopens_and_passes(
    tmp_path: Path, gateway: Gateway
) -> None:
    resumed, recipe = _resume_with_stored(
        tmp_path, gateway, "run-switch.resource.insufficient_swap"
    )
    assert resumed.run() == 0
    assert resumed.state.recipes[recipe.key]["status"] == "passed"


def test_a_stored_fit_outcome_on_a_final_word_stays_deferred(
    tmp_path: Path, gateway: Gateway
) -> None:
    resumed, recipe = _resume_with_stored(
        tmp_path, gateway, "run-switch.resource.demand_exceeds_capacity"
    )
    resumed.refresh_catalog()
    resumed.requeue_uncertain()
    assert resumed.state.recipes[recipe.key]["status"] == "deferred"


def test_a_busy_lane_between_reviews_does_not_restart_a_long_waits_window(
    tmp_path: Path, gateway: Gateway
) -> None:
    sweep, _, clock = make_sweep(
        tmp_path, [FakeRecipe("a")], [FakeModel("m1")], gateway=gateway
    )
    sweep.refresh_catalog()
    placement = policy.Placement(sweep.recipes["vonk-forge/a"], ("spk_a",))
    aliases = {sweep._alias(placement.recipe): placement}
    code = "run-switch.resource.insufficient_swap"
    start = clock.now()
    for step in range(int(sweep.cfg.idle_alert_seconds // 30) + 3):
        _, document = _refusal(code, reading=step)
        sweep.state.slots.clear()
        if step % 2:  # back-to-back lanes: another lane is smoking on this review
            sweep.state.slots["other"] = {"phase": "smoking"}
        sweep._blocked(document, aliases, [placement], clock.now())
        clock.t += 30
    assert clock.now() - start > sweep.cfg.idle_alert_seconds
    assert f"review-wait:{code}" in sweep.state.data["infra"]

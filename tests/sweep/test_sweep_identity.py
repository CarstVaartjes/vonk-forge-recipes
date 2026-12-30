"""Identity and evidence: the bytes that run, the accepted image, measured memory, releases."""

from __future__ import annotations

import json
import shutil
from concurrent.futures import Future
from dataclasses import replace
from datetime import UTC, datetime
from functools import reduce
from pathlib import Path
from typing import Any

import pytest
from repo_root import FIXTURES
from sweep_fakes import GB, FakeModel, FakeRecipe, Gateway, make_definitions, make_sweep
from test_sweep_scheduling import recipe as policy_recipe

from recipe_tooling.qualification import documents
from recipe_tooling.qualification.documents import ROOT
from recipe_tooling.qualification.evidence_store import merge_evidence, read_evidence
from recipe_tooling.qualification.memory_need.constants import TOTAL_BYTES
from recipe_tooling.qualification.memory_need.evidence import vllm_budget_bytes
from recipe_tooling.qualification.recipe_source import read_recipe_document
from spark_sweep import memory, policy
from spark_sweep.catalog import parse_recipe
from spark_sweep.catalog_contract import RuntimeImageIdentity
from spark_sweep.cli import main
from spark_sweep.identity import IdentityReason, content_identity, verdict_matches
from spark_sweep.lifecycle import RecipeStatus, RetestReason
from spark_sweep.qualification import backfill, from_history, history_evidence
from spark_sweep.sweep_contract import WorkloadFailureCode
from spark_sweep.sweep_support import RETEST_SECONDS
from spark_sweep.vonkctl import Vonkctl
from vonk_forge_contracts import (
    QualificationMeasuredRoleMemory,
    RecipeDefinition,
    RecipeQualificationEvidence,
)

# ----------------------------------------------------------------------------
# Verdicts and cache reuse certify the accepted runtime, independently of recipe JSON.


@pytest.fixture
def gateway():
    gateway = Gateway()
    yield gateway
    gateway.stop()


def test_failed_verdict_requeues_when_only_the_published_image_changes(
    tmp_path: Path, gateway: Gateway
) -> None:
    fake = FakeRecipe(
        "runtime",
        digests=("d" * 64,),
        content="e" * 64,
        fail_load="runtime_process_exited: exit_cause=bad_arguments exception=runtime exited",
        fail_phase="start",
    )
    sweep, fleet, _ = make_sweep(
        tmp_path, [fake], [FakeModel("d" * 64)], gateway=gateway
    )
    original_row = fleet._recipe_row
    image = {
        "build_key": "a" * 64,
        "reference": "ghcr.io/test/runtime@sha256:" + "b" * 64,
    }

    def row(r):
        return {**original_row(r), "prebuilt_image": dict(image)}

    fleet._recipe_row = row
    sweep.run()
    entry = sweep.state.entry(fake.key)
    assert entry["status"] == RecipeStatus.FAILED
    again, _, _ = make_sweep(tmp_path, [fake], [FakeModel("d" * 64)], fleet=fleet)
    again.refresh_catalog()
    assert again.state.entry(fake.key)["status"] == RecipeStatus.FAILED
    image["reference"] = "ghcr.io/test/runtime@sha256:" + "c" * 64
    fake.fail_load = None
    again.refresh_catalog()
    entry = again.state.entry(fake.key)
    assert entry["status"] == RecipeStatus.PENDING
    assert entry["requeued_because"] == RetestReason.FAILED_OLDER_REVISION
    assert again.run() == 0
    entry = again.state.entry(fake.key)
    assert entry["status"] == RecipeStatus.PASSED
    assert entry["content_sha256"] == "e" * 64
    assert (
        entry["verdict_identity"]["runtime_image"]["image_digest"]
        == "sha256:" + "c" * 64
    )
    rows = [
        json.loads(line)
        for line in (tmp_path / "results.jsonl").read_text().splitlines()
    ]
    passed = next(row for row in rows if row["status"] == RecipeStatus.PASSED)
    assert passed["verdict_identity"] == entry["verdict_identity"]
    previous = entry["previous"]["verdict_identity"]
    assert previous["runtime_image"]["image_digest"] == "sha256:" + "b" * 64
    report = json.loads((tmp_path / "report.json").read_text())
    assert report["recipes"][0]["verdict_identity"] == entry["verdict_identity"]
    status = json.loads((tmp_path / "status.json").read_text())
    assert status["verdict_identities"][fake.key] == entry["verdict_identity"]
    assert "sha256:" + "c" * 64 in (tmp_path / "report.md").read_text()


def test_image_projection_reads_signed_pin_and_ignores_registry_alias():
    row = {
        "selector": "vonk-forge/runtime",
        "projected": {},
        "prebuilt_image": {
            "build_key": "a" * 64,
            "reference": "ghcr.io/test/runtime@sha256:" + "b" * 64,
        },
    }
    first = parse_recipe(row)
    assert first is not None
    assert first.runtime_image is not None
    assert first.runtime_image.build_key == "a" * 64
    row = {
        **row,
        "prebuilt_image": {
            "build_key": "a" * 64,
            "reference": "mirror.test/runtime@sha256:" + "b" * 64,
        },
    }
    second = parse_recipe(row)
    assert second is not None
    assert second.runtime_image == first.runtime_image


def test_changed_content_is_ordered_newest_first():
    newest = policy_recipe("z-newest", updated_at="2026-10-21", artifact_bytes=80)
    older = policy_recipe("a-older", updated_at="2026-10-20", artifact_bytes=1)
    recipes = {item.key: item for item in [older, newest]}
    plans = [policy.GroupPlan(frozenset({"m"}), tuple(recipes), 0)]
    assert policy.order_queue(
        plans, recipes, ready=set(recipes), sizes={}, refreshed=set(recipes)
    ) == [newest.key, older.key]


def test_history_evidence_keeps_verdicts_for_different_images():

    first = policy_recipe(
        "runtime",
        content_sha256="e" * 64,
        model_digests=("f" * 64,),
        runtime_image=RuntimeImageIdentity(
            build_key="a" * 64, image_digest="sha256:" + "b" * 64
        ),
    )
    second = replace(
        first,
        runtime_image=RuntimeImageIdentity(
            build_key="c" * 64, image_digest="sha256:" + "d" * 64
        ),
    )
    rows = [
        {
            "recipe": item.key,
            "step": "smoke",
            "recorded_at": "2026-10-21T00:00:00Z",
            "status": RecipeStatus.PASSED,
            "content_sha256": item.content_sha256,
            "verdict_identity": content_identity(item).model_dump(mode="json"),
        }
        for item in (first, second)
    ]
    evidence = [history_evidence(row) for row in rows]
    merged = reduce(merge_evidence, (item for item in evidence if item))
    assert {
        r.identity.runtime_image and r.identity.runtime_image.image_digest
        for r in merged.records
    } == {
        "sha256:" + "b" * 64,
        "sha256:" + "d" * 64,
    }


def test_a_verdict_still_matches_its_image_under_a_new_build_key():
    image = RuntimeImageIdentity(build_key="a" * 64, image_digest="sha256:" + "b" * 64)
    first = policy_recipe("runtime", content_sha256="e" * 64, runtime_image=image)
    entry = {"verdict_identity": content_identity(first).model_dump(mode="json")}
    adopted = replace(
        first, runtime_image=image.model_copy(update={"build_key": "c" * 64})
    )
    rebuilt = replace(
        first,
        runtime_image=RuntimeImageIdentity(
            build_key="c" * 64, image_digest="sha256:" + "d" * 64
        ),
    )
    assert verdict_matches(entry, adopted)
    assert not verdict_matches(entry, rebuilt)


# ----------------------------------------------------------------------------
# Evidence binds to the bytes that run: the review's revision is checked before any load.


OOM = (
    "runtime_process_exited: exit_cause=oom_killed exception=CUDA error: out of memory"
)


def _rows(path: Path) -> list[dict[str, Any]]:
    return [json.loads(x) for x in (path / "results.jsonl").read_text().splitlines()]


def _loads(sweep, calls) -> list[Any]:
    return [
        command
        for profile, command in calls
        if profile == sweep.cfg.sweep_profile
        and command[:2] == ("profile", "load")
        and "--yes" in command
    ]


def test_a_review_binding_another_revision_submits_no_load_and_waits_paced(
    tmp_path: Path,
) -> None:
    fake = FakeRecipe("drift", local="cached")
    sweep, fleet, clock = make_sweep(
        tmp_path, [fake], [FakeModel("m1", local="cached")]
    )
    sweep.preflight()
    sweep.refresh_catalog()
    assert sweep._take_over(clock.now())
    fleet.review_revisions[fake.key] = "rev-reverted"
    recipe = sweep.recipes[fake.key]
    before = len(fleet.calls)
    delays = []
    for _ in range(2):
        sweep._apply([policy.Placement(recipe, ("spk_a",))], clock.now())
        delays.append(sweep.state.entry(fake.key)["not_before"] - clock.now())
    assert not _loads(sweep, fleet.calls[before:])
    assert fake.key not in sweep.state.slots
    rows = [r for r in _rows(tmp_path) if r["step"] == "identity"]
    assert [(r["status"], r["blame"], r["code"]) for r in rows] == [
        ("waiting", "platform", policy.REVISION_MISMATCH)
    ] * 2
    assert rows[0]["evidence"]["reviewed_revision"] == "rev-reverted"
    assert delays[1] > delays[0]  # repeats back off instead of reloading every delay
    assert not sweep.qualification_evidence.get(fake.key)


def test_a_blocked_review_binding_another_revision_records_no_verdict(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = FakeRecipe("drift", memory=500 * GB, local="cached")
    sweep, fleet, clock = make_sweep(
        tmp_path, [fake], [FakeModel("m1", local="cached")]
    )
    sweep.preflight()
    sweep.refresh_catalog()
    assert sweep._take_over(clock.now())
    fleet.review_revisions[fake.key] = "rev-reverted"
    blocked = []
    monkeypatch.setattr(sweep, "_blocked", lambda *a: blocked.append(a))
    before = len(fleet.calls)
    sweep._apply([policy.Placement(sweep.recipes[fake.key], ("spk_a",))], clock.now())
    review = [c for _, c in fleet.calls[before:] if "--review" in c]
    assert review
    assert not blocked  # the revision is judged before any verdict on the review
    assert [r["step"] for r in _rows(tmp_path)] == ["identity"]
    assert not sweep.qualification_evidence.get(fake.key)


def test_a_review_naming_no_revision_waits_and_loads_nothing(tmp_path: Path) -> None:
    fake = FakeRecipe("silent", local="cached")
    sweep, fleet, clock = make_sweep(
        tmp_path, [fake], [FakeModel("m1", local="cached")]
    )
    sweep.preflight()
    sweep.refresh_catalog()
    assert sweep._take_over(clock.now())
    fleet.review_revisions[fake.key] = None
    before = len(fleet.calls)
    sweep._apply([policy.Placement(sweep.recipes[fake.key], ("spk_a",))], clock.now())
    assert not _loads(sweep, fleet.calls[before:])
    assert fake.key not in sweep.state.slots
    assert (
        sweep._review_transport_source(sweep.recipes[fake.key])
        in (sweep.state.data["infra"])
    )
    assert not (tmp_path / "results.jsonl").exists()  # an unreadable reply is no result


@pytest.mark.parametrize("fails", [False, True])
def test_a_matching_review_runs_and_records_evidence_even_when_the_load_fails(
    tmp_path: Path, gateway: Gateway, fails: bool
) -> None:
    fake = FakeRecipe(
        "fine",
        ("1" * 64,),
        content="c" * 64,
        fail_load=OOM if fails else None,
        fail_phase="start",
    )
    sweep, _, _ = make_sweep(tmp_path, [fake], [FakeModel("1" * 64)], gateway=gateway)
    sweep.run()
    smoke = [r for r in _rows(tmp_path) if r["step"] == "smoke"]
    assert smoke
    assert {r["ran_revision"] for r in smoke} == {f"rev-{fake.content}"}
    assert sweep.qualification_evidence[fake.key].records
    assert "revision_mismatches" not in sweep.state.entry(fake.key)


def test_a_row_whose_run_differs_from_its_identity_is_never_evidence(
    tmp_path: Path, gateway: Gateway
) -> None:
    fake = FakeRecipe("fine", ("1" * 64,), content="c" * 64)
    sweep, _, _ = make_sweep(tmp_path, [fake], [FakeModel("1" * 64)], gateway=gateway)
    sweep.run()
    passed = next(r for r in _rows(tmp_path) if r["step"] == "smoke")
    assert from_history(passed) is not None
    assert from_history({k: v for k, v in passed.items() if k != "ran_revision"})
    wrong = {**passed, "ran_revision": "rev-reverted"}
    assert from_history(wrong) is None
    # The publisher backfill reads the same log rows.
    history = tmp_path / "wrong.jsonl"
    history.write_text(json.dumps(wrong) + "\n")
    result = backfill([history], tmp_path)
    assert (result.read, result.imported) == (1, 0)
    # A restart replays the log through the same reader.
    restart = tmp_path / "restart"
    restart.mkdir()
    (restart / "results.jsonl").write_text(json.dumps(wrong) + "\n")
    again, _, _ = make_sweep(restart, [fake], [FakeModel("1" * 64)])
    assert not again.qualification_evidence.get(fake.key)


# ----------------------------------------------------------------------------
# A sweep pass writes what it measured into its evidence table; nothing is guessed.


SINGLE = documents.recipe("agents-a1-nvfp4-r0b0tlab-vllm-single")


# As the Controller's technical detail shows it: the canonical definition.
DOCUMENT = SINGLE.model_dump(mode="json", by_alias=True)


DUAL = documents.recipe("qwen3-6-35b-a3b-fp8-eugr-vllm-dual")


ALIAS = "served"


RAN = "a" * 64


def observed(*nodes: tuple[str, int, bool]) -> dict[str, Any]:
    return {
        "declared_bytes": 1,
        "nodes": [
            {"node_id": node, "used_bytes": used, "alone": alone}
            for node, used, alone in nodes
        ],
    }


def application(*placements: tuple[str, str], choices: dict[str, str] | None = None):
    return {
        "progress": {
            "intended_profile": {
                "assignments": [
                    {"nodes": []},  # an assignment without an alias is not this run
                    {
                        "alias": ALIAS,
                        "nodes": [
                            {"node_id": node, "role": role} for node, role in placements
                        ],
                        "option_choices": choices or {},
                    },
                ]
            }
        }
    }


def row(role: str, used: int, budget: int | None, content: str = RAN):
    return QualificationMeasuredRoleMemory(
        content_sha256=content, role=role, steady_bytes=used, budget_bytes=budget
    )


def test_the_budget_is_the_launchs_own_utilization_share() -> None:
    budget = vllm_budget_bytes(SINGLE)
    assert budget == pytest.approx(0.70 * TOTAL_BYTES, abs=1)


def test_each_declared_role_keeps_the_largest_use_of_sparks_it_had_alone() -> None:
    budget = vllm_budget_bytes(DUAL)
    rows = memory.measurement(
        observed(
            ("n1", 90 * GB, True),
            ("n2", 80 * GB, True),
            ("n3", 99 * GB, False),
            ("n4", 70 * GB, True),
        ),
        application(
            ("n1", "worker"),
            ("n2", "worker"),
            ("n3", "entrypoint"),
            ("n4", "unresolved"),
        ),
        ALIAS,
        DUAL,
        RAN,
    )
    assert rows == (row("worker", 90 * GB, budget),)


def test_the_budget_follows_the_option_choices_that_ran() -> None:
    choices = {"speculation": "native-mtp"}
    [measured] = memory.measurement(
        observed(("n1", GB, True)),
        application(("n1", "entrypoint"), choices=choices),
        ALIAS,
        DUAL,
        RAN,
    )
    assert measured.budget_bytes == vllm_budget_bytes(DUAL.with_option_choices(choices))


def test_a_choice_with_its_own_memory_block_is_not_measured() -> None:
    recipe = RecipeDefinition.model_validate_json(
        (
            ROOT
            / "contracts/src/vonk_forge_contracts/examples/recipe-option-memory.json"
        ).read_text()
    )
    sample = observed(("n1", 90 * GB, True))
    assert (
        memory.measurement(
            sample,
            application(("n1", "entrypoint"), choices={"vision": "images"}),
            ALIAS,
            recipe,
            RAN,
        )
        == ()
    )
    [default_row] = memory.measurement(
        sample,
        application(("n1", "entrypoint"), choices={"vision": "text-only"}),
        ALIAS,
        recipe,
        RAN,
    )
    assert default_row.role == "entrypoint"
    assert default_row.steady_bytes == 90 * GB


@pytest.mark.parametrize(
    ("sample", "placed", "recipe"),
    [
        (None, application(("n1", "entrypoint")), SINGLE),
        (observed(("n1", GB, False)), application(("n1", "entrypoint")), SINGLE),
        (observed(("n1", GB, True)), application(("n9", "entrypoint")), SINGLE),
        (observed(("n1", GB, True)), {"progress": {}}, SINGLE),
        (observed(("n1", GB, True)), application(("n1", "entrypoint")), None),
        (
            observed(("n1", GB, True)),
            application(("n1", "entrypoint"), choices={"no-such-option": "x"}),
            SINGLE,
        ),
    ],
)
def test_what_cannot_be_told_apart_is_not_measured(sample, placed, recipe) -> None:
    assert memory.measurement(sample, placed, ALIAS, recipe, RAN) == ()


@pytest.mark.parametrize("error", [ValueError, TypeError, ArithmeticError])
def test_a_budget_that_cannot_be_computed_is_not_measured(
    monkeypatch: pytest.MonkeyPatch, error: type[Exception]
) -> None:
    """E.g. a utilization bound to a knob: argument_value raises; the pass stands."""

    def broken(_recipe: object) -> int:
        raise error("no declared value")

    monkeypatch.setattr(memory, "vllm_budget_bytes", broken)
    sample, placed = observed(("n1", GB, True)), application(("n1", "entrypoint"))
    assert memory.measurement(sample, placed, ALIAS, SINGLE, RAN) == ()


def test_only_the_document_of_the_content_that_ran_gives_the_budget() -> None:
    detail = {"identity": {"content_sha256": RAN}, "document": DOCUMENT}
    assert memory.ran_recipe(detail, RAN) == SINGLE
    assert memory.ran_recipe(detail, "b" * 64) is None
    assert memory.ran_recipe({"error": "not found"}, RAN) is None


def history(**extra: Any) -> dict[str, Any]:
    return {
        "recipe": "vonk-forge/example",
        "step": "smoke",
        "status": "passed",
        "recorded_at": datetime(2026, 11, 4, tzinfo=UTC).isoformat(),
        "content_sha256": RAN,
        "node_count": 1,
        **extra,
    }


MEASURED = row("entrypoint", 97 * GB, 91 * GB)


def test_a_pass_row_puts_its_measurement_in_the_table() -> None:
    evidence = history_evidence(
        history(measured_memory=[MEASURED.model_dump(mode="json")])
    )
    assert evidence is not None
    assert evidence.measured_memory == (MEASURED,)
    assert len(evidence.records) == 1


def test_rows_without_a_measurement_publish_the_same_evidence() -> None:
    """Old rows are "not measured": republishing them never changes a file."""
    evidence = history_evidence(history())
    assert evidence is not None
    assert evidence.measured_memory == ()
    assert "measured_memory" not in evidence.model_dump(mode="json", exclude_none=True)


def test_a_failed_row_measures_nothing() -> None:
    evidence = history_evidence(
        history(status="failed", measured_memory=[MEASURED.model_dump(mode="json")])
    )
    assert evidence is not None
    assert evidence.measured_memory == ()


def test_the_same_content_and_role_merge_to_the_conservative_side() -> None:
    def table(*rows: QualificationMeasuredRoleMemory) -> RecipeQualificationEvidence:
        return RecipeQualificationEvidence(
            recipe_key="vonk-forge/example", measured_memory=rows
        )

    other = row("entrypoint", GB, None, content="b" * 64)
    merged = merge_evidence(
        table(row("entrypoint", 90 * GB, 80 * GB)),
        table(row("entrypoint", 95 * GB, 85 * GB), other),
    )
    assert merged.measured_memory == (row("entrypoint", 95 * GB, 80 * GB), other)
    unbudgeted = merge_evidence(
        merged, table(row("entrypoint", GB, None), row("worker", GB, 1))
    )
    assert unbudgeted.measured_memory == (
        row("entrypoint", 95 * GB, None),
        row("worker", GB, 1),
        other,
    )


def smoke_row(tmp_path: Path) -> dict[str, Any]:
    [smoke] = [
        json.loads(line)
        for line in (tmp_path / "results.jsonl").read_text().splitlines()
        if json.loads(line).get("step") == "smoke"
    ]
    return smoke


@pytest.mark.parametrize("shown", [True, False])
def test_a_sweep_pass_records_the_measured_memory(
    tmp_path: Path, gateway: Gateway, shown: bool
) -> None:
    fake = FakeRecipe(
        "a",
        memory=100 * GB,
        observed_memory=93 * GB,
        content=RAN,
        detail=DOCUMENT if shown else None,
    )
    sweep, _, _ = make_sweep(tmp_path, [fake], [FakeModel("m1")], gateway=gateway)
    sweep.run()
    assert sweep.state.recipes["vonk-forge/a"]["status"] == "passed"
    smoke = smoke_row(tmp_path)
    if not shown:
        assert "measured_memory" not in smoke
        return
    assert smoke["measured_memory"] == [
        {
            "content_sha256": fake.content,
            "role": "entrypoint",
            # What the Spark held (the fake's 4 GB OS share included), never the declaration.
            "steady_bytes": 97 * GB,
            "budget_bytes": vllm_budget_bytes(SINGLE),
        }
    ]


def test_a_measurement_that_raises_never_costs_the_pass(
    tmp_path: Path, gateway: Gateway, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(_recipe: object) -> int:
        raise ValueError("gpu-memory-utilization has no declared value")

    monkeypatch.setattr(memory, "vllm_budget_bytes", broken)
    fake = FakeRecipe("a", observed_memory=GB, content=RAN, detail=DOCUMENT)
    sweep, _, _ = make_sweep(tmp_path, [fake], [FakeModel("m1")], gateway=gateway)
    sweep.run()
    assert sweep.state.recipes["vonk-forge/a"]["status"] == "passed"
    smoke = smoke_row(tmp_path)
    assert smoke["status"] == "passed"
    assert "measured_memory" not in smoke


def test_a_job_recipe_is_never_measured_its_sample_is_taken_after_the_job() -> None:
    job = documents.recipe("ltx-2-19b-distilled-diffusers-single")
    assert job.settings.kind == "job"
    assert (
        memory.measurement(
            observed(("n1", GB, True)),
            application(("n1", "entrypoint")),
            ALIAS,
            job,
            RAN,
        )
        == ()
    )


def test_a_job_pass_row_replayed_through_backfill_adds_no_measured_rows(
    tmp_path: Path,
) -> None:

    (tmp_path / "recipes").mkdir()
    for slug in (
        "ltx-2-19b-distilled-diffusers-single",
        "agents-a1-nvfp4-r0b0tlab-vllm-single",
    ):
        published = read_recipe_document(ROOT / "recipes" / f"{slug}.json")
        (tmp_path / "recipes" / f"{slug}.json").write_text(json.dumps(published))
    log = tmp_path / "results.jsonl"
    keys = {
        "job": "vonk-forge/ltx-2-19b-distilled-diffusers-single",
        "serving": "vonk-forge/agents-a1-nvfp4-r0b0tlab-vllm-single",
    }
    log.write_text(
        "\n".join(
            json.dumps(
                history(
                    recipe=key,
                    measured_memory=[
                        row("entrypoint", 5 * GB, None).model_dump(mode="json")
                    ],
                )
            )
            for key in keys.values()
        )
    )
    assert backfill([log], tmp_path).imported == 2
    assert read_evidence(tmp_path, keys["job"]).measured_memory == ()
    assert len(read_evidence(tmp_path, keys["serving"]).measured_memory) == 1


def test_backfill_decides_each_recipe_once_however_many_rows_it_reads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:

    slug = "ltx-2-19b-distilled-diffusers-single"
    (tmp_path / "recipes").mkdir()
    shutil.copy(ROOT / "recipes" / f"{slug}.json", tmp_path / "recipes")
    parsed = []
    parse = documents.recipe
    monkeypatch.setattr(
        documents, "recipe", lambda *args: parsed.append(args) or parse(*args)
    )
    log = tmp_path / "results.jsonl"
    rows = [
        history(
            recipe=f"vonk-forge/{slug}",
            recorded_at=datetime(2026, 11, 4, 0, minute, tzinfo=UTC).isoformat(),
            measured_memory=[row("entrypoint", 5 * GB, None).model_dump(mode="json")],
        )
        for minute in range(5)
    ]
    log.write_text("\n".join(json.dumps(item) for item in rows))
    assert backfill([log], tmp_path).imported == 5
    assert len(parsed) == 1


# ----------------------------------------------------------------------------
# Observed owner changes schedule scoped recovery; publication owns no runtime fact.


OLD, NEW = "1" * 40, "2" * 40


IMAGE_BUG = "runtime image no longer matches the approved recipe"


def _lines(path: Path) -> list[dict[str, Any]]:
    return [json.loads(x) for x in path.read_text().splitlines()]


def _entry(sweep, slug: str) -> dict[str, Any]:
    return sweep.state.recipes[f"vonk-forge/{slug}"]


def _failing_set() -> tuple[list[FakeRecipe], list[FakeModel]]:
    recipes = [
        FakeRecipe(
            "image-bug",
            ("1" * 64,),
            content="c" * 64,
            fail_load=IMAGE_BUG,
            fail_phase="runtime-install",
        ),
        FakeRecipe(
            "corrupt",
            ("2" * 64,),
            content="c" * 64,
            fail_download="sha256 mismatch for model-00001.safetensors",
            fail_download_code="model.digest_mismatch",
        ),
        FakeRecipe("policy", ("3" * 64,), content="c" * 64, fail_download="policy"),
        FakeRecipe(
            "oom",
            ("4" * 64,),
            content="c" * 64,
            fail_load="runtime_process_exited: exit_cause=oom_killed exception=CUDA error: out of memory",
            fail_phase="start",
        ),
        FakeRecipe("fine", ("5" * 64,), content="c" * 64),
    ]
    return recipes, [FakeModel(str(i) * 64) for i in range(1, 6)]


def _deployed_api(fleet, source: str) -> None:
    fleet.api_source_sha = source


def test_accepted_publication_is_not_a_deployed_fix_or_a_retest(
    tmp_path: Path, gateway: Gateway
) -> None:
    recipe = FakeRecipe("image-bug", fail_load=IMAGE_BUG)
    sweep, fleet, _ = make_sweep(tmp_path, [recipe], [FakeModel("m1")], gateway=gateway)
    _deployed_api(fleet, OLD)
    fleet.release_sha = OLD
    sweep.run()
    previous = dict(_entry(sweep, "image-bug"))
    fleet.release_sha = NEW
    fleet.recipes[recipe.key].fail_load = None
    again, _, _ = make_sweep(tmp_path, [recipe], [FakeModel("m1")], fleet=fleet)
    again.run()
    current = _entry(again, "image-bug")
    assert current["status"] == "deferred"
    assert current["attempts"] == previous["attempts"]
    assert current["evidence_bundle"] == previous["evidence_bundle"]
    assert current["release"] == OLD
    assert again.release_sha == OLD
    assert again.state.data["publication"]["source_sha"] == NEW
    assert not [
        row for row in _lines(tmp_path / "results.jsonl") if row["step"] == "retest"
    ]


def test_a_new_api_process_retests_a_generic_application_fault_without_blaming_the_api(
    tmp_path: Path, gateway: Gateway
) -> None:
    recipe = FakeRecipe("image-bug", fail_load=IMAGE_BUG)
    sweep, fleet, _ = make_sweep(tmp_path, [recipe], [FakeModel("m1")], gateway=gateway)
    _deployed_api(fleet, OLD)
    sweep.run()
    assert _entry(sweep, "image-bug")["status"] == "deferred"
    fleet.api_source_sha = NEW
    fleet.recipes[recipe.key].fail_load = None
    again, _, _ = make_sweep(tmp_path, [recipe], [FakeModel("m1")], fleet=fleet)
    again.run()
    assert again.release_sha == NEW
    entry = _entry(again, "image-bug")
    assert entry["status"] == "passed"
    assert entry["recovery_history"][0]["basis"] == {"controller_release": NEW}
    assert entry.get("recovery_basis") is None  # no fault owner is attributed


def _record_local_argument_fault(sweep, fleet, recipe):
    # This fault is owned by the local CLI argument parser, not an application.
    fleet.api_source_sha = OLD
    fleet.client_build["source_sha"] = OLD
    sweep.check_client()
    basis = sweep._component_observations()["client"]
    assert basis is not None
    entry = sweep.state.entry(recipe.key)
    entry.update(
        status="deferred",
        code="arguments",
        error="local argument parse rejected",
        attempts=3,
        not_before=sweep.clock.now() + 120,
        defer_until=sweep.clock.now() + 240,
        finished_at=sweep.clock.now(),
        recovery_basis=basis.record(),
        evidence={"producer": "local-cli"},
    )
    return entry


def test_only_observed_fault_owner_change_schedules_once_without_resetting_history(
    tmp_path: Path,
) -> None:
    recipe = FakeRecipe("argument-recovery")
    sweep, fleet, _ = make_sweep(tmp_path, [recipe], [FakeModel("m1")])
    entry = _record_local_argument_fault(sweep, fleet, recipe)
    previous = dict(entry)
    fleet.release_sha = NEW
    fleet.api_source_sha = NEW
    sweep.check_client()
    assert entry["status"] == "deferred"  # API/publication is not this fault's owner.
    fleet.client_build["source_sha"] = NEW
    sweep.check_client()
    assert entry["status"] == "pending"
    for key in (
        "attempts",
        "not_before",
        "defer_until",
        "finished_at",
        "evidence",
        "recovery_basis",
    ):
        assert entry[key] == previous[key]
    assert len(entry["recovery_history"]) == 1
    assert entry["recovery_history"][0]["reason"] == "observed-fault-owner-changed"
    entry["status"] = "deferred"
    sweep.check_client()
    assert entry["status"] == "deferred"
    assert len(entry["recovery_history"]) == 1


def test_stale_or_contract_mismatched_observation_cannot_trigger_a_retest(
    tmp_path: Path,
) -> None:
    recipe = FakeRecipe("argument-recovery")
    sweep, fleet, _ = make_sweep(tmp_path, [recipe], [FakeModel("m1")])
    entry = _record_local_argument_fault(sweep, fleet, recipe)
    fleet.client_build["source_sha"] = NEW
    fleet.platform_observation_age = 90
    sweep.check_client()
    assert entry["status"] == "deferred"
    fleet.platform_observation_age = 0
    fleet.api_contract_sha256 = "f" * 64
    sweep.check_client()
    assert entry["status"] == "deferred"
    fleet.api_contract_sha256 = fleet.client_build["control_contract_sha256"]
    sweep.check_client()
    assert entry["status"] == "pending"
    assert entry["attempts"] == 3


def test_historical_publication_only_failure_without_an_observed_owner_heals_on_the_release(
    tmp_path: Path,
) -> None:
    recipe = FakeRecipe("historic")
    sweep, fleet, _ = make_sweep(tmp_path, [recipe], [FakeModel("m1")])
    entry = sweep.state.entry(recipe.key)
    entry.update(
        status="deferred", code="arguments", attempts=7, release=OLD, finished_at=0
    )
    fleet.api_source_sha = fleet.release_sha = NEW
    fleet.client_build["source_sha"] = NEW
    sweep.check_client()
    # No observed owner basis: the release change is the entry's only exit.
    assert entry["status"] == "pending"
    assert entry["attempts"] == 7
    assert entry["retest"]["reason"] == RetestReason.RELEASE_CHANGED


# -- --retry-failed ------------------------------------------------------------------------------
def test_retry_failed_requeues_everything_that_failed_whatever_the_cause(
    tmp_path: Path, gateway: Gateway
) -> None:
    recipes, models = _failing_set()
    sweep, fleet, _ = make_sweep(tmp_path, recipes, models, gateway=gateway)
    sweep.run()
    for recipe in recipes:  # all causes are fixed
        recipe.fail_load = recipe.fail_download = None
        fleet.recipes[recipe.key].fail_load = fleet.recipes[
            recipe.key
        ].fail_download = None
    again, _, _ = make_sweep(tmp_path, recipes, models, fleet=fleet, retry_failed=True)
    assert again.run() == 0
    assert {e["status"] for e in again.state.recipes.values()} == {"passed"}
    requeues = [x for x in _lines(tmp_path / "results.jsonl") if x["step"] == "requeue"]
    assert len(requeues) == 4
    assert {x["reason"] for x in requeues} == {"operator: --retry-failed"}


def test_retry_failed_can_be_limited_to_a_selector(
    tmp_path: Path, gateway: Gateway
) -> None:
    recipes, models = _failing_set()
    sweep, fleet, _ = make_sweep(tmp_path, recipes, models, gateway=gateway)
    sweep.run()
    fleet.recipes["vonk-forge/oom"].fail_load = None
    again, _, _ = make_sweep(
        tmp_path, recipes, models, fleet=fleet, retry_failed=True, only=("oom",)
    )
    again.run()
    assert _entry(again, "oom")["status"] == "passed"
    assert _entry(again, "corrupt")["status"] == "failed"
    assert _entry(again, "image-bug")["status"] == "deferred"
    assert [
        x["recipe"]
        for x in _lines(tmp_path / "results.jsonl")
        if x["step"] == "requeue"
    ] == ["vonk-forge/oom"]


def test_the_cli_takes_retry_failed_and_only(tmp_path: Path, gateway: Gateway) -> None:

    recipes, models = _failing_set()
    sweep, fleet, clock = make_sweep(tmp_path, recipes, models, gateway=gateway)
    sweep.run()
    fleet.recipes["vonk-forge/oom"].fail_load = None
    code = main(
        [
            "run",
            "--yes",
            "--no-client-key",
            "--no-publish-evidence",
            "--state-dir",
            str(tmp_path),
            "--retry-failed",
            "--only",
            "oom",
        ],
        vonkctl_factory=lambda exe: Vonkctl(exe, runner=fleet.runner),
        clock=clock,
        definitions=make_definitions(recipes),
        authored={key: r.content for key, r in fleet.recipes.items()},
    )
    assert code == 0
    assert (
        json.loads((tmp_path / "state.json").read_text())["recipes"]["vonk-forge/oom"][
            "status"
        ]
        == "passed"
    )


# -- status --------------------------------------------------------------------------------------
def test_failures_are_grouped_by_controller_release_in_the_status_file(
    tmp_path: Path, gateway: Gateway
) -> None:
    recipes, models = _failing_set()
    sweep, fleet, _ = make_sweep(tmp_path, recipes, models, gateway=gateway)
    fleet.release_sha = OLD
    fleet.api_source_sha = OLD
    sweep.run()
    fleet.release_sha = NEW
    fleet.api_source_sha = NEW
    fleet.accepted_version = "1.0"
    for recipe in ("image-bug",):
        fleet.recipes[
            f"vonk-forge/{recipe}"
        ].fail_load = IMAGE_BUG  # still broken on the new release
    again, _, _ = make_sweep(tmp_path, recipes, models, fleet=fleet)
    again.run()
    status = json.loads((tmp_path / "status.json").read_text())
    groups = {g["release"]: g for g in status["failures_by_release"]}
    assert status["release"] == NEW
    assert NEW not in groups  # A new process does not rewrite old failure provenance.
    assert groups[OLD]["failed"] == 3
    assert not groups[OLD]["current"]
    assert _entry(again, "image-bug")["status"] == "deferred"


def test_watch_retests_platform_fault_only_after_its_observed_owner_fix(
    tmp_path: Path, gateway: Gateway
) -> None:

    recipe = FakeRecipe("recovering")
    sweep, fleet, clock = make_sweep(
        tmp_path, [recipe], [FakeModel("m1")], gateway=gateway, watch_seconds=3600
    )
    sweep.refresh_catalog()
    entry = _record_local_argument_fault(sweep, fleet, recipe)
    entry.update(
        content_sha256="c1",
        verdict_identity=content_identity(sweep.recipes[recipe.key]).model_dump(
            mode="json"
        ),
    )
    since = clock.now()
    fixed = []

    def repair_and_stop(now: float) -> None:
        assert clock.sleeps < 100, "watch recovery must converge after an observed fix"
        if not fixed:
            assert entry["status"] == "deferred"
            assert not sweep.state.slots
            if now >= since + RETEST_SECONDS:
                fleet.client_build["source_sha"] = NEW
                fixed.append(now)
        if entry.get("status") == "passed":
            assert fixed
            assert now >= fixed[0]
            clock.hooks.remove(repair_and_stop)
            raise KeyboardInterrupt

    clock.hooks.append(repair_and_stop)
    assert sweep.run() == 130
    assert entry["status"] == "passed"
    requeues = [
        row for row in _lines(tmp_path / "results.jsonl") if row["step"] == "retest"
    ]
    assert len(requeues) == 1
    assert requeues[0]["reason"] == RetestReason.OWNER_CHANGED
    assert requeues[0]["previous"]["status"] == "deferred"


@pytest.mark.parametrize("phase", ["loading", "smoking"])
@pytest.mark.parametrize("restart", [False, True])
def test_catalog_change_during_lane_keeps_the_verdict_bound_to_accepted_content(
    tmp_path: Path, phase: str, restart: bool
) -> None:

    fake = FakeRecipe(
        "changing",
        digests=("1" * 64,),
        content="c" * 64,
        local="cached",
        adapter="readiness",
    )
    sweep, fleet, clock = make_sweep(
        tmp_path, [fake], [FakeModel("1" * 64, local="cached")]
    )
    sweep.refresh_catalog()
    accepted = sweep.recipes[fake.key]
    sweep._open_slot(
        policy.Placement(accepted, ("spk_a",)), "accepted-request", clock.now()
    )
    slot = sweep.state.slots[fake.key]
    slot.update(phase=phase, ready_at=clock.now(), run_id="accepted-run")
    sweep.state.save()
    if restart:
        sweep, _, _ = make_sweep(tmp_path, [fake], [], fleet=fleet)
        sweep.refresh_catalog()
        slot = sweep.state.slots[fake.key]
    sweep.recipes[fake.key] = replace(
        accepted,
        content_sha256="d" * 64,
        revision_id="rev-c2",
        model_digests=("2" * 64,),
    )
    sweep._submit_smoke(fake.key, slot)
    sweep._advance_smoking(fake.key, slot)
    assert sweep.state.entry(fake.key)["content_sha256"] == accepted.content_sha256
    row = next(
        row for row in _lines(tmp_path / "results.jsonl") if row["status"] == "passed"
    )
    assert row["content_sha256"] == accepted.content_sha256
    assert row["recipe_revision_id"] == accepted.revision_id
    assert row["run_id"] == "accepted-run"
    assert row["library_commit"] == "lib-commit-1"
    sweep._reconcile_entry(sweep.recipes[fake.key], 2)
    entry = sweep.state.entry(fake.key)
    assert entry["status"] == "pending"
    assert entry["previous"]["content_sha256"] == accepted.content_sha256


@pytest.mark.parametrize("bound", [False, True])
def test_saved_lane_fixture_never_certifies_the_catalog_at_restart(
    tmp_path: Path, bound: bool
) -> None:

    fixture = FIXTURES / "sweep-accepted-content-state.json"
    saved = json.loads(fixture.read_text())
    key = "vonk-forge/changing"
    if not bound:
        saved["slots"][key].pop("accepted_content")
    (tmp_path / "state.json").write_text(json.dumps(saved))
    fake = FakeRecipe(
        "changing",
        digests=("1" * 64,),
        content="d" * 64,
        local="cached",
        adapter="readiness",
    )
    sweep, fleet, _ = make_sweep(
        tmp_path, [fake], [FakeModel("1" * 64, local="cached")]
    )
    sweep.refresh_catalog()
    slot = sweep.state.slots[key]
    sweep._submit_smoke(key, slot)
    if bound:
        sweep._advance_smoking(key, slot)
    rows = _lines(tmp_path / "results.jsonl")
    passed = [row for row in rows if row["status"] == "passed"]
    assert [row["content_sha256"] for row in passed] == (["c" * 64] if bound else [])
    assert sweep.state.entry(key)["status"] == "pending"
    assert slot["phase"] == "finished"
    if bound:
        assert passed[0]["library_commit"] == "accepted-library"
        assert passed[0]["run_id"] == "saved-run"
    else:
        assert rows[-1]["reason"] == IdentityReason.UNBOUND
    assert not [call for _, call in fleet.calls if call[:2] == ("fleet", "cancel")]


def test_lane_failure_and_its_evidence_bind_to_the_accepted_content(
    tmp_path: Path,
) -> None:

    fake = FakeRecipe("changing", digests=("1" * 64,), content="c" * 64, local="cached")
    sweep, _, clock = make_sweep(
        tmp_path, [fake], [FakeModel("1" * 64, local="cached")]
    )
    sweep.refresh_catalog()
    accepted = sweep.recipes[fake.key]
    sweep._open_slot(
        policy.Placement(accepted, ("spk_a",)), "accepted-request", clock.now()
    )
    sweep.recipes[fake.key] = replace(
        accepted, content_sha256="d" * 64, revision_id="rev-c2"
    )
    sweep._record_failure(
        fake.key,
        policy.classify(
            "start", WorkloadFailureCode.APPLICATION_FAILED, "injected failure"
        ),
        None,
    )
    row = next(
        row for row in _lines(tmp_path / "results.jsonl") if row["step"] == "smoke"
    )
    assert row["content_sha256"] == accepted.content_sha256
    assert row["recipe_revision_id"] == accepted.revision_id
    assert row["request_key"] == "accepted-request"
    assert row["model_digests"] == ["1" * 64]
    entry = sweep.state.entry(fake.key)
    assert entry["status"] == "pending"
    assert entry["previous"]["content_sha256"] == accepted.content_sha256


def test_smoke_submission_uses_the_accepted_adapter_and_checks(
    tmp_path: Path, monkeypatch
) -> None:

    fake = FakeRecipe("changing", local="cached")
    sweep, _, clock = make_sweep(tmp_path, [fake], [FakeModel("m1", local="cached")])
    sweep.refresh_catalog()
    accepted = sweep.recipes[fake.key]
    sweep._open_slot(
        policy.Placement(accepted, ("spk_a",)), "accepted-request", clock.now()
    )
    slot = sweep.state.slots[fake.key]
    sweep.recipes[fake.key] = replace(
        accepted, content_sha256="c2", adapter="readiness"
    )
    submitted = []

    class Executor:
        def submit(self, fn, *args):
            submitted.append(args[0])
            return Future()

    sweep.executor = Executor()
    monkeypatch.setattr(
        sweep.vk,
        "call",
        lambda *args, **kwargs: {
            "assignments": [
                {"alias": slot["alias"], "endpoint": {"api_base": "http://fake"}}
            ]
        },
    )
    sweep._submit_smoke(fake.key, slot)
    assert submitted == [accepted]


def test_a_failure_seen_while_the_platform_was_unreadable_heals_on_the_next_release(
    tmp_path: Path, gateway: Gateway
) -> None:
    recipe = FakeRecipe("image-bug", fail_load=IMAGE_BUG)
    sweep, fleet, _ = make_sweep(tmp_path, [recipe], [FakeModel("m1")], gateway=gateway)
    fleet.api_source_sha = None  # the platform reply names no API release
    sweep.run()
    assert _entry(sweep, "image-bug")["status"] == "deferred"
    assert _entry(sweep, "image-bug")["release"] is None
    fleet.api_source_sha = NEW
    fleet.recipes[recipe.key].fail_load = None
    again, _, _ = make_sweep(tmp_path, [recipe], [FakeModel("m1")], fleet=fleet)
    again.run()
    entry = _entry(again, "image-bug")
    assert entry["status"] == "passed"
    assert entry["recovery_history"][0]["basis"] == {"controller_release": NEW}


def _refused_create(tmp_path: Path, authored: str, served_now: str | None = None):
    """A slot accepted ``c``*64 and its job create was refused (what ``smoke_job._call`` records)."""

    fake = FakeRecipe("skew", digests=("1" * 64,), content="c" * 64, local="cached")
    sweep, _, clock = make_sweep(
        tmp_path,
        [fake],
        [FakeModel("1" * 64, local="cached")],
        authored={fake.key: authored},
    )
    sweep.refresh_catalog()
    sweep._open_slot(
        policy.Placement(sweep.recipes[fake.key], ("spk_a",)), "req", clock.now()
    )
    if served_now:
        sweep.recipes[fake.key] = replace(
            sweep.recipes[fake.key], content_sha256=served_now
        )
    sweep._record_failure(
        fake.key,
        policy.classify(
            "smoke",
            "controller.conflict",
            "refused",
            "recipe-data",
            {"case": "job.create"},
        ),
        None,
    )
    return sweep, fake.key


def test_a_skewed_refusal_defers_with_both_digests_and_the_run_is_done(
    tmp_path: Path,
) -> None:
    sweep, key = _refused_create(tmp_path, "a" * 64)
    entry = sweep.state.entry(key)
    assert entry["status"] == "deferred"
    assert entry["failure_class"] == "skewed"
    assert entry["evidence"]["source_sha256"] == "a" * 64
    assert entry["evidence"]["served_sha256"] == "c" * 64
    # The bounded source wait has expired: the sweep tests what the catalog serves.
    sweep.unserved_recipes = ()
    sweep.enqueue_finished_cleanup()
    assert not sweep._cleanup_nodes()
    assert sweep.done()


def test_a_refusal_of_the_authored_content_stays_the_recipes_failure(
    tmp_path: Path,
) -> None:
    # The accepted request is what the source authored; only the catalog moved since.
    _refused_create(tmp_path, "c" * 64, served_now="d" * 64)
    # The row of the attempt itself (the catalog's move then reopens it as an older revision).
    assert "failed" in {r["status"] for r in _lines(tmp_path / "results.jsonl")}


def test_a_restart_reopens_a_deferred_skew(tmp_path: Path) -> None:
    sweep, key = _refused_create(tmp_path, "a" * 64)
    sweep.requeue_uncertain()
    assert sweep.state.entry(key)["status"] == "pending"

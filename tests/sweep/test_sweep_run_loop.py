"""The command line and the run loop: plan, report, stops, resume, recheck and the pass fan-out."""

from __future__ import annotations

import json
import os
import signal
import threading
from collections.abc import Callable
from concurrent.futures import Future
from functools import partial
from pathlib import Path
from typing import Any

import pytest
import test_qualification_status as q
from repo_root import ROOT
from sweep_fakes import (
    GB,
    FakeClock,
    FakeFleet,
    FakeModel,
    FakeRecipe,
    Gateway,
    _locked,
    make_definitions,
    make_sweep,
)
from test_sweep_identity import DOCUMENT, RAN, smoke_row

from recipe_tooling.qualification.status import published_status
from spark_sweep import cli, job_media, smoke_job, sweep_smoke
from spark_sweep.cli import main
from spark_sweep.evidence_publisher import SweepEvidenceExit
from spark_sweep.fanout import DaemonExecutor, gather
from spark_sweep.issues import LABEL, file_issues, title_for
from spark_sweep.lifecycle import RecipeStatus, RetestReason
from spark_sweep.plan import retesting
from spark_sweep.policy import TimeoutPolicy
from spark_sweep.qualification import current_identity, history_evidence, recheck_due
from spark_sweep.state import ResultsLog, StateLock
from spark_sweep.stop import PAUSE_FILE, StopEvent, StopMode, stop_after
from spark_sweep.vonkctl import Vonkctl
from spark_sweep.window import Window, WindowKind
from vonk_forge_contracts import QualificationBlame as Blame
from vonk_forge_contracts import QualificationOutcome, RecipeQualificationEvidence
from vonk_forge_contracts import QualificationOutcome as Outcome
from vonk_forge_contracts import QualificationStatus as Status

# ----------------------------------------------------------------------------
# The command line, the plan, the report, the evidence files and the issue filing.


def _fleet(recipes, models, root="http://127.0.0.1:1"):
    return FakeFleet(FakeClock(), recipes, models, root)


def _run(argv, fleet, recipes):
    if argv[0] == "run":
        argv = [*argv, "--no-publish-evidence", "--no-client-key"]
    return main(
        argv,
        vonkctl_factory=lambda exe: Vonkctl(exe, runner=_locked(fleet.runner)),
        clock=fleet.clock,
        definitions=make_definitions(recipes),
        authored={key: r.content for key, r in fleet.recipes.items()},
    )


@pytest.fixture
def gateway():
    gateway = Gateway()
    yield gateway
    gateway.stop()


def test_plan_reports_unique_bytes_and_download_time_without_touching_the_fleet(
    tmp_path: Path, capsys
) -> None:
    recipes = [
        FakeRecipe("a", ("m1",)),
        FakeRecipe("b", ("m1",)),
        FakeRecipe("c", ("m2",)),
        FakeRecipe("d", ("m3",), local="cached"),
        FakeRecipe("e", ("m4",), node_count=4),
    ]
    models = [
        FakeModel("m1"),
        FakeModel("m2"),
        FakeModel("m3", local="cached"),
        FakeModel("m4"),
    ]
    fleet = _fleet(recipes, models)
    assert (
        _run(
            ["plan", "--json", "--state-dir", str(tmp_path), "--rate-mb-s", "400"],
            fleet,
            recipes,
        )
        == 0
    )
    plan = json.loads(capsys.readouterr().out)
    assert plan["testable_recipes"] == 4
    assert plan["skipped_recipes"] == ["vonk-forge/e"]
    assert plan["unique_models"] == 3  # m1 is shared by two recipes: downloaded once
    assert plan["unique_model_bytes"] == 3 * 20 * GB
    assert plan["bytes_to_download"] == 2 * 20 * GB
    assert plan["download_eta_seconds"]["measured"] == pytest.approx(40 * GB / 400e6)
    assert (
        plan["next_models"][0]["cached"] is True
    )  # cached first, then most recipes per new byte
    assert plan["next_models"][1]["recipes"] == ["vonk-forge/a", "vonk-forge/b"]
    mutating = [
        c
        for _, c in fleet.calls
        if c[:2] in (("profile", "add"), ("profile", "load"), ("recipe", "download"))
    ]
    assert mutating == []


def test_run_refuses_without_yes_and_never_accepts_owner_profile_numbers(
    tmp_path: Path, capsys
) -> None:
    recipes = [FakeRecipe("a")]
    fleet = _fleet(recipes, [FakeModel("m1")])
    assert _run(["run", "--state-dir", str(tmp_path)], fleet, recipes) == 2
    assert "stops whatever the Sparks currently run" in capsys.readouterr().err
    for flags in (
        ["--sweep-profile", "2"],
        ["--pin-profile", "3"],
        ["--sweep-profile", "13"],
        ["--pin-profile", "50"],
        ["--sweep-profile", "90", "--pin-profile", "90"],
    ):
        with pytest.raises(SystemExit):
            _run(["run", "--yes", "--state-dir", str(tmp_path), *flags], fleet, recipes)
    assert fleet.calls == []  # not one vonkctl call before the arguments were accepted


def test_run_refuses_to_start_without_a_client_key_for_the_gateway(
    tmp_path: Path,
) -> None:
    recipes = [FakeRecipe("a")]
    fleet = _fleet(recipes, [FakeModel("m1")])
    argv = ["run", "--yes", "--state-dir", str(tmp_path)]
    for extra in ([], ["--client-key-file", str(tmp_path / "missing.key")]):
        with pytest.raises(SystemExit) as refused:
            main(
                [*argv, *extra],
                vonkctl_factory=lambda exe: Vonkctl(exe, runner=_locked(fleet.runner)),
                clock=fleet.clock,
                definitions=make_definitions(recipes),
            )
        assert "client-key-file" in str(refused.value)
    assert fleet.calls == []


def test_a_recheck_name_that_is_no_recipe_stops_before_the_fleet_changes(
    tmp_path: Path,
) -> None:
    recipes = [FakeRecipe("a")]
    fleet = _fleet(recipes, [FakeModel("m1")])
    state = ["--state-dir", str(tmp_path), "--recheck", "a"]
    assert _run(["run", "--yes", *state, "--recheck", "typo"], fleet, recipes) == 2
    assert fleet.calls == []
    assert _run(["plan", *state, "--recheck", "typo"], fleet, recipes) == 2
    assert _run(["plan", *state], fleet, recipes) == 0  # a known name passes


def test_an_owner_window_names_its_recipes_exactly_and_keeps_its_bounds(
    tmp_path: Path,
) -> None:
    recipes = [FakeRecipe("a"), FakeRecipe("ab")]
    fleet = _fleet(recipes, [FakeModel("m1")])
    flags = ["--state-dir", str(tmp_path), "--no-client-key", "--no-publish-evidence"]
    assert _run(["soak", "--recipe", "typo", *flags], fleet, recipes) == 2
    assert (
        _run(["fault", "--recipe", "a", "--seconds", "301", *flags], fleet, recipes)
        == 2
    )
    assert fleet.calls == []
    args = cli._parser().parse_args(
        ["soak", "--recipe", "a", "--min-hours", "0.5", "--max-hours", "12"]
    )
    window = cli._window(args, {r.key: r.content for r in recipes})
    assert window is not None
    assert window.recipes == {"vonk-forge/a"}  # exactly "a", not every key holding it
    assert (window.soak_minimum_seconds, window.soak_maximum_seconds) == (7200, 28800)


def test_without_ffprobe_the_sweep_warns_once_at_startup(
    tmp_path: Path, capsys, monkeypatch
) -> None:

    monkeypatch.setattr(job_media.shutil, "which", lambda name: None)
    fleet = _fleet([], [FakeModel("m1")])
    argv = ["run", "--yes", "--state-dir", str(tmp_path)]
    assert _run(argv, fleet, []) == 0
    warnings = [
        line for line in capsys.readouterr().err.splitlines() if "ffprobe" in line
    ]
    assert len(warnings) == 1
    assert "brew install ffmpeg" in warnings[0]


def test_a_full_run_writes_state_results_status_and_report(
    tmp_path: Path, gateway: Gateway
) -> None:
    recipes = [
        FakeRecipe("a", ("m1",)),
        FakeRecipe(
            "b",
            ("m2",),
            fail_load="runtime_process_exited: exit_cause=bad_arguments exception=container exited with code 1",
            fail_phase="start",
        ),
    ]
    fleet = _fleet(recipes, [FakeModel("m1"), FakeModel("m2")], gateway.start())
    code = _run(
        ["run", "--yes", "--state-dir", str(tmp_path), "--restore-owner", "2"],
        fleet,
        recipes,
    )
    assert code == 0
    for name in (
        "state.json",
        "results.jsonl",
        "status.json",
        "status.md",
        "report.json",
        "report.md",
    ):
        assert (tmp_path / name).exists(), name
    report = json.loads((tmp_path / "report.json").read_text())
    assert report["summary"] == {"passed": 1, "failed": 1}
    row = next(r for r in report["recipes"] if r["recipe"] == "vonk-forge/a")
    assert row["tokens_per_second"] > 0
    assert row["ttft_ms"] is not None
    assert row["load_s"]
    assert row["download_s"]
    loads = [(p, c) for p, c in fleet.calls if c[:2] == ("profile", "load")]
    assert loads
    assert loads[-1][0] == 2
    # Rerunning resumes: nothing left to do and nothing is tested again.
    before = len(fleet.calls)
    assert _run(["run", "--yes", "--state-dir", str(tmp_path)], fleet, recipes) == 0
    assert not [
        c
        for _, c in fleet.calls[before:]
        if c[:2] in (("profile", "add"), ("recipe", "download"))
    ]


def test_status_and_report_commands_read_the_state_dir(tmp_path: Path, capsys) -> None:
    recipes = [FakeRecipe("a")]
    fleet = _fleet(recipes, [FakeModel("m1")])
    assert _run(["status", "--state-dir", str(tmp_path)], fleet, recipes) == 0
    assert "no status yet" in capsys.readouterr().out
    (tmp_path / "state.json").write_text(
        json.dumps(
            {
                "schema": 2,
                "recipes": {
                    "vonk-forge/a": {
                        "status": "passed",
                        "smoke": "service",
                        "timings": {"load_s": 90},
                    }
                },
            }
        )
    )
    assert _run(["report", "--state-dir", str(tmp_path)], fleet, recipes) == 0
    assert "| vonk-forge/a | passed |" in capsys.readouterr().out
    assert (tmp_path / "report.md").exists()


# -- evidence --------------------------------------------------------------------------
def _real_recipe() -> str:
    return f"vonk-forge/{min((ROOT / 'recipes').glob('*.json')).stem}"


def test_history_rows_become_sanitized_evidence_records(
    tmp_path: Path,
) -> None:

    log = ResultsLog(tmp_path / "results.jsonl", "auth")
    real = _real_recipe()
    for digest, status in (
        ("a" * 64, "failed"),
        ("a" * 64, "passed"),
        ("b" * 64, "passed"),
    ):
        log.append(
            batch="sweep",
            recipe=real,
            step="smoke",
            status=status,
            content_sha256=digest,
            error="private-host /internal/path",
        )
    log.append(
        batch="sweep",
        recipe=real,
        step="stop",
        status="passed",
        content_sha256="b" * 64,
    )
    records = [
        evidence.records[0]
        for row in log.entries()
        if (evidence := history_evidence(row))
    ]
    assert [r.outcome for r in records] == [
        QualificationOutcome.FAILED,
        QualificationOutcome.PASSED,
        QualificationOutcome.PASSED,
    ]
    text = "".join(r.model_dump_json() for r in records)
    assert "private-host" not in text
    assert "/internal/path" not in text


def test_committed_hardware_evidence_validates_without_a_legacy_format() -> None:

    directory = ROOT / "qualification" / "evidence"
    paths = sorted(directory.rglob("*.json"))
    assert paths
    for path in paths:
        evidence = RecipeQualificationEvidence.model_validate_json(path.read_text())
        assert (
            path.relative_to(directory).with_suffix("").as_posix()
            == evidence.recipe_key
        )
        assert evidence.records
    assert not (ROOT / "qualification/hardware-evidence").exists()


# -- issues --------------------------------------------------------------------------------
def test_one_issue_per_failure_with_the_hardware_test_label_and_no_duplicates() -> None:
    recipes = {
        "vonk-forge/bad": {
            "status": "failed",
            "phase": "start",
            "failure_class": "oom",
            "error": "out of memory",
            "cluster": "c1",
            "signature": "s",
        },
        "vonk-forge/known": {
            "status": "failed",
            "phase": "smoke",
            "failure_class": "smoke",
            "error": "x",
        },
        "vonk-forge/done": {
            "status": "failed",
            "phase": "start",
            "failure_class": "oom",
            "issue": "https://github.com/o/r/issues/9",
        },
        "vonk-forge/fine": {"status": "passed"},
    }
    calls: list[list[str]] = []

    def gh(argv):
        calls.append(list(argv))
        if argv[:2] == ["issue", "list"]:
            existing = [
                {
                    "title": title_for("vonk-forge/known", recipes["vonk-forge/known"]),
                    "url": "https://github.com/o/r/issues/5",
                }
            ]
            return 0, json.dumps(existing)
        if argv[:2] == ["issue", "create"]:
            return 0, "https://github.com/o/r/issues/7"
        return 0, ""

    filed = file_issues(recipes, "o/r", gh)
    assert {f["recipe"]: f["url"] for f in filed} == {
        "vonk-forge/bad": "https://github.com/o/r/issues/7",
        "vonk-forge/known": "https://github.com/o/r/issues/5",
    }
    creates = [c for c in calls if c[:2] == ["issue", "create"]]
    assert len(creates) == 1
    assert creates[0][creates[0].index("--label") + 1] == LABEL
    assert recipes["vonk-forge/bad"]["issue"].endswith("/7")
    assert file_issues(recipes, "o/r", gh) == []  # a rerun files nothing new


def test_dry_run_files_nothing() -> None:
    called = []
    filed = file_issues(
        {
            "vonk-forge/x": {
                "status": "failed",
                "phase": "start",
                "failure_class": "oom",
            }
        },
        "o/r",
        lambda a: called.append(a) or (0, ""),
        dry_run=True,
    )
    assert called == []
    assert filed[0]["url"] == "(dry run)"


def test_reclassified_platform_and_inherited_issues_close_without_new_recipe_blame() -> (
    None
):
    recipes = {
        "vonk-forge/platform": {
            "status": "deferred",
            "issue": "https://github.com/o/r/issues/10",
        },
        "vonk-forge/recovered": {
            "status": "passed",
            "issue": "https://github.com/o/r/issues/11",
        },
        "vonk-forge/inherited": {
            "status": "failed",
            "inherited_from": "vonk-forge/platform",
            "issue": "https://github.com/o/r/issues/12",
        },
        "vonk-forge/untried": {
            "status": "failed",
            "inherited_from": "vonk-forge/platform",
        },
    }
    calls = []

    def gh(argv):
        calls.append(list(argv))
        return 0, ""

    filed = file_issues(recipes, "o/r", gh)
    assert len(filed) == 3
    assert {row["action"] for row in filed} == {"closed"}
    assert len([call for call in calls if call[:2] == ["issue", "close"]]) == 3
    assert not any(
        call[:2] in (["issue", "create"], ["issue", "comment"]) for call in calls
    )
    assert not any(entry.get("issue") for entry in recipes.values())


def test_unknown_issue_close_keeps_identity_for_later_reconciliation() -> None:
    recipes = {
        "vonk-forge/recovered": {
            "status": "passed",
            "issue": "https://github.com/o/r/issues/11",
        }
    }

    def gh(argv):
        return (
            (1, "transport unavailable") if argv[:2] == ["issue", "close"] else (0, "")
        )

    assert file_issues(recipes, "o/r", gh) == []
    assert recipes["vonk-forge/recovered"]["issue"].endswith("/11")


def test_publish_evidence_runs_one_final_batch_without_a_run(
    tmp_path: Path, monkeypatch
) -> None:

    calls = []

    def sync(history, directory, state, final=False):
        calls.append((history, directory, state, final))
        return SweepEvidenceExit.SYNCED

    monkeypatch.setattr(cli, "sync", sync)
    assert main(["publish-evidence", "--state-dir", str(tmp_path)]) == 0
    assert calls == [
        (
            tmp_path / "results.jsonl",
            tmp_path / "evidence-publisher",
            tmp_path / "state.json",
            True,
        )
    ]
    held = StateLock(tmp_path)
    held.acquire()  # a running sweep publishes by itself: no second publisher
    try:
        assert main(["publish-evidence", "--state-dir", str(tmp_path)]) == 2
    finally:
        held.release()
    assert len(calls) == 1
    monkeypatch.setattr(  # a red PR the final batch could not move is not success
        cli, "sync", lambda *a, **k: SweepEvidenceExit.FAILING_CHECK
    )
    assert main(["publish-evidence", "--state-dir", str(tmp_path)]) == 1


# ----------------------------------------------------------------------------
# End to end: the whole sweep against a fake vonkctl, a fake clock and a loopback gateway.


def _results(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_two_lanes_share_a_model_and_all_pass(tmp_path: Path, gateway: Gateway) -> None:
    recipes = [
        FakeRecipe("a-vllm", ("m1",)),
        FakeRecipe("a-sglang", ("m1",), engine="sglang"),
        FakeRecipe("b-vllm", ("m2",)),
    ]
    models = [FakeModel("m1"), FakeModel("m2")]
    sweep, fleet, _ = make_sweep(tmp_path, recipes, models, gateway=gateway)
    assert sweep.run() == 0
    assert {k: e["status"] for k, e in sweep.state.recipes.items()} == {
        "vonk-forge/a-vllm": "passed",
        "vonk-forge/a-sglang": "passed",
        "vonk-forge/b-vllm": "passed",
    }
    lines = _results(tmp_path / "results.jsonl")
    assert all(line["step"] == "smoke" and line["status"] == "passed" for line in lines)
    first = lines[0]
    assert first["authority_id"] == "test-authority"
    assert first["result"]["perf"]["tokens_per_second"] > 0
    assert first["result"]["perf"]["ttft_ms"] >= 0
    assert [c["case_id"] for c in first["result"]["cases"]] == ["M0", "A391"]
    assert first["content_sha256"] == "c1"
    assert first["library_commit"] == "lib-commit-1"
    # The model was downloaded once, then its sibling pulled only an image.
    downloads = [c for _, c in fleet.calls if c[:2] == ("recipe", "download")]
    assert len(downloads) == 3
    # Owner profiles are never written; every write used the sweep or pin profile.
    assert not any(
        p in (1, 2, 3)
        for p, c in fleet.calls
        if c[0] == "profile" and c[1] in ("add", "remove", "load", "cancel")
    )
    assert fleet.writes(90)
    assert fleet.writes(91)


def test_lanes_run_in_parallel_one_per_spark(tmp_path: Path, gateway: Gateway) -> None:
    recipes = [
        FakeRecipe("x", ("m1",), memory=100 * 10**9),
        FakeRecipe("y", ("m2",), memory=100 * 10**9),
    ]
    models = [FakeModel("m1", local="cached"), FakeModel("m2", local="cached")]
    for r in recipes:
        r.local = "cached"
    sweep, fleet, clock = make_sweep(tmp_path, recipes, models, gateway=gateway)
    seen = []
    clock.hooks.append(
        lambda _t: seen.append(
            sorted(
                (s["spark_names"][0], s["phase"]) for s in sweep.state.slots.values()
            )
        )
    )
    sweep.run()
    # Both Sparks held a recipe at the same time (two lanes, 100 GB each cannot share one Spark).
    assert any(
        len(snapshot) == 2 and snapshot[0][0] != snapshot[1][0] for snapshot in seen
    )
    # Each lane has a separate admission receipt; final stop has its own review.
    writes = [
        c[1]
        for p, c in fleet.calls
        if p == 90 and c[0] == "profile" and c[1] in ("add", "remove", "load")
    ]
    first_load = writes.index("load")
    assert writes[:first_load].count("add") == 1
    reviewed = False
    admissions = 0
    for profile, command in fleet.calls:
        if profile != 90 or command[0] != "profile":
            continue
        if command[1] in ("add", "remove"):
            reviewed = False
        elif command[1] == "load":
            if "--review" in command:
                reviewed = True
            else:
                assert reviewed, "each admission needs a review after the last edit"
                admissions += 1
                reviewed = False
    assert admissions == 3


# ----------------------------------------------------------------------------
# `--recheck`: an operator-named Working recipe runs once on the deployed release.


RELEASE = q.PLATFORM.controller_source_sha  # the fake Controller's deployed API source


OLDER = q.PLATFORM.model_copy(update={"controller_source_sha": "b" * 40})


KEY = "vonk-forge/named"


def test_a_named_working_recipe_runs_once_on_the_release_then_stays_passed(
    tmp_path, gateway
):
    named = FakeRecipe("named", digests=q.A.model_digests, content=q.A.content_sha256)
    other = FakeRecipe("other", digests=q.A.model_digests, content=q.A.content_sha256)
    sweep, _, _ = make_sweep(
        tmp_path,
        [named, other],
        [FakeModel(q.A.model_digests[0])],
        gateway=gateway,
        recheck=frozenset({named.key.partition("/")[2]}),
    )
    assert q.A.runtime_image is not None
    for recipe in (named, other):
        recipe.image_build_key = q.A.runtime_image.build_key
        recipe.image_digest = q.A.runtime_image.image_digest
    sweep.refresh_catalog()
    sweep.observe_platform()
    for recipe in (named, other):
        older_pass = q.record().model_copy(update={"platform": OLDER})
        sweep.qualification_evidence[recipe.key] = q.evidence(older_pass).model_copy(
            update={"recipe_key": recipe.key}
        )
        sweep.state.entry(recipe.key).update(
            status=RecipeStatus.PASSED, content_sha256=q.A.content_sha256
        )
    sweep.refresh_catalog()
    assert sweep.state.entry(named.key)["status"] == RecipeStatus.PENDING
    assert (
        sweep.state.entry(named.key)["requeued_because"]
        == RetestReason.OPERATOR_RECHECK
    )
    assert sweep.state.entry(other.key)["status"] == RecipeStatus.PASSED
    sweep.run()
    assert not recheck_due(
        {named.key},
        named.key,
        q.A.content_sha256,
        sweep.qualification_evidence[named.key],
        RELEASE,
    )
    sweep.refresh_catalog()  # settled: the same flag asks nothing more
    assert sweep.state.entry(named.key)["status"] == RecipeStatus.PASSED
    assert "requeued_because" not in sweep.state.entry(named.key)


def _named_working(tmp_path, gateway, recheck):
    named = FakeRecipe("named", digests=q.A.model_digests, content=q.A.content_sha256)
    sweep, _, _ = make_sweep(
        tmp_path,
        [named],
        [FakeModel(q.A.model_digests[0])],
        gateway=gateway,
        recheck=recheck,
    )
    assert q.A.runtime_image is not None
    named.image_build_key = q.A.runtime_image.build_key
    named.image_digest = q.A.runtime_image.image_digest
    sweep.refresh_catalog()
    sweep.observe_platform()
    return sweep, named.key


def test_a_recheck_that_ended_deferred_stays_deferred_while_named(tmp_path, gateway):
    sweep, key = _named_working(tmp_path, gateway, frozenset({KEY}))
    older_pass = q.record().model_copy(update={"platform": OLDER})
    fault = q.record(outcome=Outcome.FAILED, blame=Blame.PLATFORM, day=1)
    sweep.qualification_evidence[key] = q.evidence(older_pass, fault).model_copy(
        update={"recipe_key": key}
    )
    sweep.state.entry(key).update(
        status=RecipeStatus.DEFERRED, requeued_because=RetestReason.OPERATOR_RECHECK
    )
    sweep.refresh_catalog()
    assert sweep.state.entry(key)["status"] == RecipeStatus.DEFERRED  # settled, visible
    sweep.cfg.recheck = frozenset()
    sweep.refresh_catalog()
    assert (
        sweep.state.entry(key)["status"] == RecipeStatus.PASSED
    )  # Working by evidence


def test_a_recheck_written_mid_run_requeues_on_the_next_pass(tmp_path, gateway):
    sweep, key = _named_working(tmp_path, gateway, frozenset())
    older_pass = q.evidence(
        q.record().model_copy(update={"platform": OLDER})
    ).model_copy(update={"recipe_key": key})
    sweep.qualification_evidence[key] = older_pass
    sweep.state.entry(key).update(status=RecipeStatus.PASSED)
    sweep.refresh_catalog()
    assert sweep.state.entry(key)["status"] == RecipeStatus.PASSED
    (tmp_path / "recheck.txt").write_text("named\nno-such-recipe\n")
    sweep.refresh_catalog()  # the next pass reads the file; the unknown name is skipped
    assert sweep.state.entry(key)["status"] == RecipeStatus.PENDING


def test_a_bad_recheck_file_does_not_stop_the_pass_and_a_typo_logs_once(
    tmp_path, gateway, capsys
):
    sweep, _ = _named_working(tmp_path, gateway, frozenset())
    (tmp_path / "recheck.txt").write_bytes(b"named\n\xff\n")
    sweep.refresh_catalog()  # undecodable: no rechecks, the pass completes
    assert sweep.rechecks == frozenset()
    (tmp_path / "recheck.txt").write_text("named\ntypo\n")
    capsys.readouterr()
    sweep.refresh_catalog()
    sweep.refresh_catalog()
    assert sweep.rechecks == {"named"}
    assert capsys.readouterr().err.count("names no recipe: typo") == 1


def test_a_pending_recheck_survives_a_relaunch_without_the_flag(tmp_path, gateway):
    sweep, key = _named_working(tmp_path, gateway, frozenset({KEY}))
    older_pass = q.evidence(
        q.record().model_copy(update={"platform": OLDER})
    ).model_copy(update={"recipe_key": key})
    sweep.qualification_evidence[key] = older_pass
    sweep.state.data["qualification_evidence"][key] = older_pass.model_dump(mode="json")
    sweep.state.entry(key).update(status=RecipeStatus.PASSED)
    sweep.refresh_catalog()
    assert sweep.state.entry(key)["status"] == RecipeStatus.PENDING
    sweep.state.save()
    relaunched, _ = _named_working(tmp_path, gateway, frozenset())
    relaunched.refresh_catalog()
    assert relaunched.state.entry(key)["status"] == RecipeStatus.PENDING


@pytest.mark.parametrize(
    ("record", "release", "due"),
    [
        (q.record(), RELEASE, False),
        (q.record(outcome=Outcome.FAILED, blame=Blame.RECIPE), RELEASE, False),
        (q.record(outcome=Outcome.FAILED, blame=Blame.PLATFORM), RELEASE, False),
        (q.record().model_copy(update={"platform": OLDER}), RELEASE, True),
        (q.record(identity=q.B), RELEASE, True),
        (q.record().model_copy(update={"platform": OLDER}), None, False),
    ],
    ids=[
        "pass-here",
        "recipe-failure-here",
        "platform-fault-here",
        "pass-elsewhere",
        "other-content",
        "release-unknown",
    ],
)
def test_any_record_of_this_content_on_this_release_settles_it(record, release, due):
    evidence = q.evidence(record)
    assert recheck_due({KEY}, KEY, q.A.content_sha256, evidence, release) is due
    assert not recheck_due({"other"}, KEY, q.A.content_sha256, evidence, release)


# ----------------------------------------------------------------------------
# End to end: a local pass the catalog would not publish gets a lane and publishes Working.


def test_the_rerun_gets_a_lane_records_the_catalog_image_and_publishes_working(
    tmp_path, gateway
):
    recipe = FakeRecipe(
        "example", digests=q.A.model_digests, content=q.A.content_sha256
    )
    sweep, _, _ = make_sweep(
        tmp_path, [recipe], [FakeModel(q.A.model_digests[0])], gateway=gateway
    )
    assert q.A.runtime_image is not None
    recipe.image_build_key = q.A.runtime_image.build_key
    recipe.image_digest = q.A.runtime_image.image_digest
    sweep.refresh_catalog()
    sweep.observe_platform()
    key = recipe.key
    sweep.qualification_evidence[key] = q.evidence(
        q.record().model_copy(update={"platform": q.NO_CONTROLLER})
    )
    sweep.state.entry(key).update(
        status=RecipeStatus.PASSED, content_sha256=q.A.content_sha256
    )
    sweep.refresh_catalog()
    assert sweep.state.entry(key)["requeued_because"] == RetestReason.UNPUBLISHABLE_PASS
    sweep.run()
    assert sweep.state.entry(key)["status"] == RecipeStatus.PASSED
    published = published_status(
        sweep.qualification_evidence[key], current_identity(sweep.recipes[key])
    )
    assert published.status == Status.WORKING
    last = published.last_pass
    assert last is not None
    assert last.platform.resolved
    assert last.identity.runtime_image is not None


# ----------------------------------------------------------------------------
# The three stops of ``run``: SIGTERM detaches, SIGINT cancels, a pause file drains.


GAP = 1800.0  # the process is gone this long: more than any lane window of these scenarios


STOP_KEY = "vonk-forge/a"


TIMEOUTS = TimeoutPolicy(
    first_start_seconds=600.0, floor_seconds=600.0, cap_seconds=600.0
)


def _send(number: signal.Signals, clock: Any, ready: Callable[[], bool]) -> list[int]:
    """Deliver the real signal, once, at the first pause of the fake clock where ``ready``."""
    sent: list[int] = []

    def hook(_now: float) -> None:
        if not sent and ready():
            sent.append(0)
            os.kill(os.getpid(), number)

    clock.hooks.append(hook)
    return sent


def _phase(sweep: Any, key: str = STOP_KEY) -> str | None:
    slot = sweep.state.slots.get(key)
    return slot["phase"] if slot else None


class Parked:
    """An executor whose smoke never ends: the process dies with its smoke in flight."""

    def submit(self, _fn: Any, *_args: Any) -> Future[Any]:
        return Future()

    def shutdown(self, **_kwargs: Any) -> None:
        pass


def _calls_after(fleet: Any, start: int) -> list[tuple[str, ...]]:
    return [c for _, c in fleet.calls[start:]]


def _mid_loading(tmp_path: Path, gateway: Gateway):
    sweep, fleet, clock = make_sweep(
        tmp_path,
        [FakeRecipe("a", load_seconds=900)],
        [FakeModel("m1")],
        gateway=gateway,
        restore_owner=2,
        timeouts=TIMEOUTS,
    )
    start = clock.now()
    sent = _send(
        signal.SIGTERM,
        clock,
        lambda: _phase(sweep) == "loading" and clock.now() - start > 200,
    )
    return sweep, fleet, clock, sent, lambda: None


def _measured() -> FakeRecipe:
    """A service recipe whose pass records what its run held, from the launch document."""
    return FakeRecipe(
        "a", memory=100 * GB, observed_memory=93 * GB, content=RAN, detail=DOCUMENT
    )


def _mid_smoke(tmp_path: Path, gateway: Gateway):
    sweep, fleet, clock = make_sweep(
        tmp_path,
        [_measured()],
        [FakeModel("m1")],
        gateway=gateway,
        restore_owner=2,
        timeouts=TIMEOUTS,
    )
    sweep.executor = Parked()
    sent = _send(
        signal.SIGTERM,
        clock,
        lambda: _phase(sweep) == "smoking" and STOP_KEY in sweep.futures,
    )
    return sweep, fleet, clock, sent, lambda: None


def _mid_job(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
):
    recipe = FakeRecipe("a", adapter="artifact-job")
    sweep, fleet, clock = make_sweep(
        tmp_path, [recipe], [FakeModel("m1")], restore_owner=2, timeouts=TIMEOUTS
    )
    sweep.executor = DaemonExecutor()  # the signal arrives while the smoke is in flight
    submitted = fleet._recipe_job

    def running(a: list[str]) -> tuple[int, Any]:
        code, document = submitted(a)
        if a[0] == "submit":
            document["state"] = "running"  # the Controller works on the job
        return code, document

    fleet._recipe_job = running
    asleep = smoke_job.smoke_job
    polling, gone = threading.Event(), threading.Event()
    request.addfinalizer(gone.set)

    def watch(_seconds: float) -> None:  # the smoke thread polls the running job
        polling.set()
        gone.wait(30)
        raise RuntimeError("this process is gone")

    monkeypatch.setattr(
        sweep_smoke, "smoke_job", partial(asleep, sleep=watch, now=lambda: 0.0)
    )
    sent = _send(
        signal.SIGTERM,
        clock,
        lambda: STOP_KEY in sweep.futures and polling.wait(30),
    )

    def finished_while_away() -> None:
        monkeypatch.setattr(sweep_smoke, "smoke_job", asleep)
        for job in fleet.jobs.values():
            job["state"] = "succeeded"

    return sweep, fleet, clock, sent, finished_while_away


@pytest.mark.parametrize("where", ["loading", "smoke", "job"])
def test_a_detached_sweep_leaves_its_work_running_and_the_next_process_finishes_it(
    where: str,
    tmp_path: Path,
    gateway: Gateway,
    monkeypatch: pytest.MonkeyPatch,
    request: pytest.FixtureRequest,
) -> None:
    if where == "loading":
        first, fleet, clock, sent, away = _mid_loading(tmp_path, gateway)
    elif where == "smoke":
        first, fleet, clock, sent, away = _mid_smoke(tmp_path, gateway)
    else:
        first, fleet, clock, sent, away = _mid_job(tmp_path, monkeypatch, request)
    # The signal arrives; the process leaves at once without touching the Controller.
    seen = len(fleet.calls)
    assert first.run() == 143
    assert sent
    saved = json.loads((tmp_path / "state.json").read_text())
    assert saved["slots"][STOP_KEY]["phase"] == (
        "loading" if where == "loading" else "smoking"
    )
    assert not fleet.writes(2)  # the owner profile is not restored by a detach
    assert not [c for c in _calls_after(fleet, seen) if c[:2] == ("profile", "cancel")]
    assert any(app["state"] == "running" for app in fleet.apps.values()) == (
        where == "loading"
    )

    # A fresh process, long after: it adopts the lane and ends it with a verdict.
    clock.hooks.clear()
    clock.t += GAP
    away()
    before = len(fleet.calls)
    again, _, _ = make_sweep(
        tmp_path,
        [FakeRecipe("a", load_seconds=900)]
        if where == "loading"
        else [FakeRecipe("a", adapter="artifact-job")]
        if where == "job"
        else [_measured()],
        [FakeModel("m1")],
        fleet=fleet,
        restore_owner=2,
        timeouts=TIMEOUTS,
    )
    assert again.run() == 0
    if where == "smoke":  # the adopted lane measured the launch that ran
        assert smoke_row(tmp_path)["measured_memory"]
    entry = again.state.recipes[STOP_KEY]
    assert entry["status"] == "passed"
    assert entry["attempts"] == 1
    later = _calls_after(fleet, before)
    assert not [c for c in later if c[:2] == ("profile", "cancel")]
    assert not [c for c in later if c[:2] == ("profile", "add")]  # not placed again
    assert fleet.writes(2)  # the finished run restores the owner profile
    if where == "job":  # the job the first process submitted is the one that finished
        assert [step for step, _ in fleet.job_calls].count("submit") == 1
    rows = [
        json.loads(line)
        for line in (tmp_path / "results.jsonl").read_text().splitlines()
    ]
    assert [
        r["status"] for r in rows if r["recipe"] == STOP_KEY and r["step"] == "smoke"
    ] == ["passed"]


def test_a_detach_inside_a_pass_leaves_the_last_deliberate_save(
    tmp_path: Path, gateway: Gateway, monkeypatch: pytest.MonkeyPatch
) -> None:
    sweep, fleet, _ = make_sweep(
        tmp_path,
        [FakeRecipe("a")],
        [FakeModel("m1")],
        gateway=gateway,
        restore_owner=2,
        timeouts=TIMEOUTS,
    )
    run = sweep.vk.run
    sent: list[int] = []

    def watched(*args: Any, **kwargs: Any) -> Any:
        recorded = sweep.state.recipes.get(STOP_KEY, {}).get("status") == "passed"
        if (
            recorded
            and not sent
            and threading.current_thread() is threading.main_thread()
        ):
            sent.append(0)  # the pass has counted its attempt and is reading the fleet
            os.kill(os.getpid(), signal.SIGTERM)
        return run(*args, **kwargs)

    monkeypatch.setattr(sweep.vk, "run", watched)
    assert sweep.run() == 143
    assert sent
    again, _, _ = make_sweep(
        tmp_path,
        [FakeRecipe("a")],
        [FakeModel("m1")],
        fleet=fleet,
        restore_owner=2,
        timeouts=TIMEOUTS,
    )
    assert again.run() == 0
    assert again.state.recipes[STOP_KEY]["status"] == "passed"
    assert (
        again.state.recipes[STOP_KEY]["attempts"] == 1
    )  # the half-recorded pass was not saved


def test_ctrl_c_still_cancels_the_load_and_restores_the_owner_profile(
    tmp_path: Path, gateway: Gateway
) -> None:
    sweep, fleet, clock = make_sweep(
        tmp_path,
        [FakeRecipe("a", load_seconds=900)],
        [FakeModel("m1")],
        gateway=gateway,
        restore_owner=2,
        timeouts=TIMEOUTS,
    )
    sent = _send(signal.SIGINT, clock, lambda: _phase(sweep) == "loading")
    assert sweep.run() == 130
    assert sent
    assert [c for c in fleet.writes(90) if c[:2] == ("profile", "cancel")]
    assert fleet.writes(2)
    saved = json.loads((tmp_path / "state.json").read_text())
    assert saved["recipes"][STOP_KEY]["status"] == "pending"
    assert saved["slots"] == {}


def _recipes() -> list[FakeRecipe]:
    return [FakeRecipe(name, (f"m{i}",)) for i, name in enumerate("abc", 1)]


def _models() -> list[FakeModel]:
    return [FakeModel(f"m{i}") for i in (1, 2, 3)]


def test_a_pause_file_drains_lanes_in_flight_starts_nothing_and_restores_the_owner(
    tmp_path: Path, gateway: Gateway
) -> None:
    sweep, fleet, clock = make_sweep(
        tmp_path, _recipes(), _models(), gateway=gateway, restore_owner=2
    )
    paused: list[int] = []

    def pause(_now: float) -> None:
        if not paused and sweep.state.slots:
            paused.append(len(sweep.state.slots))
            (tmp_path / PAUSE_FILE).write_text("")

    clock.hooks.append(pause)
    assert sweep.run() == 0
    statuses = {k: e["status"] for k, e in sweep.state.recipes.items()}
    assert paused
    # Exactly the lanes in flight when the file appeared reached a verdict; the rest never started.
    assert sorted(statuses.values()).count("passed") == paused[0]
    assert sorted(statuses.values()).count("pending") == 3 - paused[0]
    assert fleet.writes(2)  # the owner profile is back
    assert json.loads((tmp_path / "status.json").read_text())["stop"] == "drain"

    # Removing the file lets the next run carry on with what is left.
    (tmp_path / PAUSE_FILE).unlink()
    again, _, _ = make_sweep(
        tmp_path, _recipes(), _models(), fleet=fleet, restore_owner=2
    )
    assert again.run() == 0
    assert {e["status"] for e in again.state.recipes.values()} == {"passed"}


def test_removing_the_pause_file_during_a_drain_resumes_placement(
    tmp_path: Path, gateway: Gateway
) -> None:
    sweep, _, clock = make_sweep(tmp_path, _recipes(), _models(), gateway=gateway)
    pause = tmp_path / PAUSE_FILE

    created: list[int] = []
    modes: list[StopMode] = []

    def toggle(_now: float) -> None:
        if not modes or modes[-1] is not sweep.stop_mode:
            modes.append(sweep.stop_mode)
        if sweep.state.slots and not created:
            created.append(0)
            pause.write_text("")
        elif sweep.stop_mode is StopMode.DRAIN:
            pause.unlink(missing_ok=True)  # lanes are still in flight: carry on

    clock.hooks.append(toggle)
    assert sweep.run() == 0
    assert {e["status"] for e in sweep.state.recipes.values()} == {"passed"}
    assert modes[:3] == [StopMode.RUN, StopMode.DRAIN, StopMode.RUN]


def test_a_run_started_with_the_pause_file_places_nothing_and_keeps_the_pins(
    tmp_path: Path, gateway: Gateway
) -> None:
    sweep, fleet, _ = make_sweep(
        tmp_path, _recipes(), _models(), gateway=gateway, restore_owner=2
    )
    (tmp_path / PAUSE_FILE).write_text("")
    assert sweep.run() == 0
    assert {e["status"] for e in sweep.state.recipes.values()} == {"pending"}
    assert not [c for c in fleet.writes(90) if c[1] in ("add", "load", "cancel")]
    assert not [c for c in fleet.writes(91) if c[1] == "remove"]  # no model unpinned


def test_an_owner_window_ignores_the_pause_file(tmp_path: Path) -> None:
    window = Window(WindowKind.SOAK, frozenset({STOP_KEY}))
    sweep, _, _ = make_sweep(
        tmp_path, [FakeRecipe("a")], [FakeModel("m1")], window=window
    )
    (tmp_path / PAUSE_FILE).write_text("")
    sweep.observe_stop()
    assert sweep.stop_mode is StopMode.RUN


def test_a_mode_that_ends_the_run_stays_as_it_is() -> None:
    for ending in (StopMode.DETACH, StopMode.REFETCH, StopMode.CANCEL):
        assert all(stop_after(ending, event) is ending for event in StopEvent)
    # A drain finishes and leaves: an older source does not turn it into a detach.
    assert stop_after(StopMode.DRAIN, StopEvent.SOURCE_BEHIND) is StopMode.DRAIN


# ----------------------------------------------------------------------------
# --exit-when-source-behind: a detach that exits 75 so the supervisor fetches the source.

SOURCE = "src-commit-0"  # the commit the supervisor checked the sweep's source out at
NEWER = "vonk-forge/b"


def _behind(tmp_path: Path, recipes: list[FakeRecipe], **overrides: Any):
    return make_sweep(
        tmp_path,
        recipes,
        [FakeModel("m1")],
        restore_owner=2,
        timeouts=TIMEOUTS,
        exit_when_source_behind=True,
        **{"source_commit": SOURCE, **overrides},
    )


def test_a_newer_library_detaches_with_75_and_the_newer_source_finishes_the_lane(
    tmp_path: Path, gateway: Gateway
) -> None:
    sweep, fleet, clock = _behind(
        tmp_path, [FakeRecipe("a", load_seconds=300)], gateway=gateway
    )
    merged: list[int] = []

    def merge(_now: float) -> None:  # a recipe merges and publishes mid-load
        if not merged and _phase(sweep) == "loading":
            merged.append(0)
            fleet.recipes[NEWER] = FakeRecipe("b")
            fleet.library_commit = "lib-commit-2"

    clock.hooks.append(merge)
    seen = len(fleet.calls)
    assert sweep.run() == 75
    saved = json.loads((tmp_path / "state.json").read_text())
    assert saved["slots"][STOP_KEY]["phase"] == "loading"
    assert saved["source_refetch"] == "lib-commit-2"
    assert not [c for c in _calls_after(fleet, seen) if c[:2] == ("profile", "cancel")]
    assert not fleet.writes(2)  # the owner profile waits for the next process

    clock.hooks.clear()
    before = len(fleet.calls)
    again, _, _ = make_sweep(  # the supervisor's refetched source authors b
        tmp_path,
        [FakeRecipe("a", load_seconds=300), FakeRecipe("b")],
        [FakeModel("m1")],
        fleet=fleet,
        restore_owner=2,
        timeouts=TIMEOUTS,
        exit_when_source_behind=True,
        source_commit="lib-commit-2",
    )
    assert again.run() == 0
    assert {k: e["status"] for k, e in again.state.recipes.items()} == {
        STOP_KEY: "passed",
        NEWER: "passed",
    }
    assert again.state.recipes[STOP_KEY]["attempts"] == 1  # adopted, not placed again
    later = _calls_after(fleet, before)
    assert not [c for c in later if c[:2] == ("profile", "cancel")]
    assert fleet.writes(2)


def test_a_source_that_stays_behind_leaves_once_per_library_commit(
    tmp_path: Path, gateway: Gateway
) -> None:
    # The library serves b, which main no longer authors: a refetch cannot help.
    served = [FakeRecipe("a"), FakeRecipe("b")]
    authored = {STOP_KEY: "c1"}
    sweep, fleet, _ = _behind(tmp_path, served, gateway=gateway, authored=authored)
    assert sweep.run() == 75
    again, _, _ = _behind(tmp_path, served, fleet=fleet, authored=authored)
    assert (
        again.run() == 0
    )  # the same library commit: b is skipped as without the option
    assert again.state.recipes[STOP_KEY]["status"] == "passed"
    fleet.library_commit = "lib-commit-2"  # the next publish may try once more
    later, _, _ = _behind(tmp_path, served, fleet=fleet, authored=authored)
    assert later.run() == 75


def test_a_changed_recipe_refetches_once_then_waits_for_the_catalog(
    tmp_path: Path, gateway: Gateway
) -> None:
    served = [FakeRecipe("a", content="0" * 64)]
    authored = {STOP_KEY: "1" * 64}
    sweep, fleet, _ = _behind(tmp_path, served, gateway=gateway, authored=authored)
    assert sweep.run() == 75
    again, _, clock = _behind(tmp_path, served, fleet=fleet, authored=authored)
    start = clock.now()
    assert again.run() == 0  # the catalog really is behind: wait, then test it
    assert clock.now() - start >= again.cfg.source_wait_seconds


def test_a_new_library_commit_is_judged_only_once_its_pass_completes(
    tmp_path: Path,
) -> None:
    served = [FakeRecipe("a"), FakeRecipe("b"), FakeRecipe("c")]  # two pages of two
    authored = {STOP_KEY: "c1", "vonk-forge/c": "c1"}
    sweep, fleet, clock = _behind(tmp_path, served, authored=authored)
    sweep.refresh_catalog()  # a complete pass of lib-commit-1: b is missing
    sweep.state.data["source_refetch"] = fleet.library_commit  # already left for it
    assert not sweep.leave_for_newer_source()
    fleet.library_commit = "lib-commit-2"
    sweep.recipe_list.pass_done_at = sweep.model_list.pass_done_at = -1e18
    judged: list[tuple[bool, bool]] = []
    for _ in range(20):
        sweep.advance_catalog(clock.now())
        if sweep.library_commit == "lib-commit-2":
            judged.append((sweep.recipe_list.in_pass, sweep.leave_for_newer_source()))
        if judged and not judged[-1][0]:
            break
    # The first page already names the new commit; only the completed pass decides.
    assert judged[0] == (True, False)
    assert judged[-1] == (False, True)


def test_a_source_at_the_library_commit_never_leaves(
    tmp_path: Path, gateway: Gateway
) -> None:
    sweep, _, _ = _behind(
        tmp_path,
        [FakeRecipe("a"), FakeRecipe("b")],
        gateway=gateway,
        authored={STOP_KEY: "c1"},
        source_commit="lib-commit-1",  # what the fake library serves
    )
    assert sweep.run() == 0
    assert sweep.state.recipes[STOP_KEY]["status"] == "passed"


def test_a_failed_smoke_on_cases_older_than_the_catalog_commit_is_not_a_verdict(
    tmp_path: Path, gateway: Gateway
) -> None:
    # Same content, but the library commit it was served at is newer than the source's:
    # the smoke cases (not part of the identity) may be stale, so a failure is not recorded.
    gateway.broken.add("a")
    sweep, fleet, _ = _behind(tmp_path, [FakeRecipe("a")], gateway=gateway)
    assert sweep.run() == 75
    saved = json.loads((tmp_path / "state.json").read_text())
    assert saved["source_refetch"] == fleet.library_commit
    assert saved["slots"][STOP_KEY]["phase"] == "smoking"
    assert sweep.state.recipes[STOP_KEY].get("status") != "deferred"
    gateway.broken.clear()  # the newer source's cases fit the recipe
    again, _, _ = _behind(
        tmp_path, [FakeRecipe("a")], fleet=fleet, source_commit=fleet.library_commit
    )
    assert again.run() == 0
    assert again.state.recipes[STOP_KEY]["status"] == "passed"


def test_a_second_failed_smoke_of_the_same_tick_records_nothing_either(
    tmp_path: Path,
) -> None:
    sweep, fleet, _ = _behind(tmp_path, [FakeRecipe("a")])
    commit = fleet.library_commit
    assert sweep.smoke_behind_source(commit)  # the first lane decides: leave
    assert sweep.stop_mode is StopMode.REFETCH
    assert sweep.smoke_behind_source(commit)  # the second must not record its failure
    assert sweep.leave_for_newer_source()


def test_a_failed_save_records_no_failure_and_leaves_the_smoke_to_run_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sweep, fleet, _ = _behind(tmp_path, [FakeRecipe("a")])

    def refuse() -> None:
        raise OSError("disk full")

    monkeypatch.setattr(sweep.state, "save", refuse)
    assert sweep.smoke_behind_source(fleet.library_commit)  # nothing recorded
    assert sweep.stop_mode is StopMode.RUN
    assert sweep.state.data["source_refetch"] == ""  # the next pass decides again


def test_a_smoke_that_still_fails_on_the_newer_source_is_recorded_and_the_sweep_stays(
    tmp_path: Path, gateway: Gateway
) -> None:
    gateway.broken.add("a")
    sweep, fleet, _ = _behind(tmp_path, [FakeRecipe("a")], gateway=gateway)
    assert sweep.run() == 75
    again, _, _ = _behind(
        tmp_path, [FakeRecipe("a")], fleet=fleet
    )  # same commit, left once
    assert again.run() == 0
    assert again.state.recipes[STOP_KEY]["status"] == "deferred"


def test_a_passing_smoke_on_an_older_source_does_not_restart_the_sweep(
    tmp_path: Path, gateway: Gateway
) -> None:
    sweep, _, _ = _behind(tmp_path, [FakeRecipe("a")], gateway=gateway)
    assert sweep.run() == 0
    assert sweep.state.recipes[STOP_KEY]["status"] == "passed"
    assert sweep.state.data["source_refetch"] == ""
    assert sweep.stop_mode is StopMode.RUN


# ----------------------------------------------------------------------------
# Resume after a crash, Ctrl-C, owner safety, and fixes feeding back.


def _lifecycle_recipes() -> list[FakeRecipe]:
    return [
        FakeRecipe("a", ("m1",)),
        FakeRecipe("b", ("m2",)),
        FakeRecipe("c", ("m3",)),
    ]


def _lifecycle_models() -> list[FakeModel]:
    return [FakeModel("m1"), FakeModel("m2"), FakeModel("m3")]


def _crash_after(clock, seconds: float, exception: BaseException) -> None:
    start = clock.now()
    fired = []

    def hook(now: float) -> None:
        if now - start >= seconds and not fired:
            fired.append(True)
            raise exception

    clock.hooks.append(hook)


def test_resume_after_a_crash_skips_finished_recipes_and_adopts_the_load(
    tmp_path: Path, gateway: Gateway
) -> None:
    sweep, fleet, clock = make_sweep(
        tmp_path, _lifecycle_recipes(), _lifecycle_models(), gateway=gateway
    )

    def reboot(
        _now: float,
    ) -> None:  # the machine dies while the third recipe is loading
        if sweep.state.slots and any(
            e["status"] == "passed" for e in sweep.state.recipes.values()
        ):
            raise RuntimeError("machine rebooted")

    clock.hooks.append(reboot)
    with pytest.raises(RuntimeError):
        sweep.run()
    saved = json.loads((tmp_path / "state.json").read_text())
    passed_before = {k for k, e in saved["recipes"].items() if e["status"] == "passed"}
    assert passed_before
    assert saved["slots"]
    clock.hooks.clear()
    again, _, _ = make_sweep(
        tmp_path, _lifecycle_recipes(), _lifecycle_models(), fleet=fleet
    )
    assert again.run() == 0
    assert {e["status"] for e in again.state.recipes.values()} == {"passed"}
    # Each recipe was tested exactly once: a recipe qualified before the crash is never added again.
    adds = [c[2] for p, c in fleet.calls if p == 90 and c[:2] == ("profile", "add")]
    assert sorted(adds) == sorted({f"vonk-forge/{s}" for s in "abc"})
    assert len(adds) == 3
    lines = [
        json.loads(x) for x in (tmp_path / "results.jsonl").read_text().splitlines()
    ]
    assert sorted(x["recipe"] for x in lines) == sorted(
        {f"vonk-forge/{s}" for s in "abc"}
    )


def test_ctrl_c_cancels_the_lane_load_and_requeues(
    tmp_path: Path, gateway: Gateway
) -> None:
    sweep, fleet, clock = make_sweep(
        tmp_path,
        [FakeRecipe("a", load_seconds=900)],
        [FakeModel("m1")],
        gateway=gateway,
    )
    _crash_after(clock, 200, KeyboardInterrupt())
    assert sweep.run() == 130
    cancels = [c for p, c in fleet.calls if c[:2] == ("profile", "cancel")]
    assert cancels
    assert cancels[0][3:] == ("--yes", "--detach")
    assert {p for p, c in fleet.calls if c[:2] == ("profile", "cancel")} == {90}
    state = json.loads((tmp_path / "state.json").read_text())
    assert state["recipes"]["vonk-forge/a"]["status"] == "pending"  # not blamed
    assert state["slots"] == {}
    assert state["loads"] == {}
    assert fleet.profiles[90]["assignments"] == []


def test_owner_load_pauses_the_sweep_and_requeues_without_blame(
    tmp_path: Path, gateway: Gateway
) -> None:
    sweep, fleet, clock = make_sweep(
        tmp_path,
        _lifecycle_recipes(),
        _lifecycle_models(),
        gateway=gateway,
        owner_hold_seconds=100,
    )
    start = clock.now()
    window: list[float] = []

    def owner(now: float) -> None:
        if now - start >= 100 and not window:
            fleet.owner_load(2, duration=1000)
            window.append(now)

    clock.hooks.append(owner)
    assert sweep.run() == 0
    assert {e["status"] for e in sweep.state.recipes.values()} == {"passed"}
    assert all(
        e["attempts"] == 1 for e in sweep.state.recipes.values()
    )  # preemption cost no attempt
    # No load was submitted while the owner's application ran (and the hold after it).
    submitted = [
        t
        for t, (p, c) in zip(fleet.call_times, fleet.calls, strict=False)
        if p == 90 and c[:3] == ("profile", "load", "--yes")
    ]
    assert not [t for t in submitted if window[0] < t < window[0] + 1000 + 100]
    assert not fleet.writes(2)  # nothing the sweep did touched profile 2


def test_restore_owner_profile_loads_it_last(tmp_path: Path, gateway: Gateway) -> None:
    sweep, fleet, _ = make_sweep(
        tmp_path, [FakeRecipe("a")], [FakeModel("m1")], gateway=gateway, restore_owner=2
    )
    sweep.run()
    last = [(p, c) for p, c in fleet.calls if c[:2] == ("profile", "load")][-1]
    assert last[0] == 2
    assert "--yes" in last[1]
    assert not [
        c for p, c in fleet.calls if p == 90 and c[:3] == ("profile", "load", "--yes")
    ][1:]  # no stop load: restoring replaces it


def test_a_changed_recipe_document_requeues_only_that_recipe(
    tmp_path: Path, gateway: Gateway
) -> None:
    recipes = [
        FakeRecipe("good", ("1" * 64,), content="c" * 64),
        FakeRecipe(
            "bad",
            ("2" * 64,),
            content="c" * 64,
            fail_load="runtime_process_exited: exit_cause=bad_arguments exception=driver mismatch",
            fail_phase="start",
        ),
        FakeRecipe("same", ("3" * 64,), content="c" * 64),
    ]
    models = [FakeModel("1" * 64), FakeModel("2" * 64), FakeModel("3" * 64)]
    sweep, fleet, _ = make_sweep(tmp_path, recipes, models, gateway=gateway)
    sweep.run()
    failed = sweep.state.recipes["vonk-forge/bad"]
    assert failed["status"] == "failed"
    assert failed["evidence"]
    assert failed["evidence_bundle"]
    failed["diagnostics"] = ["read of the failed attempt"]
    sweep.state.save()
    # A fix lands: the refresh publishes new revisions of `bad` (fixed) and `good` (touched).
    fleet.recipes["vonk-forge/bad"].content = "d" * 64
    fleet.recipes["vonk-forge/bad"].fail_load = None
    fleet.recipes["vonk-forge/good"].content = "d" * 64
    again, _, _ = make_sweep(tmp_path, recipes, models, fleet=fleet)
    again.refresh_catalog()
    states = {
        k.split("/")[1]: (e["status"], e.get("requeued_because"))
        for k, e in again.state.recipes.items()
    }
    assert states["bad"] == ("pending", "failed-on-older-revision")
    assert states["good"] == ("pending", "passed-on-older-revision")
    assert states["same"] == ("passed", None)
    # The old attempt's proof does not describe the new content.
    proof = {"evidence", "evidence_bundle", "diagnostics"}
    assert not proof & again.state.recipes["vonk-forge/bad"].keys()
    # Failures first, revalidation of old passes last.
    again.pending()
    assert again.run() == 0
    assert again.state.recipes["vonk-forge/bad"]["status"] == "passed"
    assert again.state.recipes["vonk-forge/bad"]["content_sha256"] == "d" * 64
    assert (
        again.state.recipes["vonk-forge/same"]["content_sha256"] == "c" * 64
    )  # untouched, not retested


def test_changed_smoke_cases_ask_a_failed_recipe_again_once_and_never_a_passed_one(
    tmp_path: Path, gateway: Gateway
) -> None:
    good = FakeRecipe("good", ("1" * 64,), content="a" * 64)
    bad = FakeRecipe("bad", ("2" * 64,), content="b" * 64)
    models = [FakeModel("1" * 64), FakeModel("2" * 64)]
    fleet = FakeFleet(FakeClock(), [good, bad], models, gateway.start())

    def process(answer: str) -> Any:
        """A process whose source expects ``answer`` of `bad` and also changed `good`'s case."""
        sweep, _, _ = make_sweep(tmp_path, [good, bad], models, fleet=fleet)
        document = sweep.defs.document
        templates = document["service_case_templates"]
        reply = {"kind": "path.equals", "path": "choices.0.message.content"}
        templates["BAD"] = {
            **templates["A391"],
            "assertions": [{**reply, "value": answer}],
        }
        templates["GOOD"] = {
            **templates["A391"],
            "timeout_seconds": 100 + len(answer),
        }
        document["service_recipes"][bad.key]["smoke_cases"] = ["BAD"]
        document["service_recipes"][good.key]["smoke_cases"] = ["GOOD"]
        return sweep

    first = process("1")
    first.run()
    recipes = list(first.recipes.values())

    def due(sweep: Any) -> set[str]:
        return retesting(recipes, 2, sweep.state.data, tmp_path, sweep.defs)

    assert first.state.entry(bad.key)["status"] == RecipeStatus.FAILED
    assert due(first) == set()

    second = process("22")  # another case, wrong again
    assert due(second) == {bad.key}
    second.refresh_catalog()
    entry = second.state.entry(bad.key)
    assert entry["requeued_because"] == RetestReason.FAILED_OLDER_SMOKE
    assert second.state.entry(good.key)["status"] == RecipeStatus.PASSED
    gateway.broken.add("bad")  # this time every request is refused: a deferral
    second.run()
    second.refresh_catalog()
    assert second.state.entry(bad.key)["status"] == RecipeStatus.DEFERRED
    assert second.state.entry(bad.key)["phase"] == "smoke"
    assert due(second) == set()  # once per change, never a loop

    gateway.broken.clear()
    fixed = process("391")
    assert due(fixed) == {bad.key}
    fixed.run()
    assert fixed.state.entry(bad.key)["status"] == RecipeStatus.PASSED


def test_no_revalidate_keeps_old_passes(tmp_path: Path, gateway: Gateway) -> None:
    sweep, fleet, _ = make_sweep(
        tmp_path,
        [FakeRecipe("good", ("1" * 64,), content="c" * 64)],
        [FakeModel("1" * 64)],
        gateway=gateway,
    )
    sweep.run()
    fleet.recipes["vonk-forge/good"].content = "d" * 64
    again, _, _ = make_sweep(
        tmp_path,
        [FakeRecipe("good", ("1" * 64,), content="c" * 64)],
        [FakeModel("1" * 64)],
        fleet=fleet,
        revalidate_passes=False,
    )
    again.refresh_catalog()
    assert again.state.recipes["vonk-forge/good"]["status"] == "passed"


def test_the_status_files_describe_lanes_queue_throughput_and_clusters(
    tmp_path: Path, gateway: Gateway
) -> None:
    recipes = [
        FakeRecipe("a", ("m1",)),
        FakeRecipe(
            "b",
            ("m2",),
            fail_load="runtime_process_exited: exit_cause=bad_arguments exception=driver mismatch",
            fail_phase="start",
        ),
    ]
    sweep, _, clock = make_sweep(
        tmp_path,
        recipes,
        [FakeModel("m1"), FakeModel("m2")],
        gateway=gateway,
        status_seconds=0,
    )
    seen: list[dict[str, Any]] = []

    def watch(_now: float) -> None:
        if (tmp_path / "status.json").exists():
            seen.append(json.loads((tmp_path / "status.json").read_text()))

    clock.hooks.append(watch)
    sweep.run()
    midway = next(s for s in seen if any(lane for lane in s["lanes"].values()))
    assert set(midway["lanes"]) == {"spark-a", "spark-b"}
    assert "downloads" in midway
    assert "eta" in midway
    assert "queue" in midway
    final = json.loads((tmp_path / "status.json").read_text())
    assert final["counts"] == {"passed": 1, "failed": 1}
    assert final["failure_clusters"][0]["count"] == 1


def test_a_profile_that_already_holds_someone_elses_assignments_is_never_adopted(
    tmp_path: Path, gateway: Gateway
) -> None:
    sweep, fleet, _ = make_sweep(
        tmp_path, [FakeRecipe("a")], [FakeModel("m1")], gateway=gateway
    )
    fleet.profiles[90] = {
        "revision": 4,
        "assignments": [
            {
                "recipe_selector": "x/y",
                "spark_ids": ["spark-a"],
                "assignment_name": "mine",
                "desired_state": "running",
            }
        ],
        "latest": None,
    }
    with pytest.raises(RuntimeError, match="profile 90 already holds"):
        sweep.run()
    assert not fleet.writes(90)  # not one write to the foreign profile


def test_the_sweep_profiles_are_labelled_so_a_rerun_recognises_them(
    tmp_path: Path, gateway: Gateway
) -> None:
    sweep, fleet, _ = make_sweep(
        tmp_path, [FakeRecipe("a")], [FakeModel("m1")], gateway=gateway
    )
    sweep.run()
    assert fleet.profiles[90]["labels"] == {"purpose": "hardware-sweep"}
    assert fleet.profiles[91]["labels"] == {"purpose": "hardware-sweep"}


def test_waiting_for_someone_elses_long_download_is_not_being_stuck(
    tmp_path: Path, gateway: Gateway
) -> None:
    sweep, fleet, clock = make_sweep(
        tmp_path, [FakeRecipe("a")], [FakeModel("m1")], gateway=gateway
    )
    # The operator's own prefetch: one long download, far longer than the 30 idle ticks of the stuck guard.
    fleet.ops["op-ext"] = {
        "id": "op-ext",
        "recipe": "vonk-forge/a",
        "state": "running",
        "started": clock.now(),
        "duration": 3000.0,
        "request": "ext",
        "bytes": 20 * 10**9,
    }
    assert sweep.run() == 0
    assert sweep.state.recipes["vonk-forge/a"]["status"] == "passed"
    assert not [c for _, c in fleet.calls if c[:2] == ("recipe", "download")]


def test_a_fresh_state_directory_never_replays_an_old_runs_requests(
    tmp_path: Path, gateway: Gateway
) -> None:
    first, fleet, _ = make_sweep(
        tmp_path / "one", [FakeRecipe("a")], [FakeModel("m1")], gateway=gateway
    )
    first.run()
    second, _, _ = make_sweep(
        tmp_path / "two", [FakeRecipe("a")], [FakeModel("m1")], fleet=fleet
    )
    fleet.recipes["vonk-forge/a"].local = "not_cached"
    fleet.models["m1"].local = "not_cached"
    second.run()

    def keys(verb: tuple[str, ...]) -> list[str]:
        return [
            c[c.index("--request-key") + 1]
            for _, c in fleet.calls
            if c[: len(verb)] == verb and "--request-key" in c
        ]

    loads = keys(("profile", "load", "--yes"))
    downloads = keys(("recipe", "download"))
    assert len(set(loads)) == len(loads)
    assert len(set(downloads)) == len(downloads)
    assert (
        second.state.recipes["vonk-forge/a"]["status"] == "passed"
    )  # and the replayed answer was not mistaken for new work


def test_a_spark_offline_for_a_moment_does_not_rewrite_recorded_results(
    tmp_path: Path, gateway: Gateway
) -> None:
    dual = FakeRecipe("dual", node_count=2)
    sweep, _, _ = make_sweep(tmp_path, [dual], [FakeModel("m1")], gateway=gateway)
    sweep.run()
    assert sweep.state.recipes["vonk-forge/dual"]["status"] == "passed"
    sweep._reconcile_entry(sweep.recipes["vonk-forge/dual"], enrolled_sparks=1)
    assert sweep.state.recipes["vonk-forge/dual"]["status"] == "passed"


def test_the_first_placement_clears_what_else_the_sparks_run(
    tmp_path: Path, gateway: Gateway
) -> None:
    sweep, fleet, _ = make_sweep(
        tmp_path, [FakeRecipe("a")], [FakeModel("m1")], gateway=gateway
    )
    fleet.runs.append(
        {
            "alias": "owner-glm",
            "recipe": "x",
            "run_id": "run-owner",
            "node_ids": ["spk_a", "spk_b"],
            "ready": True,
        }
    )
    sweep.run()
    ops = [
        (c[1], c[2] if c[1] == "add" else "")
        for p, c in fleet.calls
        if p == 90 and c[0] == "profile" and c[1] in ("load", "add")
    ]
    assert ops[0][0] == "load"
    assert ("add", "vonk-forge/a") in ops
    assert all(r["alias"] != "owner-glm" for r in fleet.runs)
    assert sweep.state.recipes["vonk-forge/a"]["status"] == "passed"


def test_an_idle_fleet_needs_no_clearing_and_a_noop_rerun_changes_nothing(
    tmp_path: Path, gateway: Gateway
) -> None:
    sweep, fleet, _ = make_sweep(
        tmp_path, [FakeRecipe("a")], [FakeModel("m1")], gateway=gateway, restore_owner=2
    )
    sweep.run()
    first_loads = [
        c for p, c in fleet.calls if p == 90 and c[:3] == ("profile", "load", "--yes")
    ]
    assert len(first_loads) == 1  # the real load; no clearing step on an idle fleet
    before = len(fleet.calls)
    again, _, _ = make_sweep(
        tmp_path, [FakeRecipe("a")], [FakeModel("m1")], fleet=fleet, restore_owner=2
    )
    again.run()
    assert not [
        c for _, c in fleet.calls[before:] if c[:2] == ("profile", "load")
    ]  # nothing to restore: nothing was touched


# ----------------------------------------------------------------------------
# A pass reads its independent observations at once, once each, and sleeps to its poll deadline.


def _command(argv) -> tuple[str, ...]:
    words = [a for a in argv[1:] if a not in ("--json", "--no-input")]
    while words and words[0] == "--profile":
        words = words[2:]
    return tuple(words[:2])


def _sweep(tmp_path: Path):
    sweep, fleet, clock = make_sweep(
        tmp_path, [FakeRecipe("a", ("m1",))], [FakeModel("m1")]
    )
    sweep.state.slots["vonk-forge/a"] = {
        "phase": "finished",
        "alias": "sweep-a",
    }  # a fleet read is due
    return sweep, fleet, clock


def test_the_reads_of_a_pass_overlap(tmp_path: Path) -> None:
    sweep, _, _ = _sweep(tmp_path)
    inner = sweep.vk.runner
    # 3 owner profiles + platform + fleet: all five must be in flight together.
    barrier = threading.Barrier(5, timeout=5)

    def runner(argv, timeout):
        if _command(argv) in {("profile", "progress"), ("platform",), ("fleet",)}:
            barrier.wait()
        return inner(argv, timeout)

    sweep.vk.runner = runner
    sweep._observe_concurrently()  # a serial pass would time the barrier out
    assert not barrier.broken
    assert set(sweep._reads) == {"platform", "fleet"}
    assert set(sweep.guard.reads) == {1, 2, 3}


def test_owner_reads_of_a_pass_are_one_list_plus_one_per_existing_owner_profile(
    tmp_path: Path,
) -> None:
    sweep, fleet, _ = _sweep(tmp_path)
    for number in (7, 91):  # 91 is the sweep's own profile, outside the range
        fleet.profiles[number] = fleet._empty()
    inner = sweep.vk.runner
    seen: list[tuple[str, ...]] = []

    def runner(argv, timeout):
        seen.append(_command(argv))
        return inner(argv, timeout)

    sweep.vk.runner = runner
    sweep._observe_concurrently()
    assert seen.count(("profile", "list")) == 1
    assert seen.count(("profile", "progress")) == 4
    assert set(sweep.guard.reads) == {1, 2, 3, 7}


def test_a_tick_reads_each_observation_once_and_errors_reach_their_consumers(
    tmp_path: Path,
) -> None:
    sweep, _, _ = _sweep(tmp_path)
    inner = sweep.vk.runner
    seen: list[tuple[str, ...]] = []

    def runner(argv, timeout):
        seen.append(_command(argv))
        if _command(argv) == ("fleet",):
            return 1, "", "boom"
        if _command(argv) == ("profile", "progress") and "2" in argv:
            return 1, "", "boom"
        return inner(argv, timeout)

    sweep.vk.runner = runner
    sweep.tick()
    # advance_slots took the prefetched (failed) fleet read: blind, no second read of its own.
    assert sweep.blind
    assert seen.count(("platform",)) == 1
    # The unreadable owner profile reached guard.check as an unreadable profile.
    assert "owner-profile-2" in sweep.state.data["infra"]
    assert seen.count(("profile", "progress")) >= 3
    assert not sweep._reads
    assert not sweep.guard.reads
    assert "tick" not in sweep.state.data["infra"]  # the pass ran to its end


def test_a_read_error_surfaces_at_its_consumer() -> None:
    def boom() -> None:
        raise RuntimeError("down")

    done = gather({"ok": lambda: 1, "bad": boom}, DaemonExecutor())
    assert done["ok"].result() == 1
    with pytest.raises(RuntimeError):
        done["bad"].result()


@pytest.mark.parametrize(
    ("work", "sleep_for"), [(4.0, 6.0), (15.0, 0.0), (-30.0, 10.0)]
)
def test_the_loop_sleeps_to_the_poll_deadline(
    tmp_path: Path, work: float, sleep_for: float
) -> None:
    sweep, _, clock = make_sweep(
        tmp_path, [FakeRecipe("a", ("m1",))], [FakeModel("m1")]
    )
    slept: list[float] = []
    real_sleep = clock.sleep

    def sleep(seconds: float) -> None:
        slept.append(seconds)
        real_sleep(seconds)

    def tick() -> None:
        clock.t += (
            work  # a pass inside, past, or (clock stepped back) before the 10 s poll
        )

    clock.sleep = sleep
    sweep.tick = tick
    sweep.done = lambda: len(slept) >= 3
    sweep.cfg.watch_seconds = 0
    sweep.run()
    assert slept[:3] == [sleep_for] * 3


def test_the_lane_progress_reads_of_a_poll_overlap(tmp_path: Path) -> None:
    sweep, _, _ = _sweep(tmp_path)
    sweep.state.data["loads"] = {
        key: {"request_key": key, "app_id": f"{key}-app"} for key in ("l1", "l2", "l3")
    }
    inner = sweep.vk.runner
    barrier = threading.Barrier(3, timeout=5)

    def runner(argv, timeout):
        # The first read of each lane names its application; the by-key retry does not.
        if _command(argv) == ("profile", "progress") and "--load" in argv:
            barrier.wait()  # releases only when every lane's first read is in flight
        return inner(argv, timeout)

    sweep.vk.runner = runner
    sweep.poll_application()


def test_the_startup_client_checks_overlap(tmp_path: Path) -> None:
    sweep, _, _ = _sweep(tmp_path)
    inner = sweep.vk.runner
    barrier = threading.Barrier(3, timeout=5)

    def runner(argv, timeout):
        if _command(argv) in {("--version",), ("platform",), ("update",)}:
            barrier.wait()
        return inner(argv, timeout)

    sweep.vk.runner = runner
    sweep.check_client()  # a serial check would time the barrier out


def test_a_lane_whose_read_fails_leaves_the_others_observed(tmp_path: Path) -> None:
    sweep, fleet, _ = _sweep(tmp_path)
    sweep.state.data["loads"] = {
        key: {"request_key": key, "app_id": f"{key}-app"} for key in ("a", "b")
    }
    fleet.observations.extend(
        [
            (
                ("profile", "progress", "--load", "a-app"),
                2,
                {"error_type": "control_api", "code": "http.503", "http_status": 503},
            ),
            (
                ("profile", "progress", "--load", "b-app"),
                0,
                {"id": "b-app", "state": "succeeded"},
            ),
        ]
    )
    assert not sweep.poll_application()
    assert sweep.state.data["apps"]["b"]["state"] == "succeeded"
    assert "b" not in sweep.state.data["loads"]
    assert "a" in sweep.state.data["loads"]
    assert sweep.unobserved_loads == {"a"}


def test_the_download_progress_reads_of_a_poll_overlap(tmp_path: Path) -> None:
    sweep, _, _ = _sweep(tmp_path)
    sweep.state.downloads.update(
        {
            f"vonk-forge/d{n}": {"request_key": f"k{n}", "operation_id": f"op{n}"}
            for n in range(3)
        }
    )
    inner = sweep.vk.runner
    barrier = threading.Barrier(3, timeout=5)

    def runner(argv, timeout):
        if _command(argv) == ("recipe", "progress"):
            barrier.wait()
        return inner(argv, timeout)

    sweep.vk.runner = runner
    sweep.prefetcher._poll()  # serial reads would time the barrier out


def test_gather_runs_at_most_limit_reads_together() -> None:
    barrier = threading.Barrier(2, timeout=5)
    lock = threading.Lock()
    running = peak = 0

    def read() -> None:
        nonlocal running, peak
        with lock:
            running += 1
            peak = max(peak, running)
        barrier.wait()  # two reads must be in flight together to pass
        with lock:
            running -= 1

    outcomes = gather({str(n): read for n in range(4)}, DaemonExecutor(), limit=2)
    assert all(o.error is None for o in outcomes.values())
    assert peak == 2

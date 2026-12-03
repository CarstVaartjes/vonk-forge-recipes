"""The command line, the plan, the report, the evidence files and the issue filing."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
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
)

from spark_sweep import cli, job_media
from spark_sweep.cli import main
from spark_sweep.evidence_publisher import SweepEvidenceExit
from spark_sweep.issues import LABEL, file_issues, title_for
from spark_sweep.qualification import history_evidence
from spark_sweep.state import ResultsLog, StateLock
from spark_sweep.vonkctl import Vonkctl
from vonk_forge_contracts import QualificationOutcome, RecipeQualificationEvidence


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
                "schema": 1,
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


def test_the_entry_point_is_executable() -> None:
    tool = ROOT / "tools" / "sweep-recipes"
    assert tool.stat().st_mode & 0o111
    subprocess.run(
        [sys.executable, str(tool), "--help"],
        capture_output=True,
        text=True,
        check=True,
    )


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

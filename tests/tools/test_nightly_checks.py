"""The nightly run judges every whole-tree check and reports only the failing ones."""

from __future__ import annotations

from pathlib import Path

from repo_root import ROOT

from recipe_tooling import nightly_checks


def test_every_check_tool_is_run_nightly_or_says_why_not() -> None:
    tools = {path.name for path in (ROOT / "tools").glob("check-*")}
    nightly = {
        name for name in nightly_checks.whole_tree(ROOT) if name.startswith("check-")
    }
    assert nightly.isdisjoint(nightly_checks.NOT_NIGHTLY)
    assert nightly | set(nightly_checks.NOT_NIGHTLY) == tools
    for argv in nightly_checks.whole_tree(ROOT).values():
        assert (ROOT / argv[0]).is_file()


def test_one_failing_check_is_reported_and_the_others_still_run(tmp_path: Path) -> None:
    passes = tmp_path / "passes"
    passes.write_text("print('all good')\n")
    fails = tmp_path / "fails"
    fails.write_text("import sys\nprint('recipe-a: wrong')\nsys.exit(1)\n")
    results = nightly_checks.run_checks(
        {"fails": [str(fails)], "passes": [str(passes)]}, tmp_path, jobs=2
    )
    assert [(r.name, r.returncode) for r in results] == [("fails", 1), ("passes", 0)]
    body = nightly_checks.issue_body(results)
    assert "recipe-a: wrong" in body
    assert "all good" not in body
    assert nightly_checks.issue_body([results[1]]) == ""


def test_a_hung_check_is_stopped_and_reported(tmp_path: Path) -> None:
    hangs = tmp_path / "hangs"
    hangs.write_text("import time\nprint('started', flush=True)\ntime.sleep(60)\n")
    passes = tmp_path / "passes"
    passes.write_text("pass\n")
    results = nightly_checks.run_checks(
        {"hangs": [str(hangs)], "passes": [str(passes)]}, tmp_path, seconds=1
    )
    assert [(r.name, r.returncode != 0) for r in results] == [
        ("hangs", True),
        ("passes", False),
    ]

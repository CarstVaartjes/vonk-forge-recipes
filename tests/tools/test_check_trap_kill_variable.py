"""A script whose trap kills one variable fails; the job-list kill passes."""

from __future__ import annotations

import json

import pytest

from recipe_tooling.checks import trap_kill_variable as guard

REFUSED = "trap 'echo got TERM; kill " + '"$nap"' + " 2>/dev/null; exit 0' TERM"
ACCEPTED = "trap 'kill $(jobs -p) 2>/dev/null; exit 0' TERM"


def test_a_trap_that_kills_one_variable_is_refused() -> None:
    assert guard.scan(REFUSED + "\n", {1}) == [1]


@pytest.mark.parametrize("spelling", ['kill -TERM -- "$nap"', 'kill -s TERM "$nap"'])
def test_option_spellings_are_refused(spelling: str) -> None:
    assert guard.scan(f"trap '{spelling}; exit 143' TERM\n", {1}) == [1]


def test_the_job_list_kill_and_old_lines_pass() -> None:
    assert guard.scan(ACCEPTED + "\n", {1}) == []
    assert guard.scan(REFUSED + "\n", set()) == []


def test_an_added_adapter_launcher_line_is_refused(tmp_path) -> None:
    launcher = tmp_path / "adapters" / "x" / "y" / "launch"
    launcher.parent.mkdir(parents=True)
    launcher.write_text(REFUSED + "\n", encoding="utf-8")
    diff = (
        "diff --git a/adapters/x/y/launch b/adapters/x/y/launch\n"
        "new file mode 100755\n--- /dev/null\n+++ b/adapters/x/y/launch\n"
        "@@ -0,0 +1 @@\n+" + REFUSED + "\n"
    )
    assert guard.check(tmp_path, diff) == [
        f"adapters/x/y/launch:1: trap kills one variable; {guard.ADVICE}"
    ]
    assert guard.is_judged_file("adapters/x/start.sh")
    assert not guard.is_judged_file("adapters/x/tool.py")


def test_a_verbatim_creator_copy_is_skipped(tmp_path) -> None:
    adapter = tmp_path / "adapters" / "x" / "y"
    adapter.mkdir(parents=True)
    manifest = {"source": {"repo": "c/r", "commit": "a" * 40}, "ours": ["ours"]}
    (adapter / "vendored-upstream.json").write_text(json.dumps(manifest))
    for name in ("creator", "ours"):
        (adapter / name).write_text(REFUSED + "\n", encoding="utf-8")
    diff = "".join(
        f"+++ b/adapters/x/y/{name}\n@@ -0,0 +1 @@\n+{REFUSED}\n"
        for name in ("creator", "ours")
    )
    assert [p.split(":")[0] for p in guard.check(tmp_path, diff)] == [
        "adapters/x/y/ours"
    ]

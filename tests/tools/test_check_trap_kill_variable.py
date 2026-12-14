"""A test fake whose trap kills one variable fails; the job-list kill passes."""

from __future__ import annotations

from recipe_tooling.checks import trap_kill_variable as guard

REFUSED = "trap 'echo got TERM; kill " + '"$nap"' + " 2>/dev/null; exit 0' TERM"
ACCEPTED = "trap 'kill $(jobs -p) 2>/dev/null; exit 0' TERM"


def test_a_trap_that_kills_one_variable_is_refused() -> None:
    assert guard.scan(REFUSED + "\n", {1}) == [1]


def test_the_job_list_kill_and_old_lines_pass() -> None:
    assert guard.scan(ACCEPTED + "\n", {1}) == []
    assert guard.scan(REFUSED + "\n", set()) == []

"""The check phase runs every check, reports every failure, and never passes a check unrun."""

from __future__ import annotations

import pytest

from recipe_tooling import added_lines, cli


def test_every_check_runs_and_each_failure_fails_the_phase(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ran: list[str] = []

    def command(name: str, verdict: int | Exception):
        def main(argv: list[str]) -> int:
            ran.append(name)
            if isinstance(verdict, Exception):
                raise verdict
            return verdict

        return main

    verdicts: dict[str, int | Exception] = {
        "first": 0,
        "raises": RuntimeError("broken check"),
        "middle": 0,
        "fails": 1,
        "last": 0,
    }
    monkeypatch.setattr(cli, "PHASE", tuple(cli.PhaseCheck(name) for name in verdicts))
    monkeypatch.setattr(
        cli, "COMMANDS", {name: command(name, v) for name, v in verdicts.items()}
    )
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)

    assert cli.phase([]) == 1
    assert ran == list(verdicts)
    outcomes = cli.run_phase(cli.PHASE, {}, actions=False)
    assert [name for name, code in outcomes if code != 0] == ["raises", "fails"]
    ran.clear()
    assert cli.phase(["--fail-fast"]) == 1
    assert ran == ["first", "raises"]


def test_a_local_check_runs_beside_the_others_and_its_failure_counts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    checks = (cli.PhaseCheck("no-such-command", local=True), cli.PhaseCheck("passes"))
    monkeypatch.setattr(cli, "PHASE", checks)
    monkeypatch.setattr(cli, "COMMANDS", {"passes": lambda _: 0})
    assert dict(cli.run_phase(checks, {}, actions=False)) == {
        "no-such-command": 2,
        "passes": 0,
    }
    # CI judges the whole library in other jobs.
    assert cli.selected([], cached=False, actions=True) == [checks[1]]


@pytest.mark.parametrize(
    "argv", [["--cached", "check-recipe-topology"], ["no-such-check"]]
)
def test_a_named_check_that_would_not_run_is_refused(argv: list[str]) -> None:
    with pytest.raises(SystemExit) as stop:
        cli.phase(argv)
    assert stop.value.code not in (0, None)


@pytest.mark.parametrize("command", ["check", "added-lines"])
def test_a_base_that_cannot_be_compared_is_refused_without_a_traceback(
    monkeypatch: pytest.MonkeyPatch, command: str
) -> None:
    def refuse(*_: object) -> str:
        raise added_lines.ChangeError("no such revision")

    monkeypatch.setattr(added_lines, "git_diff", refuse)
    with pytest.raises(SystemExit, match="no such revision"):
        cli.main([command, "--base", "x"])

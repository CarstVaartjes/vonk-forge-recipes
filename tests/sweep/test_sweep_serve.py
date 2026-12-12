"""``serve``: one unattended cycle of plan, idle artifact-job queue and run, plus login and dispatch."""

from __future__ import annotations

import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
from sweep_fakes import (
    FakeClock,
    FakeFleet,
    FakeModel,
    FakeRecipe,
    Gateway,
    _locked,
    make_definitions,
    make_sweep,
)

from spark_sweep.cli import main
from spark_sweep.serve import (
    POLL_BOUND_SECONDS,
    QUEUE_CHECK_SECONDS,
    Serve,
    dispatch_upstream,
    login_due,
    vonkctl_login,
)
from spark_sweep.state import State
from spark_sweep.stop import PAUSE_FILE
from spark_sweep.vonkctl import Vonkctl

A = "vonk-forge/a"
B = "vonk-forge/b"
SERVE = ["--source-commit", "lib-commit-1", "--no-dispatch"]
RUN_OPTIONS = ["--", "--no-publish-evidence", "--no-client-key"]


@pytest.fixture
def gateway():
    gateway = Gateway()
    yield gateway
    gateway.stop()


def _serve(
    tmp_path: Path,
    fleet: FakeFleet,
    authored: list[FakeRecipe],
) -> int:
    return main(
        ["serve", "--state-dir", str(tmp_path), *SERVE, *RUN_OPTIONS],
        vonkctl_factory=lambda exe: Vonkctl(exe, runner=_locked(fleet.runner)),
        clock=fleet.clock,
        definitions=make_definitions(authored),
        authored={r.key: r.content for r in authored},
    )


def _first(fleet: FakeFleet, call: tuple[str, ...]) -> float:
    return next(
        t
        for t, (_, c) in zip(fleet.call_times, fleet.calls, strict=True)
        if c[: len(call)] == call
    )


def test_due_work_runs_after_two_idle_queue_checks(
    tmp_path: Path, gateway: Gateway
) -> None:
    recipes = [FakeRecipe("a")]
    fleet = FakeFleet(FakeClock(), recipes, [FakeModel("m1")], gateway.start())
    start = fleet.clock.now()
    assert _serve(tmp_path, fleet, recipes) == 0
    assert State.load(tmp_path / "state.json").recipes[A]["status"] == "passed"
    assert _first(fleet, ("profile", "load")) - start >= QUEUE_CHECK_SECONDS
    assert fleet.writes(1)  # run to completion: serve's run restores owner profile 1


def test_an_active_owner_job_holds_the_sweep_until_it_ends(
    tmp_path: Path, gateway: Gateway
) -> None:
    recipes = [FakeRecipe("a")]
    fleet = FakeFleet(FakeClock(), recipes, [FakeModel("m1")], gateway.start())
    owner = {"alias": "owner", "run_id": "run-owner", "ready": True}
    fleet.runs.append({**owner, "node_ids": ["spk_a"], "recipe": ""})
    fleet.jobs["owner-job"] = {"id": "job-1", "run_id": "run-owner", "state": "running"}
    ends = fleet.clock.now() + 3 * QUEUE_CHECK_SECONDS

    def owner_finishes(now: float) -> None:
        if now >= ends:
            fleet.jobs["owner-job"]["state"] = "succeeded"
            fleet.runs[:] = [r for r in fleet.runs if r["run_id"] != "run-owner"]

    fleet.clock.hooks.append(owner_finishes)
    assert _serve(tmp_path, fleet, recipes) == 0
    # The job ended, then two idle checks five minutes apart, then the run.
    assert _first(fleet, ("profile", "load")) >= ends + QUEUE_CHECK_SECONDS


def test_a_held_fleet_resumes_at_once_and_drains_under_pause(
    tmp_path: Path, gateway: Gateway
) -> None:
    sweep, fleet, clock = make_sweep(
        tmp_path,
        [FakeRecipe("a", load_seconds=300)],
        [FakeModel("m1")],
        gateway=gateway,
        restore_owner=2,
        exit_when_source_behind=True,
        source_commit="src-commit-0",
    )

    def merge(_now: float) -> None:
        if A in sweep.state.slots and B not in fleet.recipes:
            fleet.recipes[B] = FakeRecipe("b")
            fleet.library_commit = "lib-commit-2"

    clock.hooks.append(merge)
    assert sweep.run() == 75  # detached with lane a loading
    clock.hooks.clear()
    (tmp_path / PAUSE_FILE).write_text("")
    seen = len(fleet.calls)
    assert _serve(tmp_path, fleet, [FakeRecipe("a"), FakeRecipe("b")]) == 0
    later = [c for _, c in fleet.calls[seen:]]
    assert ("job", "list") not in {c[:2] for c in later}  # no queue wait: it is ours
    statuses = State.load(tmp_path / "state.json").recipes
    assert statuses[A]["status"] == "passed"  # adopted and finished
    assert statuses.get(B, {}).get("status", "pending") == "pending"  # nothing new
    assert fleet.writes(1)  # the drain restores owner profile 1


@pytest.mark.parametrize("why", ["nothing-due", "paused"])
def test_an_idle_cycle_ends_at_its_bound_without_taking_the_fleet(
    why: str, tmp_path: Path, gateway: Gateway
) -> None:
    served = [FakeRecipe("a"), FakeRecipe("b"), FakeRecipe("c")]
    fleet = FakeFleet(FakeClock(), served, [FakeModel("m1")], gateway.start())
    if why == "nothing-due":
        # What a completed run leaves; c is served but no longer authored here.
        assert _serve(tmp_path, fleet, served[:2]) == 0
        left = State.load(tmp_path / "state.json").recipes
        assert (left[A]["status"], left[B]["status"]) == ("passed", "passed")
    else:
        (tmp_path / PAUSE_FILE).write_text("")
    seen = len(fleet.calls)
    start = fleet.clock.now()
    assert _serve(tmp_path, fleet, served[:2]) == 0
    assert fleet.clock.now() - start >= POLL_BOUND_SECONDS
    assert not [c for _, c in fleet.calls[seen:] if c[0] in ("profile", "job")]


class _Fixed:
    """A cycle whose plan and run are stubs: login and rechecks only."""

    def __init__(self) -> None:
        self.runs: list[list[str]] = []

    def run(self, flags: Sequence[str]) -> int:
        self.runs.append(list(flags))
        return 0


def _cycle(tmp_path: Path, fleet: FakeFleet, **overrides: Any) -> tuple[int, _Fixed]:
    stub = _Fixed()
    held = State(tmp_path / "state.json")
    held.data["dirty"] = True  # an owner restore is owed: run at once
    held.save()
    serve = Serve(
        state_dir=tmp_path,
        vk=Vonkctl("vonkctl", runner=fleet.runner),
        clock=fleet.clock,
        plan_due=lambda _flags: True,
        run=stub.run,
        known={A, "a"},
        **overrides,
    )
    return serve.cycle(), stub


def test_a_failed_login_ends_the_cycle_before_anything_runs(tmp_path: Path) -> None:
    fleet = FakeFleet(FakeClock(), [], [])
    fleet.login_expires_at = None  # no stored login
    tried: list[int] = []

    def refused() -> str:
        tried.append(0)
        return "the Controller rejected the admin password"

    code, stub = _cycle(tmp_path, fleet, login=refused)
    assert (code, len(tried), stub.runs) == (1, 1, [])


def test_rechecks_come_from_the_file_and_unknown_names_are_left_out(
    tmp_path: Path,
) -> None:
    (tmp_path / "recheck.txt").write_text("a\nno-such-recipe\n\n")
    _, stub = _cycle(tmp_path, FakeFleet(FakeClock(), [], []))
    assert stub.runs == [["--recheck", "a"]]


DAY = 86400.0


@pytest.mark.parametrize(
    ("expires_in", "check", "fleet_code", "due"),
    [
        (None, "ok", None, True),  # never logged in
        (20 * DAY, "ok", None, False),
        (10 * DAY, "ok", None, True),  # past half the 30-day life
        (-DAY, "failed: 401", None, True),
        (20 * DAY, "failed: 401", "controller.authentication_required", True),
        (20 * DAY, "failed: unreachable", "controller.unavailable", False),
    ],
)
def test_login_is_due_when_missing_old_or_refused(
    expires_in: float | None, check: str, fleet_code: str | None, due: bool
) -> None:
    fleet = FakeFleet(FakeClock(), [], [])
    now = fleet.clock.now()
    fleet.login_expires_at = None if expires_in is None else now + expires_in
    fleet.login_check = check
    if fleet_code:
        fleet.faults.append((("fleet",), fleet_code, "refused"))
    assert login_due(Vonkctl("vonkctl", runner=fleet.runner), now) is due


@pytest.mark.parametrize(
    ("shadowed_by", "healed"),
    [
        (None, True),
        ("VONK_CONTROL_URL", True),  # names the Controller only: the login is used
        ("VONK_CONTROL_URL and VONK_CONTROL_TOKEN_FILE", False),
    ],
)
def test_the_password_reaches_vonkctl_on_stdin_only(
    shadowed_by: str | None, healed: bool, tmp_path: Path
) -> None:
    seen = tmp_path / "seen.json"
    reply = {"controller_url": "https://c", "token_expires_at": "x"}
    if shadowed_by:
        reply["shadowed_by"] = shadowed_by
    fake = tmp_path / "vonkctl"
    fake.write_text(
        f"#!{sys.executable}\n"
        "import json, sys\n"
        f"json.dump({{'argv': sys.argv, 'stdin': sys.stdin.read()}}, open({str(seen)!r}, 'w'))\n"
        f"print({json.dumps(reply)!r})\n"
    )
    fake.chmod(0o700)
    secret = tmp_path / "admin-password"
    secret.write_text("s3cret pass\n")
    assert (vonkctl_login(str(fake), secret) is None) is healed
    call = json.loads(seen.read_text())
    assert call["stdin"] == "s3cret pass\n"
    assert not any("s3cret" in part for part in call["argv"])
    assert "--password-stdin" in call["argv"]


def test_stale_upstream_workflows_are_dispatched() -> None:
    now = 1_800_000_000.0
    two_hours_ago = "2027-01-15T06:00:00Z"
    calls: list[list[str]] = []

    def gh(argv: Sequence[str]) -> tuple[int, str, str]:
        calls.append(list(argv))
        if argv[1] == "workflow":
            return 0, "", ""
        workflow = argv[argv.index("--workflow") + 1]
        if workflow == "refresh-upstream.yml":
            return 0, json.dumps([{"createdAt": two_hours_ago}]), ""
        return 1, "", "HTTP 401"  # unreadable: never dispatched blind

    dispatch_upstream(gh, now)
    started = [c[3] for c in calls if c[1] == "workflow"]
    assert started == ["refresh-upstream.yml"]
    calls.clear()
    dispatch_upstream(gh, now - 2 * 3600 + 600)  # its last run is 10 minutes old
    assert not [c for c in calls if c[1] == "workflow"]

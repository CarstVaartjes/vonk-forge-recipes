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
    LoginNeed,
    Serve,
    active_jobs,
    dispatch_upstream,
    login_need,
    vonkctl_login,
)
from spark_sweep.state import State
from spark_sweep.stop import PAUSE_FILE
from spark_sweep.vonkctl import Vonkctl

A = "vonk-forge/a"
B = "vonk-forge/b"
SERVE = ["--source-commit", "lib-commit-1", "--no-dispatch"]
# An owner workload on a Spark, as the fake fleet lists it.
OWNER_RUN = {
    "alias": "owner",
    "run_id": "run-owner",
    "ready": True,
    "node_ids": ["spk_a"],
    "recipe": "",
}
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
    fleet.runs.append(dict(OWNER_RUN))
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


def test_a_controller_deploy_makes_a_platform_deferral_due(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    recipes = [FakeRecipe("a")]
    fleet = FakeFleet(FakeClock(), recipes, [FakeModel("m1")])
    state = State(tmp_path / "state.json")
    state.data["recipes"][A] = {
        "status": "deferred",
        "failure_class": "platform",
        "release": fleet.api_source_sha,
    }
    state.save()

    def pending() -> int:
        argv = ["plan", "--json", "--state-dir", str(tmp_path)]
        assert (
            main(
                argv,
                vonkctl_factory=lambda exe: Vonkctl(exe, runner=_locked(fleet.runner)),
                clock=fleet.clock,
                definitions=make_definitions(recipes),
                authored={r.key: r.content for r in recipes},
            )
            == 0
        )
        return json.loads(capsys.readouterr().out)["pending_recipes"]

    assert pending() == 0
    fleet.api_source_sha = "b" * 40  # the Controller was redeployed
    assert pending() == 1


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


def _cycle(
    tmp_path: Path,
    fleet: FakeFleet,
    *,
    holds: bool = True,
    runner: Any = None,
    **overrides: Any,
) -> tuple[int, _Fixed]:
    stub = _Fixed()
    if holds:
        held = State(tmp_path / "state.json")
        held.data["dirty"] = True  # an owner restore is owed: run at once
        held.save()
    serve = Serve(
        state_dir=tmp_path,
        vk=Vonkctl("vonkctl", runner=runner or fleet.runner),
        clock=fleet.clock,
        plan_due=lambda _flags: True,
        run=stub.run,
        known={A, "a"},
        **overrides,
    )
    return serve.cycle(), stub


@pytest.mark.parametrize("required", [True, False])
def test_only_a_required_login_that_fails_ends_the_cycle(
    required: bool, tmp_path: Path
) -> None:
    fleet = FakeFleet(FakeClock(), [], [])
    # No stored login at all, or a working token past half its life.
    fleet.login_expires_at = None if required else fleet.clock.now() + 10 * DAY
    tried: list[int] = []

    def refused() -> str:
        tried.append(0)
        return "the Controller rejected the admin password"

    code, stub = _cycle(tmp_path, fleet, login=refused)
    assert len(tried) == 1
    assert (code, stub.runs) == ((1, []) if required else (0, [[]]))


def test_a_queue_that_stays_unreadable_ends_the_cycle_at_its_bound(
    tmp_path: Path,
) -> None:
    fleet = FakeFleet(FakeClock(), [], [])

    def refused(argv: Sequence[str], timeout: float) -> tuple[int, str, str]:
        if "fleet" in argv:  # the queue's reads: the token was revoked meanwhile
            refusal = {
                "error": "authentication required",
                "error_type": "control_api",
                "code": "controller.authentication_required",
            }
            return 2, json.dumps(refusal), ""
        return fleet.runner(argv, timeout)

    start = fleet.clock.now()
    code, stub = _cycle(tmp_path, fleet, holds=False, runner=refused)
    assert (code, stub.runs) == (0, [])  # the next cycle logs in again
    assert fleet.clock.now() - start >= POLL_BOUND_SECONDS


def test_an_unknown_job_state_holds_the_sweep_and_a_draft_does_not() -> None:
    fleet = FakeFleet(FakeClock(), [], [])
    fleet.runs.append(dict(OWNER_RUN))
    fleet.jobs["draft"] = {"id": "job-1", "run_id": "run-owner", "state": None}
    vk = Vonkctl("vonkctl", runner=fleet.runner)
    assert active_jobs(vk) == 0
    fleet.jobs["newer"] = {"id": "job-2", "run_id": "run-owner", "state": "throttled"}
    assert active_jobs(vk) == 1


def test_rechecks_come_from_the_file_and_unknown_names_are_left_out(
    tmp_path: Path,
) -> None:
    (tmp_path / "recheck.txt").write_text("a\nno-such-recipe\n\n")
    _, stub = _cycle(tmp_path, FakeFleet(FakeClock(), [], []))
    assert stub.runs == [["--recheck", "a"]]


DAY = 86400.0


@pytest.mark.parametrize(
    ("expires_in", "check", "fleet_code", "need"),
    [
        (None, "ok", None, LoginNeed.REQUIRED),  # never logged in
        (20 * DAY, "ok", None, LoginNeed.NONE),
        (10 * DAY, "ok", None, LoginNeed.RENEW),  # past half the 30-day life
        (-DAY, "failed: 401", None, LoginNeed.REQUIRED),
        (
            20 * DAY,
            "failed: 401",
            "controller.authentication_required",
            LoginNeed.REQUIRED,
        ),
        (20 * DAY, "failed: unreachable", "controller.unavailable", LoginNeed.NONE),
    ],
)
def test_login_need_follows_the_token(
    expires_in: float | None, check: str, fleet_code: str | None, need: LoginNeed
) -> None:
    fleet = FakeFleet(FakeClock(), [], [])
    now = fleet.clock.now()
    fleet.login_expires_at = None if expires_in is None else now + expires_in
    fleet.login_check = check
    if fleet_code:
        fleet.faults.append((("fleet",), fleet_code, "refused"))
    assert login_need(Vonkctl("vonkctl", runner=fleet.runner), now) is need


@pytest.mark.parametrize("token_file", [None, "/elsewhere/token"])
def test_the_password_reaches_vonkctl_on_stdin_only(
    token_file: str | None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    if token_file:  # it would shadow the login: nothing is minted
        monkeypatch.setenv("VONK_CONTROL_TOKEN_FILE", token_file)
    else:
        monkeypatch.delenv("VONK_CONTROL_TOKEN_FILE", raising=False)
    seen = tmp_path / "seen.json"
    fake = tmp_path / "vonkctl"
    fake.write_text(
        f"#!{sys.executable}\n"
        "import json, sys\n"
        f"json.dump({{'argv': sys.argv, 'stdin': sys.stdin.read()}}, open({str(seen)!r}, 'w'))\n"
        "print(json.dumps({'controller_url': 'https://c', 'token_expires_at': 'x'}))\n"
    )
    fake.chmod(0o700)
    secret = tmp_path / "admin-password"
    secret.write_text("s3cret pass\n")
    error = vonkctl_login(str(fake), secret)
    if token_file:
        assert error is not None
        assert not seen.exists()
        return
    assert error is None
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

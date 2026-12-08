"""Infrastructure: infra errors never fail a recipe; contract mismatch, paging, offline lanes."""

from __future__ import annotations

import ast
import json
import os
import signal
import stat
import subprocess
import sys
import textwrap
import threading
import time
from pathlib import Path
from typing import Any

import jsonschema
import pytest
from repo_root import FIXTURES, ROOT
from sweep_fakes import (
    CONTRACT_MISMATCH_FIXTURE,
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
from sweep_sources import run_source

from spark_sweep import policy
from spark_sweep.catalog import (
    PAGE_LIMIT,
    fetch_models,
    fetch_recipes,
    parse_recipe,
    recipe_listing,
)
from spark_sweep.catalog_contract import RecipeProjection, RecipeRow
from spark_sweep.cli import main
from spark_sweep.fanout import DaemonExecutor
from spark_sweep.policy import CLIENT_CONTRACT
from spark_sweep.report import build_status
from spark_sweep.state import State, StateLock, StateLocked
from spark_sweep.sweep_support import INFRA_BASE
from spark_sweep.verdict import Disposition, reply_disposition
from spark_sweep.vonkctl import (
    CLIENT_CONTRACT_MISMATCH,
    Reply,
    Vonkctl,
    VonkctlTimeout,
    subprocess_runner,
)

# ----------------------------------------------------------------------------
# Infrastructure errors never fail a recipe; one sweep per state directory; interrupts really end it.


@pytest.fixture
def gateway():
    gateway = Gateway()
    yield gateway
    gateway.stop()


def _error(code: str, detail: str = "x", error_type: str = "control_api") -> Reply:
    return Reply(
        (),
        2,
        {"error": detail, "error_type": error_type, "code": code, "detail": detail},
        "",
    )


# -- what counts as infrastructure ---------------------------------------------------------
@pytest.mark.parametrize(
    ("reply", "reviewing", "expected"),
    [
        (
            _error(
                "controller.protocol_invalid",
                "control API response does not match the OpenAPI schema",
            ),
            False,
            True,
        ),
        (_error("controller.transport_timeout"), False, True),
        (_error("controller.transport_unavailable"), False, True),
        (_error("controller.unavailable", "control API unavailable"), False, True),
        (_error("controller.invalid_request", "bad request"), True, True),
        (_error("controller.invalid_request", "bad request"), False, True),
        (_error("", "unknown command", error_type="arguments"), False, True),
        # Controller error prose cannot attribute infrastructure failure to a recipe.
        (
            _error(
                "controller.unavailable",
                "dockerfile.heredoc_forbidden: Dockerfile heredocs are not accepted",
            ),
            False,
            True,
        ),
        (_error("recipe.not_found", "no such recipe"), True, True),
        (Reply((), 124, None, "timed out"), False, True),
    ],
)
def test_client_protocol_and_transport_errors_are_infrastructure(
    reply: Reply, reviewing: bool, expected: bool
) -> None:
    assert (reply_disposition(reply) is Disposition.WAIT) is expected


# -- they never fail a recipe ----------------------------------------------------------------
def _entry(sweep, slug: str) -> dict[str, Any]:
    return sweep.state.recipes[f"vonk-forge/{slug}"]


@pytest.mark.parametrize(
    ("prefix", "code", "detail"),
    [
        (("profile", "add"), "controller.invalid_request", "request does not match"),
        (
            ("profile", "add"),
            "controller.protocol_invalid",
            "control API response does not match the OpenAPI schema",
        ),
        (
            ("profile", "load", "--review"),
            "controller.protocol_invalid",
            "control API response does not match the OpenAPI schema",
        ),
        (("profile", "load", "--review"), "controller.invalid_request", "invalid"),
        (
            ("profile", "load", "--yes"),
            "controller.transport_timeout",
            "request failed [retry]",
        ),
        (
            ("recipe", "download"),
            "controller.protocol_invalid",
            "does not match the OpenAPI schema",
        ),
        (
            ("recipe", "download"),
            "controller.transport_unavailable",
            "connection refused",
        ),
    ],
)
def test_an_infrastructure_error_pauses_and_retries_but_fails_no_recipe(
    tmp_path: Path, gateway: Gateway, prefix: tuple[str, ...], code: str, detail: str
) -> None:
    sweep, fleet, clock = make_sweep(
        tmp_path, [FakeRecipe("a")], [FakeModel("m1")], gateway=gateway
    )
    fleet.faults = [(prefix, code, detail)] * 2
    seen: list[dict[str, Any]] = []
    clock.hooks.append(
        lambda _t: seen.append(json.loads(json.dumps(sweep.state.data["infra"])))
    )
    assert sweep.run() == 0
    assert _entry(sweep, "a")["status"] == "passed"  # not marked FAILED
    assert _entry(sweep, "a")["attempts"] == 1
    assert any(item for item in seen), "the problem was surfaced while it lasted"
    assert sweep.state.data["infra"] == {}  # and cleared once the Controller answered


def test_backoff_grows_and_is_capped(tmp_path: Path, gateway: Gateway) -> None:
    sweep, _, clock = make_sweep(
        tmp_path, [FakeRecipe("a")], [FakeModel("m1")], gateway=gateway
    )
    waits = []
    for _ in range(8):
        sweep.note_infra("review", "controller.protocol_invalid")
        waits.append(sweep.state.data["infra"]["review"]["until"] - clock.now())
    assert waits[:3] == [30, 60, 120]
    assert waits[-1] == 600


def test_a_recipe_specific_refusal_still_fails_the_recipe(
    tmp_path: Path, gateway: Gateway
) -> None:
    sweep, _, _ = make_sweep(
        tmp_path,
        [FakeRecipe("a", fail_download="policy")],
        [FakeModel("m1")],
        gateway=gateway,
    )
    sweep.run()
    assert _entry(sweep, "a")["failure_class"] == "build-policy"


# -- the client version ----------------------------------------------------------------------
def test_a_skewed_client_updates_and_admits_work(
    tmp_path: Path, gateway: Gateway
) -> None:
    sweep, fleet, _ = make_sweep(
        tmp_path, [FakeRecipe("a")], [FakeModel("m1")], gateway=gateway
    )
    fleet.accepted_version = "1.1"
    assert sweep.run() == 0
    assert sweep.state.data["client"]["version"] == "1.1"
    assert _entry(sweep, "a")["status"] == "passed"


def test_version_skew_can_be_accepted_loudly(tmp_path: Path, gateway: Gateway) -> None:
    sweep, fleet, _ = make_sweep(
        tmp_path,
        [FakeRecipe("a")],
        [FakeModel("m1")],
        gateway=gateway,
        allow_version_skew=True,
    )
    fleet.accepted_version = "1.1"
    assert sweep.run() == 0
    assert any(
        "WARNING: vonkctl 1.0 differs" in e["message"]
        for e in sweep.state.data["events"]
    )
    assert sweep.state.data["client"]["version"] == "1.0"


def test_an_unanswered_version_check_warns_but_does_not_block(
    tmp_path: Path, gateway: Gateway
) -> None:
    sweep, fleet, _ = make_sweep(
        tmp_path, [FakeRecipe("a")], [FakeModel("m1")], gateway=gateway
    )
    fleet.faults = [(("update",), "controller.transport_timeout", "no network")]
    assert sweep.run() == 0
    assert any(
        "could not compare vonkctl" in e["message"] for e in sweep.state.data["events"]
    )


def test_the_cli_updates_a_skewed_client(
    tmp_path: Path, gateway: Gateway, capsys
) -> None:

    recipes = [FakeRecipe("a")]
    _, fleet, clock = make_sweep(
        tmp_path / "s", recipes, [FakeModel("m1")], gateway=gateway
    )
    fleet.accepted_version = "1.1"
    code = main(
        [
            "run",
            "--yes",
            "--no-client-key",
            "--no-publish-evidence",
            "--state-dir",
            str(tmp_path / "s"),
        ],
        vonkctl_factory=lambda exe: Vonkctl(exe, runner=_locked(fleet.runner)),
        clock=clock,
        definitions=make_definitions(recipes),
    )
    assert code == 0
    assert fleet.client_build["version"] == "1.1"


# -- one sweep per state directory -------------------------------------------------------------
def test_a_second_sweep_on_the_same_state_directory_refuses_to_start(
    tmp_path: Path, gateway: Gateway
) -> None:
    first, fleet, clock = make_sweep(
        tmp_path, [FakeRecipe("a")], [FakeModel("m1")], gateway=gateway
    )
    second, _, _ = make_sweep(
        tmp_path, [FakeRecipe("a")], [FakeModel("m1")], fleet=fleet
    )
    outcome: list[str] = []

    def start_second(_now: float) -> None:
        if not outcome:
            try:
                second.run()
            except StateLocked as error:
                outcome.append(str(error))

    clock.hooks.append(start_second)
    assert first.run() == 0
    assert f"pid {os.getpid()}" in outcome[0]
    assert "another sweep is running" in outcome[0]
    # The refused sweep touched nothing, and once the first one ended the lock is free again.
    third, _, _ = make_sweep(
        tmp_path, [FakeRecipe("a")], [FakeModel("m1")], fleet=fleet
    )
    assert third.run() == 0


def test_the_lock_is_released_when_a_run_crashes_and_names_its_holder(
    tmp_path: Path,
) -> None:
    lock = StateLock(tmp_path)
    lock.acquire()
    assert "pid " in (tmp_path / "run.lock").read_text()
    assert "on " in (tmp_path / "run.lock").read_text()
    with pytest.raises(StateLocked):
        StateLock(tmp_path).acquire()
    lock.release()
    other = StateLock(tmp_path)
    other.acquire()  # a crash closes the file and frees the flock: no stale lock to clean up
    other.release()


def test_the_lock_survives_in_another_process(tmp_path: Path) -> None:
    holder = subprocess.Popen(
        [
            sys.executable,
            "-c",
            (
                "import sys, time; sys.path[:0] = sys.argv[3:]; "
                "from pathlib import Path; from spark_sweep.state import StateLock; "
                "l = StateLock(Path(sys.argv[2])); l.acquire(); "
                "print('held', flush=True); time.sleep(30)"
            ),
            str(ROOT),
            str(tmp_path),
            str(ROOT),
            str(ROOT / "src"),
            str(ROOT / "contracts/src"),
        ],
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert holder.stdout is not None
        assert holder.stdout.readline().strip() == "held"
        with pytest.raises(StateLocked, match=f"pid {holder.pid}"):
            StateLock(tmp_path).acquire()
    finally:
        holder.kill()
        holder.wait()
    again = StateLock(tmp_path)
    again.acquire()
    again.release()


# -- interrupts ----------------------------------------------------------------------------------
def _script(tmp_path: Path, body: str) -> str:
    path = tmp_path / "slow-vonkctl"
    path.write_text("#!/usr/bin/env python3\n" + textwrap.dedent(body))
    path.chmod(path.stat().st_mode | stat.S_IEXEC)
    return str(path)


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def test_sigint_kills_a_blocked_vonkctl_and_returns_promptly(tmp_path: Path) -> None:
    pidfile = tmp_path / "pid"
    command = _script(
        tmp_path,
        # Ready = the pid file exists with its whole content (renamed into place).
        f"import os, time\nopen({str(pidfile)!r} + '.tmp', 'w').write(str(os.getpid()))\n"
        f"os.replace({str(pidfile)!r} + '.tmp', {str(pidfile)!r})\ntime.sleep(60)\n",
    )
    interrupted_at: list[float] = []

    def interrupt_started_child() -> None:
        deadline = time.monotonic() + 10
        while not pidfile.exists() and time.monotonic() < deadline:
            time.sleep(0.01)
        interrupted_at.append(time.monotonic())
        os.kill(os.getpid(), signal.SIGINT)

    interrupter = threading.Thread(target=interrupt_started_child)
    interrupter.start()
    with pytest.raises(KeyboardInterrupt):
        subprocess_runner([command], 60)
    interrupter.join(timeout=1)
    assert interrupted_at
    assert time.monotonic() - interrupted_at[0] < 5
    pid = int(pidfile.read_text())
    deadline = time.monotonic() + 10
    while _alive(pid) and time.monotonic() < deadline:
        time.sleep(0.01)
    assert not _alive(pid)  # the child did not outlive the interrupt
    code, stdout, _ = subprocess_runner([sys.executable, "-c", "print('fresh')"], 5)
    assert code == 0
    assert stdout.strip() == "fresh"


def test_a_vonkctl_that_ignores_sigint_and_hangs_is_killed_at_the_timeout(
    tmp_path: Path,
) -> None:
    pidfile = tmp_path / "pid"
    command = _script(
        tmp_path,
        f"import os, signal, time\nsignal.signal(signal.SIGINT, signal.SIG_IGN)\nopen({str(pidfile)!r}, 'w').write(str(os.getpid()))\ntime.sleep(60)\n",
    )
    started = time.monotonic()
    with pytest.raises(VonkctlTimeout):
        subprocess_runner([command], 1)
    assert time.monotonic() - started < 5
    time.sleep(0.2)
    assert not _alive(int(pidfile.read_text()))


def test_a_sweep_started_with_sigint_ignored_still_stops_on_sigint(
    tmp_path: Path, gateway: Gateway
) -> None:
    # A process started in the background of a non-interactive shell inherits SIGINT as ignored.
    sweep, fleet, clock = make_sweep(
        tmp_path,
        [FakeRecipe("a", load_seconds=900)],
        [FakeModel("m1")],
        gateway=gateway,
    )
    original = signal.signal(signal.SIGINT, signal.SIG_IGN)
    try:
        sent: list[bool] = []

        def interrupt(now: float) -> None:
            if now - 1_000_000.0 >= 200 and not sent:
                sent.append(True)
                os.kill(os.getpid(), signal.SIGINT)

        clock.hooks.append(interrupt)
        assert sweep.run() == 130
        assert (
            signal.getsignal(signal.SIGINT) is signal.SIG_IGN
        )  # the previous handler is restored
    finally:
        signal.signal(signal.SIGINT, original)
    assert any(c[:2] == ("profile", "cancel") for _, c in fleet.calls)


def test_a_hung_smoke_request_does_not_keep_an_interrupted_sweep_alive() -> None:

    release = threading.Event()
    future = DaemonExecutor().submit(release.wait, 30)
    assert not future.done()
    thread = next(t for t in threading.enumerate() if t.name == "smoke")
    assert thread.daemon  # the interpreter will not wait for it at exit
    release.set()
    assert future.result(timeout=5) is True


@pytest.mark.parametrize("accepted_then_lost", [False, True])
def test_download_reconnect_preserves_the_original_request(
    tmp_path: Path, accepted_then_lost: bool
) -> None:
    sweep, fleet, clock = make_sweep(
        tmp_path, [FakeRecipe("reconnect")], [FakeModel("m1")]
    )
    sweep.refresh_catalog()
    recipe = sweep.recipes["vonk-forge/reconnect"]
    original = sweep.vk.runner
    lost = False

    def run(argv, timeout):
        nonlocal lost
        if "download" in argv and not lost:
            lost = True
            if accepted_then_lost:
                original(argv, timeout)
            return (
                2,
                json.dumps(
                    {"error_type": "control_api", "code": "controller.protocol_invalid"}
                ),
                "",
            )
        return original(argv, timeout)

    sweep.vk.runner = run
    sweep.prefetcher._request(recipe, "model")
    before = dict(sweep.state.downloads[recipe.key])
    assert before["state"] == "observing"
    assert not before.get("operation_id")
    clock.sleep(60)
    sweep.prefetcher._poll()
    after = sweep.state.downloads[recipe.key]
    assert after["operation_id"]
    assert after["request_key"] == before["request_key"]
    assert after["started_at"] == before["started_at"]
    assert after["attempt"] == before["attempt"] == 1
    assert after["accepted_intent"] == before["requested_intent"]
    calls = [call for _, call in fleet.calls if call[:2] == ("recipe", "download")]
    assert len(calls) == 1
    assert calls[0][-1] == before["request_key"]


def test_accepted_download_absence_keeps_unknown_parent_without_replay(
    tmp_path: Path,
) -> None:
    sweep, fleet, _clock = make_sweep(
        tmp_path, [FakeRecipe("accepted")], [FakeModel("m1")]
    )
    sweep.refresh_catalog()
    recipe = sweep.recipes["vonk-forge/accepted"]
    sweep.prefetcher._request(recipe, "model")
    before = dict(sweep.state.downloads[recipe.key])
    fleet.observations.append(
        (
            ("recipe", "progress"),
            2,
            {"error_type": "control_api", "code": "controller.not_found"},
        )
    )
    sweep.prefetcher._poll()
    after = sweep.state.downloads[recipe.key]
    assert after["operation_id"] == before["operation_id"]
    assert after["request_key"] == before["request_key"]
    assert after["attempt"] == before["attempt"]
    assert (
        len([call for _, call in fleet.calls if call[:2] == ("recipe", "download")])
        == 1
    )


def test_an_older_state_file_with_unreadable_inputs_is_adopted_not_failed(
    tmp_path: Path,
) -> None:
    path = tmp_path / "state.json"
    path.write_text(
        json.dumps(
            {
                "schema": 1,
                "qualification_inputs": {"vonk-forge/a": {"old": "shape"}},
                "recipes": {
                    "vonk-forge/a": {
                        "status": "passed",
                        "attempts": 1,
                        "finished_at": 5,
                    }
                },
            }
        )
    )
    state = State.load(path)
    assert state.status("vonk-forge/a") == "passed"
    assert not state.adoptions
    assert state.data["schema"] == 2


# ----------------------------------------------------------------------------
# An infrastructure entry lasts exactly as long as that work keeps failing.
#
# On hardware the status listed ``owner-wait`` (a source retired in #1350) and
# two ENOSPC entries from a disk that had been freed a week earlier, each "next
# try in 0m00s". Any entry also counts as a retry in progress (``_nothing_moves``),
# which silences the "pending work has no runnable lane" alert.


SWEEP = ROOT / "spark_sweep"


def test_a_previous_runs_entries_are_gone_once_the_sweep_runs(
    tmp_path: Path, gateway: Gateway
) -> None:
    sweep, _, clock = make_sweep(
        tmp_path, [FakeRecipe("a", ("m1",))], [FakeModel("m1")], gateway=gateway
    )
    sweep.state.data["infra"]["owner-wait"] = {
        "count": 1,
        "message": "still paused: profile 1 ownership is unreadable",
        "since": clock.now() - 600_000,
        "until": clock.now() - 599_970,
    }
    assert sweep.run() == 0
    assert sweep.state.data["infra"] == {}
    assert {e["status"] for e in sweep.state.recipes.values()} == {"passed"}


def test_a_failed_save_is_cleared_by_the_next_save(
    tmp_path: Path, gateway: Gateway
) -> None:
    sweep, _, _ = make_sweep(
        tmp_path, [FakeRecipe("a", ("m1",))], [FakeModel("m1")], gateway=gateway
    )
    save = sweep.state.save

    def full_disk() -> None:
        raise OSError(28, "No space left on device")

    sweep.state.save = full_disk
    sweep._save_quietly()
    assert "state-save" in sweep.state.data["infra"]
    sweep.state.save = save
    sweep._save_quietly()
    assert "state-save" not in sweep.state.data["infra"]


def _sources(call: str) -> set[str]:
    found = set()
    for path in SWEEP.glob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == call
                and node.args
                and isinstance(node.args[0], ast.Constant)
            ):
                found.add(str(node.args[0].value))
    return found


def test_every_infrastructure_source_is_cleared_when_its_work_succeeds() -> None:
    # The guard: a source noted on failure and never cleared lists a resolved
    # problem forever and silences the stuck-work alert.
    assert _sources("note_infra") - _sources("clear_infra") == set()


def test_review_recovery_follows_all_admission_and_adoption_checks() -> None:
    tree = ast.parse(run_source())
    apply = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == "_apply"
    )
    checks = {"_cleanup_adoption", "_adopted_requests", "_blocked"}
    checked_lines = {
        node.func.attr: node.lineno
        for node in ast.walk(apply)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr in checks
    }
    assert checked_lines.keys() == checks
    recoveries = [
        node.lineno
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "clear_infra"
        and node.args
        and isinstance(node.args[0], ast.Constant)
        and node.args[0].value == "review"
    ]
    assert len(recoveries) == 1
    assert apply.end_lineno is not None
    assert max(checked_lines.values()) < recoveries[0] <= apply.end_lineno


# ----------------------------------------------------------------------------
# A Controller on another control contract: the main loop checks the client once; callers wait.
#
# The shared vector ``sweep-verdicts/cli-contract-mismatch.json`` is the document vonkctl prints
# (vonk-forge f1b95dc3, tests/cluster_profiles/test_control_contract_mismatch.py,
# ``_library_failure``: a library answer whose ``next_cursor`` is an object, while the contracts
# differ). It is validated here against the error schema vonk-forge publishes
# (``vonkctl-error-v2.schema.json``: schemas/vonkctl/error-v2.schema.json at the same commit, every
# envelope field but the success-document ``result`` union). The
# schema excerpt in ``detail`` is abbreviated to ``[...]``. vonk-forge should publish such error
# documents as generated vectors; until then this one is hand-recorded.


LIBRARY = ("recipe", "library", "--limit", "1")


FAULT = (LIBRARY, CLIENT_CONTRACT_MISMATCH, "")


SCHEMA = FIXTURES / "vonkctl-error-v2.schema.json"


def _count(fleet, *prefix: str) -> int:
    return sum(1 for _, c in fleet.calls if c[: len(prefix)] == prefix)


def _applies(fleet) -> int:
    return sum(1 for _, c in fleet.calls if c[:1] == ("update",) and "--apply" in c)


def _sweep(tmp_path: Path, gateway: Gateway, **overrides):
    sweep, fleet, clock = make_sweep(
        tmp_path, [FakeRecipe("a")], [FakeModel("m1")], gateway=gateway, **overrides
    )
    sweep.check_client()  # startup: aligned
    return sweep, fleet, clock


def _pass(sweep, clock) -> None:
    """One main-loop pass of the release check, a poll later than the previous one."""
    clock.t += INFRA_BASE + 1
    sweep.check_release(clock.now())


def test_the_shared_vector_is_the_published_error_document() -> None:
    document = json.loads(CONTRACT_MISMATCH_FIXTURE.read_text())
    jsonschema.Draft202012Validator(json.loads(SCHEMA.read_text())).validate(document)
    assert document["code"] == CLIENT_CONTRACT_MISMATCH
    assert document["decision"] == "exit"
    assert document["retryable"] is False
    assert document["recovery_actions"] == ["vonkctl update --apply"]
    assert (
        "OpenAPI" in document["detail"]
    )  # the untyped diagnosis would have fired on it


def test_the_typed_mismatch_is_a_wait_never_a_recipe_verdict(
    tmp_path: Path, gateway: Gateway
) -> None:
    sweep, fleet, _ = _sweep(tmp_path, gateway)
    fleet.faults = [FAULT]
    reply = sweep.vk.run(*LIBRARY)
    assert reply.is_contract_mismatch
    assert reply_disposition(reply) is Disposition.WAIT


def test_a_call_on_a_worker_thread_only_flags_the_mismatch(
    tmp_path: Path, gateway: Gateway
) -> None:
    sweep, fleet, _ = _sweep(tmp_path, gateway)
    fleet.accepted_version = "1.1"
    fleet.faults = [FAULT]
    infra_before = json.dumps(sweep.state.data["infra"])
    calls_before = len(fleet.calls)
    worker = threading.Thread(target=lambda: sweep.vk.run(*LIBRARY))
    worker.start()
    worker.join()
    assert json.dumps(sweep.state.data["infra"]) == infra_before
    assert [c for _, c in fleet.calls[calls_before:]] == [
        LIBRARY
    ]  # no check, no update
    assert _applies(fleet) == 0


def test_the_main_loop_updates_once_and_the_next_pass_succeeds(
    tmp_path: Path, gateway: Gateway
) -> None:
    sweep, fleet, clock = _sweep(tmp_path, gateway)
    fleet.accepted_version = "1.1"
    for _ in range(5):  # several calls meet it before the main loop looks
        fleet.faults = [FAULT]
        assert sweep.vk.run(*LIBRARY).is_contract_mismatch
    _pass(sweep, clock)
    assert _applies(fleet) == 1
    assert fleet.client_build["version"] == "1.1"
    assert sweep.state.data["client"]["version"] == "1.1"
    assert sweep.vk.run(*LIBRARY).ok  # the failed operation retries on its next pass


def test_two_deploys_in_one_process_both_heal(tmp_path: Path, gateway: Gateway) -> None:
    sweep, fleet, clock = _sweep(tmp_path, gateway)
    for version in ("1.1", "1.2"):
        fleet.accepted_version = version
        fleet.faults = [FAULT]
        assert sweep.vk.run(*LIBRARY).is_contract_mismatch
        _pass(sweep, clock)
        assert sweep.vk.run(*LIBRARY).ok
        assert fleet.client_build["version"] == version
        _pass(sweep, clock)
    assert _applies(fleet) == 2
    assert CLIENT_CONTRACT not in sweep.state.data["infra"]


def test_no_update_available_alerts_with_bounded_reads_and_only_the_failed_command_heals(
    tmp_path: Path, gateway: Gateway
) -> None:
    sweep, fleet, clock = _sweep(tmp_path, gateway)  # the client is newer, not behind
    reads = _count(fleet, "update")
    for _ in range(10):
        fleet.faults = [FAULT]
        assert sweep.vk.run(*LIBRARY).is_contract_mismatch
    clock.t += INFRA_BASE + 1
    sweep.check_release(clock.now())
    sweep.check_release(clock.now())  # nothing new flagged: no second check
    assert _count(fleet, "update") == reads + 1
    assert _applies(fleet) == 0
    assert sweep.state.data["infra"][CLIENT_CONTRACT]["escalate_at"] is not None
    # Still stuck: a flag inside the gap waits for it, so reads stay bounded per pass.
    fleet.faults = [FAULT]
    sweep.vk.run(*LIBRARY)
    sweep.check_release(clock.now() + 1)
    assert _count(fleet, "update") == reads + 1
    # Another command succeeding is no evidence: the mismatch is per response shape.
    assert sweep.vk.run("--version").ok
    assert sweep.vk.run("update").ok
    assert sweep.vk.run("platform").ok
    _pass(sweep, clock)
    assert CLIENT_CONTRACT in sweep.state.data["infra"]
    # Nor does a Controller whose contract fingerprint still differs from the client's.
    fleet.api_contract_sha256 = "e" * 64
    clock.t += sweep.cfg.release_seconds
    sweep.check_release(clock.now())
    assert CLIENT_CONTRACT in sweep.state.data["infra"]


def test_a_matching_contract_fingerprint_clears_the_alert_without_the_rare_command(
    tmp_path: Path, gateway: Gateway
) -> None:
    sweep, fleet, clock = _sweep(tmp_path, gateway)
    fleet.faults = [FAULT]
    assert sweep.vk.run(*LIBRARY).is_contract_mismatch
    _pass(sweep, clock)
    assert CLIENT_CONTRACT in sweep.state.data["infra"]
    # The rare command never runs again; the periodic client check sees equal fingerprints.
    clock.t += sweep.cfg.release_seconds
    sweep.check_release(clock.now())
    assert CLIENT_CONTRACT not in sweep.state.data["infra"]
    # The command that met the mismatch succeeding clears it as before.
    fleet.faults = [FAULT]
    sweep.vk.run(*LIBRARY)
    _pass(sweep, clock)
    assert CLIENT_CONTRACT in sweep.state.data["infra"]
    assert sweep.vk.run(*LIBRARY).ok
    sweep.check_release(clock.now())
    assert CLIENT_CONTRACT not in sweep.state.data["infra"]


def test_allowed_version_skew_never_applies_and_alerts(
    tmp_path: Path, gateway: Gateway
) -> None:
    sweep, fleet, clock = _sweep(tmp_path, gateway, allow_version_skew=True)
    fleet.accepted_version = "1.1"
    fleet.faults = [FAULT]
    assert sweep.vk.run(*LIBRARY).is_contract_mismatch
    _pass(sweep, clock)
    assert _applies(fleet) == 0
    assert CLIENT_CONTRACT in sweep.state.data["infra"]


def test_the_typed_mismatch_does_not_run_the_untyped_skew_diagnosis(
    tmp_path: Path, gateway: Gateway
) -> None:
    sweep, fleet, _ = _sweep(tmp_path, gateway)
    fleet.faults = [FAULT]
    reply = sweep.vk.run(*LIBRARY)
    before = _count(fleet, "update")
    sweep._blind(reply.error_text, reply)
    assert _count(fleet, "update") == before
    assert "vonkctl may be older" not in sweep.state.data["infra"]["observe"]["message"]
    # The older client's untyped protocol_invalid still diagnoses.
    sweep._skew_checked_at = float("-inf")
    sweep._blind("controller.protocol_invalid: does not match the OpenAPI schema")
    assert _count(fleet, "update") == before + 1


def test_the_sweep_run_updates_and_passes_the_recipe(
    tmp_path: Path, gateway: Gateway
) -> None:
    sweep, fleet, clock = make_sweep(
        tmp_path, [FakeRecipe("a")], [FakeModel("m1")], gateway=gateway
    )
    fleet.faults = [(("profile", "load", "--review"), CLIENT_CONTRACT_MISMATCH, "")]
    clock.hooks.append(lambda _t: setattr(fleet, "accepted_version", "1.1"))
    assert sweep.run() == 0
    entry = sweep.state.recipes["vonk-forge/a"]
    assert entry["status"] == "passed"
    assert entry["attempts"] == 1
    assert CLIENT_CONTRACT not in sweep.state.data["infra"]
    assert _applies(fleet) == 1
    assert fleet.client_build["version"] == "1.1"


# ----------------------------------------------------------------------------
# Library paging: a slow page or an invalidated cursor must not stall the sweep.


def _fleet_with(n: int):

    recipes = [FakeRecipe(f"r{i}", (f"m{i}",)) for i in range(n)]
    return FakeFleet(FakeClock(), recipes, [FakeModel(f"m{i}") for i in range(n)])


def test_fake_library_rows_supply_every_consumed_projected_field() -> None:
    fleet = _fleet_with(1)
    page = fleet._library(
        ["--limit", PAGE_LIMIT],
        "recipes",
        fleet._recipe_row,
        list(fleet.recipes.values()),
    )
    for row in page["recipes"]:
        assert "document" not in row
        assert RecipeProjection.model_fields.keys() <= row["projected"].keys()
        RecipeRow.model_validate(row)


@pytest.mark.parametrize("controller_trim", [10_000, 37])
def test_every_row_is_read_across_pages_and_only_the_cursor_ends_the_list(
    controller_trim: int,
) -> None:
    fleet = _fleet_with(250)
    fleet.page_size = controller_trim  # the Controller may return fewer rows than asked
    recipes, _ = fetch_recipes(Vonkctl("vonkctl", runner=fleet.runner))
    models = fetch_models(Vonkctl("vonkctl", runner=fleet.runner))
    assert sorted(r.key for r in recipes) == sorted(
        f"vonk-forge/r{i}" for i in range(250)
    )
    assert len(models) == 250
    calls = [c for _, c in fleet.calls if c[1:2] == ("library",)]
    assert all(c[c.index("--limit") + 1] == "100" for c in calls)
    per_noun = -(-250 // min(100, controller_trim))
    assert len(calls) == 2 * per_noun  # short pages with a cursor kept going


def test_an_invalid_cursor_restarts_the_pass_from_the_first_page() -> None:
    fleet = _fleet_with(6)  # three pages of two
    fleet.library_faults = [None, "cursor"]  # page 2 finds its cursor invalidated
    recipes, commit = fetch_recipes(Vonkctl("vonkctl", runner=fleet.runner))
    assert sorted(r.key for r in recipes) == sorted(
        f"vonk-forge/r{i}" for i in range(6)
    )
    assert commit == "lib-commit-1"
    library_calls = [c for _, c in fleet.calls if c[:2] == ("recipe", "library")]
    assert "--cursor" not in library_calls[2]  # the restart began at the first page


def test_a_timed_out_page_is_retried_not_fatal() -> None:
    fleet = _fleet_with(4)
    fleet.library_faults = ["timeout", "timeout", None]
    models = fetch_models(Vonkctl("vonkctl", runner=fleet.runner))
    assert len(models) == 4


def test_rows_already_read_survive_a_failed_page_and_a_complete_pass_prunes_the_gone() -> (
    None
):
    fleet = _fleet_with(4)
    listing = recipe_listing(Vonkctl("vonkctl", runner=fleet.runner))
    listing.begin(0)
    assert not listing.step()  # page 1: two rows
    fleet.library_faults = ["timeout"]
    assert not listing.step()
    assert "transport_timeout" in listing.last_error
    assert len(listing.rows) == 2  # still usable
    assert listing.step(1.0)
    assert len(listing.rows) == 4
    assert listing.passes == 1
    del fleet.recipes["vonk-forge/r3"]
    listing.begin(2)
    while not listing.step(3.0):
        pass
    assert "vonk-forge/r3" not in listing.rows  # dropped only after a complete pass


def test_scheduling_continues_on_the_cached_listing_while_pages_fail(
    tmp_path: Path, gateway: Gateway
) -> None:
    recipes = [FakeRecipe(f"r{i}", (f"m{i}",)) for i in range(4)]
    sweep, fleet, _ = make_sweep(
        tmp_path,
        recipes,
        [FakeModel(f"m{i}") for i in range(4)],
        gateway=gateway,
        catalog_seconds=30,
    )
    # After the first pass, every refresh page fails for a long time; a restart is also forced.
    fleet.library_faults = [None] * 8 + ["timeout", "cursor", "timeout", "timeout"] * 6
    assert sweep.run() == 0
    assert {e["status"] for e in sweep.state.recipes.values()} == {"passed"}
    assert any(
        "library page failed" in e["message"] for e in sweep.state.data["events"]
    )


def test_shared_platform_list_vector_keeps_pins_ports_and_serving_checks():
    """Consume the same projection-only list vector as vonkctl's renderer."""

    page = json.loads((FIXTURES / "library-list.json").read_text())
    row = page["recipes"][0]
    recipe = parse_recipe(row, page["library"]["commit"])
    assert recipe is not None
    assert recipe.key == "vonk-forge/synthetic-tiny-build"
    assert recipe.library_commit == "a" * 40
    assert recipe.model_digests == tuple(
        sorted(selection["content_sha256"] for selection in row["projected"]["models"])
    )
    assert recipe.adapter == row["projected"]["interfaces"][0]["adapter"]
    assert recipe.ports == (row["projected"]["interfaces"][0]["port"],)
    assert recipe.base_image == row["projected"]["base_image_digest"]
    assert recipe.checks == tuple(row["projected"]["validation"]["serving"]["checks"])


# ----------------------------------------------------------------------------
# An enrolled Spark that goes offline keeps its lane: a wait, never a verdict.
#
# Recorded on the hardware sweep (2026-10-13): the Controller failed the load of
# qwen3-8-27b-nvfp4-dflash2-eugr-vllm-single (run-switch.final-verification-timeout) while
# its run kept starting on spark-3542, and the Spark stopped reporting (offline, stale,
# last seen 21:53:10Z). Two minutes later the sweep counted online Sparks, found 1, and
# skipped 79 multi-Spark recipes as "not testable on this fleet: needs 2 Sparks, 1 usable";
# the spark-3542 lane vanished from the status. Testable is the enrolled topology; fewer
# lanes online is a wait, and the lane stays, with the Controller's reason.


FIXTURE = json.loads(
    (FIXTURES / "sweep-offline-lane-2026-10-13.json").read_text(encoding="utf-8")
)


OFFLINE, ONLINE = FIXTURE["nodes"]  # spark-3542 (offline, stale), spark-2297


ORPHAN = OFFLINE["loaded"][0]  # the failed application's run, still starting


SINGLES = ("skintokens-pytorch-single", "gemma-4-e2b-it-q8-0-ggml-org-llamacpp-single")


DUALS = tuple(
    e["recipe"].partition("/")[2]
    for e in FIXTURE["skipped_examples"]
    if e["node_count"] == 2
)


EIGHT = next(
    e["recipe"].partition("/")[2]
    for e in FIXTURE["skipped_examples"]
    if e["node_count"] == 8
)


def _results(tmp_path: Path) -> list[dict[str, Any]]:
    path = tmp_path / "results.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _recorded_world(tmp_path: Path, gateway: Gateway, *, enrolled=(OFFLINE, ONLINE)):
    recipes = [
        *(FakeRecipe(slug, local="cached", memory=20 * GB) for slug in SINGLES),
        *(FakeRecipe(slug, node_count=2, local="cached") for slug in DUALS),
        FakeRecipe(EIGHT, node_count=8, local="cached"),
    ]
    sweep, fleet, clock = make_sweep(
        tmp_path,
        recipes,
        [FakeModel("m1", local="cached")],
        gateway=gateway,
        only=(*SINGLES, *DUALS, EIGHT),
    )
    fleet.sparks = [(n["id"], n["display_name"]) for n in enrolled]
    if OFFLINE in enrolled:
        fleet.offline_nodes = {OFFLINE["id"]}
        fleet.offline_facts = {OFFLINE["id"]: dict(OFFLINE["connection"])}
        selector = FIXTURE["deferred"]["recipe"]
        fleet.recipes[selector] = FakeRecipe(
            selector.partition("/")[2], alias=ORPHAN["alias"]
        )
        fleet.runs.append(
            {
                "alias": ORPHAN["alias"],
                "recipe": selector,
                "run_id": ORPHAN["run_id"],
                "node_ids": [OFFLINE["id"]],
                "ready": False,  # starting: the application failed, the run did not end
            }
        )
        sweep.state.data["own_aliases"] = [ORPHAN["alias"]]
    # The recorded verdicts, as the sweep wrote them at 21:55:45Z.
    for example in FIXTURE["skipped_examples"]:
        sweep.state.entry(example["recipe"]).update(
            status="skipped",
            reason=f"not testable on this fleet: needs {example['node_count']} Sparks, 1 usable",
            reason_kind="fleet",
        )
    sweep.state.save()
    return sweep, fleet, clock


def test_the_recorded_offline_spark_is_a_wait_and_its_lane_returns(
    tmp_path: Path, gateway: Gateway
) -> None:
    sweep, fleet, clock = _recorded_world(tmp_path, gateway)
    seen: list[dict[str, Any]] = []

    def watch(_now: float) -> None:
        if not sweep.catalog_loaded:
            return
        statuses = {k: e.get("status") for k, e in sweep.state.recipes.items()}
        offline = OFFLINE["id"] in fleet.offline_nodes
        if offline:
            seen.append({"statuses": statuses, "status": build_status(sweep)})
        singles_done = all(statuses.get(f"vonk-forge/{s}") == "passed" for s in SINGLES)
        if offline and singles_done:
            fleet.offline_nodes.clear()  # the Spark answers again

    clock.hooks.append(watch)
    assert sweep.run() == 0

    entries = sweep.state.recipes
    # The online lane carried on while the duals waited; the duals ran once the lane was back.
    assert all(
        entries[f"vonk-forge/{s}"]["status"] == "passed" for s in SINGLES + DUALS
    )
    assert not any(run["run_id"] == ORPHAN["run_id"] for run in fleet.runs)
    # The topology verdict stays a verdict, now about the enrolled fleet.
    eight = entries[f"vonk-forge/{EIGHT}"]
    assert eight["status"] == "skipped"
    assert eight["reason"] == "not testable on this fleet: needs 8 Sparks, 2 enrolled"

    # While spark-3542 was offline: never skipped, its lane shown with the Controller's reason.
    assert seen
    for observed in seen:
        assert all(observed["statuses"][f"vonk-forge/{d}"] != "skipped" for d in DUALS)
        assert set(observed["status"]["lanes"]) == {"spark-3542", "spark-2297"}

    rows = _results(tmp_path)
    healed = [
        r
        for r in rows
        if r.get("step") == "reconcile"
        and r.get("status") == "pending"
        and r["recipe"].endswith(DUALS[0])
    ]
    assert healed
    assert "waiting for 1 more lane" in healed[0]["reason"]
    assert "controller_document" in healed[0]
    assert not [
        r
        for r in rows
        if r.get("status") == "skipped" and r["recipe"].partition("/")[2] in DUALS
    ]
    lane = [r for r in rows if r.get("step") == "lane"]
    assert [(r["spark"], r["status"]) for r in lane] == [
        ("spark-3542", "waiting"),
        ("spark-3542", "available"),
    ]
    assert "stale" in json.dumps(lane[0]["controller_document"])


def test_the_status_says_how_many_lanes_a_queued_recipe_waits_for(
    tmp_path: Path, gateway: Gateway
) -> None:
    sweep, _, _ = _recorded_world(tmp_path, gateway)
    sweep.preflight()
    sweep.refresh_catalog()
    sweep.heal_fleet_skips()
    sweep.cached_models = sweep._cached_models()
    sweep.queue = [f"vonk-forge/{k}" for k in (*DUALS, *SINGLES)]
    assert build_status(sweep)["waiting_for_lanes"]
    assert sweep.state.recipes[f"vonk-forge/{DUALS[0]}"]["status"] == "pending"
    # The online lane is offered the singles; the duals wait for theirs.
    assert [r.key for r in sweep.ready_candidates()] == [
        f"vonk-forge/{k}" for k in SINGLES
    ]


def test_a_spark_that_is_not_enrolled_is_a_topology_verdict(
    tmp_path: Path, gateway: Gateway
) -> None:
    sweep, _, _ = _recorded_world(tmp_path, gateway, enrolled=(ONLINE,))
    assert sweep.run() == 0
    entries = sweep.state.recipes
    assert all(entries[f"vonk-forge/{s}"]["status"] == "passed" for s in SINGLES)
    for slug in DUALS:
        entry = entries[f"vonk-forge/{slug}"]
        assert entry["status"] == "skipped"
        assert (
            entry["reason"] == "not testable on this fleet: needs 2 Sparks, 1 enrolled"
        )
    skips = [
        r
        for r in _results(tmp_path)
        if r.get("status") == "skipped" and r.get("step") == "reconcile"
    ]
    assert skips
    assert all("controller_document" in r for r in skips)


# -- 22:29Z: the online lane idled behind a clearing refused for the offline Spark ----------
LATER = FIXTURE["at_22_29"]


def test_an_undeliverable_stop_of_ours_does_not_hold_the_online_lane(
    tmp_path: Path, gateway: Gateway
) -> None:
    """Recorded at 22:29Z: our leftover on spark-2297 blocked the next review; every clearing
    was refused because its whole-fleet stops also reached our orphan run on the offline
    spark-3542, and the online lane idled ("IDLE WITH READY WORK") behind it."""
    offline, online = LATER["nodes"]
    orphan, leftover = offline["loaded"][0], online["loaded"][0]
    blocked = LATER["blocked_recipe"].partition("/")[2]
    sweep, fleet, clock = make_sweep(
        tmp_path,
        [FakeRecipe(blocked, local="cached", memory=20 * GB)],
        [FakeModel("m1", local="cached")],
        gateway=gateway,
        only=(blocked,),
        stop_at_end=False,  # this scenario observes pending offline cleanup before delivery
    )
    fleet.sparks = [(n["id"], n["display_name"]) for n in (offline, online)]
    fleet.offline_nodes = {offline["id"]}
    fleet.offline_facts = {offline["id"]: dict(offline["connection"])}
    for node, run in ((offline, orphan), (online, leftover)):
        selector = f"vonk-forge/{run['alias'].replace('.', '-')}-recorded"
        fleet.recipes[selector] = FakeRecipe(
            selector.partition("/")[2], alias=run["alias"]
        )
        fleet.runs.append(
            {
                "alias": run["alias"],
                "recipe": selector,
                "run_id": run["run_id"],
                "node_ids": [node["id"]],
                "ready": run["run_state"] == "running",
            }
        )
    fleet.profiles[90] = {
        "revision": 1,
        "latest": None,
        "labels": {"purpose": "hardware-sweep"},
        "assignments": list(LATER["profile_10_assignments"]),
    }
    sweep.state.data.update(
        own_aliases=[orphan["alias"], leftover["alias"]],
        cleared_for=LATER["cleared_for"],
        clearing_refusal=LATER["clearing_refusal"],
        takeover_budget={**LATER["takeover_budget"], "next_check": 0.0},
    )
    sweep.state.save()
    sweep.preflight()
    sweep.refresh_catalog()
    # The recorded block: the review of the next single on spark-2297 names our leftover.
    recipe = sweep.recipes[LATER["blocked_recipe"]]
    sweep._blocked({}, {}, [policy.Placement(recipe, (online["id"],))], clock.now())
    waits = [r for r in _results(tmp_path) if r.get("status") == "waiting"]
    assert waits
    assert "clearing again" in waits[-1]["reason"]
    # The clearing is submitted: its stop on the offline Spark is queued, not a refusal.
    sweep._take_over(clock.now())
    assert sweep.state.data.get("cleared_by")
    assert "clearing_refusal" not in sweep.state.data
    assert sweep.state.data["takeover_budget"]["attempts"] == 0

    alerts: list[str] = []
    clock.hooks.append(lambda _t: alerts.extend(sweep.state.data.get("alerts", [])))
    assert sweep.run() == 0

    assert sweep.state.recipes[LATER["blocked_recipe"]]["status"] == "passed"
    assert not [a for a in alerts if a.startswith("IDLE WITH READY WORK")]
    assert not any(run["run_id"] == leftover["run_id"] for run in fleet.runs)
    # The stop of our orphan waits on the Spark; it is never a reason to refuse the clearing.
    assert any(run["run_id"] == orphan["run_id"] for run in fleet.runs)
    assert not any("offline Spark" in str(r.get("reason")) for r in _results(tmp_path))
    queued = [
        effect
        for app in fleet.apps.values()
        for effect in app.get("effects", [])
        if effect["target_id"] == orphan["run_id"]
    ]
    assert queued
    assert all(effect["state"] == "pending" for effect in queued)
    fleet.offline_nodes.clear()  # the Spark answers: the queued stop is delivered
    clock.sleep(600)
    sweep.vk.run("fleet")
    assert not any(run["run_id"] == orphan["run_id"] for run in fleet.runs)

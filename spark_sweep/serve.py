"""``tools/sweep-recipes serve``: one unattended cycle, which a supervisor runs in a loop.

A cycle decides from fresh facts, never from a saved phase (``decide``):

- the state holds the fleet (lanes, an owner restore still owed): ``run`` at once. It
  adopts the work, drains under ``pause`` and restores the owner profile;
- the ``pause`` file is present: idle. No ``plan``: it writes nothing, so it would only add
  Controller reads;
- nothing is due (``plan``'s pending, the recipes ``run`` would test): poll again after
  10 to 30 minutes;
- work is due: wait for an idle artifact-job queue (no active job on any loaded run, two
  checks 5 minutes apart), then ``run`` to completion.

Every wait ends at ``POLL_BOUND_SECONDS`` with exit 0, so the supervisor fetches the
newest source and the next cycle logs in again before it reads the queue afresh (the
owner's jobs come first, owner rule 2026-11-15); each check is logged. ``run``'s exit code
is the cycle's (0, 75 refetch, 143 detach, 130 cancel). A required login that fails exits 1.

The Controller login is renewed from an admin password file (owner decision 2026-12-06)
when it is missing, refused or expired (required), or past half its life (renewed early:
a failure is logged and the working token carries on), so a run of several days never
meets an expired token. The password goes to ``vonkctl auth login --password-stdin``, never to
argv or a log. A dispatch thread starts the upstream workflows on GitHub whose last run is
older than an hour (owner 2026-12-06; their own cron stays as a fallback).
"""

from __future__ import annotations

import itertools
import json
import os
import random
import subprocess
import threading
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from functools import partial
from pathlib import Path

from recipe_tooling.qualification.memory_need.constants import SPARK_MEMORY_BYTES
from recipe_tooling.qualification.own_pulls import REPOSITORY

from .catalog import fetch_fleet
from .fanout import DaemonExecutor, gather
from .lifecycle import active
from .state import State
from .stop import PAUSE_FILE
from .sweep_support import Clock
from .vonkctl import LOGIN_CODES, Reply, Vonkctl, VonkctlError

RECHECK_FILE = "recheck.txt"
POLL_SECONDS = (
    600.0,
    1800.0,
)  # jittered: plan again this long after a plan with nothing due
POLL_BOUND_SECONDS = (
    3600.0  # an idle cycle ends here, so the supervisor fetches the source
)
PAUSE_POLL_SECONDS = 60.0
QUEUE_CHECK_SECONDS = 300.0
QUEUE_IDLE_CHECKS = 2
# Half the Controller's 30-day CLI token: renewed long before a run could outlive it.
TOKEN_RENEW_SECONDS = 15 * 86400.0
LOGIN_FAILED_EXIT = 1
DISPATCH_CHECK_SECONDS = 600.0
DISPATCH_STALE_SECONDS = 3600.0
UPSTREAM_WORKFLOWS = ("refresh-upstream.yml", "upstream-drift.yml")
# vonkctl reads this token file instead of its stored login (``VONK_CONTROL_URL`` only
# names the Controller a first login goes to).
TOKEN_FILE_ENV = "VONK_CONTROL_TOKEN_FILE"

# (argv) -> (exit code, stdout, stderr)
CommandRunner = Callable[[Sequence[str]], tuple[int, str, str]]


class LoginNeed(StrEnum):
    NONE = "none"
    RENEW = "renew"  # past half its life: renewed early, the token still works
    REQUIRED = "required"  # missing, expired or refused: nothing works without it


class ServeStep(StrEnum):
    RUN = "run"
    WAIT_PAUSE = "wait-pause"
    WAIT_DUE = "wait-due"
    WAIT_QUEUE = "wait-queue"
    END = "end"


@dataclass(frozen=True)
class Facts:
    holds_fleet: bool  # the state owes the fleet a finish: adopt, drain or restore
    paused: bool
    due: bool
    idle_checks: int  # consecutive checks that saw no active artifact job
    expired: bool  # the cycle's idle bound has passed


CYCLE_ENDS = frozenset({ServeStep.RUN, ServeStep.END})


def decide(facts: Facts) -> ServeStep:
    """The one decision, from the facts of this moment."""
    if facts.holds_fleet:
        return ServeStep.RUN
    if facts.paused:
        return ServeStep.END if facts.expired else ServeStep.WAIT_PAUSE
    if not facts.due:
        return ServeStep.END if facts.expired else ServeStep.WAIT_DUE
    if facts.idle_checks < QUEUE_IDLE_CHECKS:
        # Bounded too: the next cycle logs in again if the reads are refused.
        return ServeStep.END if facts.expired else ServeStep.WAIT_QUEUE
    return ServeStep.RUN


@dataclass
class Serve:
    state_dir: Path
    vk: Vonkctl
    clock: Clock
    plan_due: Callable[[Sequence[str]], bool]  # the recheck flags -> anything due
    run: Callable[[Sequence[str]], int]  # the recheck flags -> run's exit code
    known: Collection[str]  # recipe keys and slugs a recheck may name
    login: Callable[[], str | None] | None = None  # None: no password file
    dispatch: Callable[[], None] | None = None
    jitter: Callable[[float, float], float] = random.uniform

    def cycle(self) -> int:
        stop = threading.Event()
        if self.dispatch is not None:
            threading.Thread(
                target=_dispatch_loop, args=(self.dispatch, stop), daemon=True
            ).start()
        try:
            return self._cycle()
        finally:
            stop.set()

    def _cycle(self) -> int:
        need = login_need(self.vk, self.clock.now())
        if need is not LoginNeed.NONE:
            if self.login is None:
                _say(f"Controller login {need}, and no --admin-password-file")
            elif (error := self.login()) is None:
                _say("logged in to the Controller")
            elif need is LoginNeed.REQUIRED:
                _say(f"login failed: {error}")
                return LOGIN_FAILED_EXIT
            else:
                _say(f"early renewal failed, the token still works: {error}")
        flags = recheck_flags(self.state_dir, self.known)
        holds = holds_fleet(self.state_dir / "state.json")
        start = self.clock.now()
        due = False
        idle = 0
        step = ServeStep.WAIT_DUE
        while step not in CYCLE_ENDS:
            paused = (self.state_dir / PAUSE_FILE).exists()
            if not (holds or paused or due):
                due = self.plan_due(flags)
            elapsed = self.clock.now() - start
            step = decide(
                Facts(holds, paused, due, idle, elapsed >= POLL_BOUND_SECONDS)
            )
            left = POLL_BOUND_SECONDS - elapsed
            if step is ServeStep.WAIT_QUEUE:
                active = active_jobs(self.vk)
                idle = idle + 1 if active == 0 else 0
                _say(
                    "waiting for an idle artifact-job queue: "
                    + (
                        "unreadable"
                        if active is None
                        else f"{active} active job(s), idle check {idle}/{QUEUE_IDLE_CHECKS}"
                    )
                )
                if idle < QUEUE_IDLE_CHECKS:
                    self.clock.sleep(min(QUEUE_CHECK_SECONDS, left))
            elif step is ServeStep.WAIT_PAUSE:
                _say("paused: the pause file is present")
                self.clock.sleep(min(PAUSE_POLL_SECONDS, left))
            elif step is ServeStep.WAIT_DUE:
                _say("nothing due")
                self.clock.sleep(min(self.jitter(*POLL_SECONDS), left))
        if step is ServeStep.RUN:
            _say("running" + (": resuming the fleet it holds" if holds else ""))
            return self.run(flags)
        _say("nothing to run within the bound: ending the cycle")
        return 0


def _say(text: str) -> None:
    print(f"serve: {text}", flush=True)


def holds_fleet(state_path: Path) -> bool:
    """The last run left lanes, or an owner restore it still owes."""
    try:
        state = State.load(state_path)
    except (OSError, ValueError):
        return True  # ``run`` reads it and says what is wrong
    return bool(
        state.slots or state.data.get("dirty") or state.data.get("finalization")
    )


def recheck_flags(state_dir: Path, known: Collection[str]) -> list[str]:
    """``--recheck`` for each name in ``recheck.txt`` (one per line) that names a recipe.

    An unknown name is logged and left out: unattended, refusing it would stop every cycle.
    """
    try:
        names = (state_dir / RECHECK_FILE).read_text(encoding="utf-8").split()
    except FileNotFoundError:
        return []
    except OSError as error:
        _say(f"{RECHECK_FILE} unreadable ({type(error).__name__}): no rechecks")
        return []
    unknown = sorted({name for name in names if name not in known})
    if unknown:
        _say(f"{RECHECK_FILE} names no recipe: {', '.join(unknown)}")
    return [flag for name in names if name in known for flag in ("--recheck", name)]


def login_need(vk: Vonkctl, now: float) -> LoginNeed:
    """Required: no login, an expired token or one the Controller refuses. Renew: past
    half its life, still working."""
    status = vk.run("auth", "status")
    if status.code in LOGIN_CODES:
        return LoginNeed.REQUIRED
    document = status.document
    # A failed check still answers with the status document (exit 2): read it.
    if not isinstance(document, Mapping) or status.is_error_document:
        return LoginNeed.NONE  # no answer that settles it: the next cycle asks again
    expires = document.get("token_expires_at")
    if not isinstance(expires, str):
        return LoginNeed.NONE  # a token file from the environment: not ours to renew
    try:
        left = datetime.fromisoformat(expires).timestamp() - now
    except ValueError:
        left = TOKEN_RENEW_SECONDS / 2  # unreadable: renew early, never stop on it
    if left <= 0 or (
        document.get("check") != "ok" and vk.run("fleet").code in LOGIN_CODES
    ):
        return LoginNeed.REQUIRED
    return LoginNeed.RENEW if left < TOKEN_RENEW_SECONDS else LoginNeed.NONE


def vonkctl_login(executable: str, password_file: Path) -> str | None:
    """``vonkctl auth login --password-stdin`` from the file's first line; None on success."""
    if os.environ.get(
        TOKEN_FILE_ENV
    ):  # it would shadow the login: never mint for nothing
        return f"{TOKEN_FILE_ENV} is set and would override the login: unset it"
    try:
        lines = password_file.read_text(encoding="utf-8").splitlines()
    except OSError as error:
        return f"admin password file unreadable ({type(error).__name__})"
    if not lines or not lines[0]:
        return "the admin password file is empty"
    argv = [executable, "--json", "--no-input", "auth", "login", "--password-stdin"]
    try:
        done = subprocess.run(
            argv,
            input=lines[0] + "\n",
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        return f"vonkctl auth login: {type(error).__name__}"
    try:
        document = json.loads(done.stdout) if done.stdout.strip() else None
    except ValueError:
        document = None
    reply = Reply(tuple(argv), done.returncode, document, done.stderr, done.stdout)
    return None if reply.ok else reply.error_text


def active_jobs(vk: Vonkctl) -> int | None:
    """Active artifact jobs on any loaded run (``lifecycle.active``); None when unreadable.

    A job still being prepared (no state) or waiting for an operator holds nothing.
    """
    try:
        fleet = fetch_fleet(vk, SPARK_MEMORY_BYTES)
    except VonkctlError:
        return None
    run_ids = sorted({p.run_id for p in fleet.presences if p.run_id})
    replies = gather(
        {r: partial(vk.run, "job", "list", "--run", r) for r in run_ids},
        DaemonExecutor(),
    )
    total = 0
    for outcome in replies.values():
        reply = outcome.value
        if not isinstance(reply, Reply):
            return None
        if reply.is_not_found:
            continue  # the run ended meanwhile
        jobs = reply.document.get("jobs") if isinstance(reply.document, dict) else None
        if not reply.ok or not isinstance(jobs, list):
            return None
        total += sum(
            1
            for job in jobs
            if isinstance(job, dict)
            and job.get("state") is not None  # still being prepared: holds nothing
            and active(job["state"])  # an unknown state counts as active
        )
    return total


def gh_runner(argv: Sequence[str]) -> tuple[int, str, str]:
    try:
        done = subprocess.run(
            list(argv), capture_output=True, text=True, timeout=60, check=False
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        return 127, "", type(error).__name__
    return done.returncode, done.stdout, done.stderr


def _last_run(out: str) -> float | None:
    """The newest run's start (``gh run list --json createdAt``); None when it has none."""
    runs = json.loads(out)
    return datetime.fromisoformat(runs[0]["createdAt"]).timestamp() if runs else None


def dispatch_upstream(gh: CommandRunner, now: float) -> None:
    """Start each upstream workflow whose newest run is older than an hour (or absent).

    GitHub's own timestamps decide; a ``gh`` failure is logged and never stops the cycle.
    """
    for workflow in UPSTREAM_WORKFLOWS:
        code, out, err = gh(
            [
                *("gh", "run", "list", "-R", REPOSITORY, "--workflow", workflow),
                *("--limit", "1", "--json", "createdAt"),
            ]
        )
        try:
            if code != 0:
                raise ValueError(err.strip()[:200])
            last = _last_run(out)
        except (ValueError, TypeError, KeyError, IndexError) as error:
            _say(f"dispatch: {workflow} runs unreadable: {error}")
            continue
        if last is not None and now - last < DISPATCH_STALE_SECONDS:
            continue
        code, _, err = gh(["gh", "workflow", "run", workflow, "-R", REPOSITORY])
        _say(
            f"dispatch: started {workflow}"
            if code == 0
            else f"dispatch: {workflow} not started: {err.strip()[:200]}"
        )


def _dispatch_loop(dispatch: Callable[[], None], stop: threading.Event) -> None:
    """Every ``DISPATCH_CHECK_SECONDS`` until the cycle ends (``stop``)."""
    for _ in itertools.count():
        try:
            dispatch()
        except Exception as error:  # noqa: BLE001 - the dispatch never ends the cycle
            _say(f"dispatch failed: {type(error).__name__}")
        if stop.wait(DISPATCH_CHECK_SECONDS):
            return

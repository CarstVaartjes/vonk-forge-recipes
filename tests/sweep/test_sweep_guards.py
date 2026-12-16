"""Class guards and shared vocabularies with the helper."""

from __future__ import annotations

import ast
import json
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError
from repo_root import FIXTURES, ROOT
from sweep_fakes import FakeModel, FakeRecipe, make_sweep
from sweep_sources import run_source

from spark_sweep import policy, verdict, workload_exit
from spark_sweep.evidence_publisher import EvidencePublisher, SweepEvidenceExit
from spark_sweep.lifecycle import ACTIVE, STATES, TERMINAL, WAITING, RecipeStatus
from spark_sweep.sweep_contract import (
    SweepFailureClass,
    SweepStorageCode,
    SweepWait,
    SweepWaitExpiry,
    SweepWaitReason,
    WorkloadExitCause,
    WorkloadExitFacts,
    WorkloadMemoryTrigger,
)
from spark_sweep.verdict import Disposition
from spark_sweep.vonkctl import CLIENT_CONTRACT_MISMATCH
from vonk_forge_contracts import QualificationCauseCode

# ----------------------------------------------------------------------------
# Class guards: published vocabulary, bounded Controller waits, evidence and untyped access.
#
# The sweep follows the Controller's verdicts (``spark_sweep/verdict.py``). These guards are
# AST-based and whole-tree over ``spark_sweep`` (it is small):
#
# * all wait budgets go through one primitive; own-work stalls follow progress;
# * a recipe's attempt counter moves only after ``disposition(...)`` decided the outcome;
# * every lane exit writes a results row, through the one writer ``record_result``.


SWEEP = [*sorted((ROOT / "spark_sweep").glob("*.py")), ROOT / "tools/sweep-recipes"]


def test_fake_sweeps_cannot_launch_the_live_evidence_publisher(tmp_path, monkeypatch):

    def subprocess_forbidden(*args, **kwargs):
        raise AssertionError("a publisher subprocess escaped test isolation")

    monkeypatch.setattr(
        "spark_sweep.evidence_publisher.subprocess.Popen", subprocess_forbidden
    )
    directory = tmp_path / "publisher"
    publisher = EvidencePublisher(tmp_path / "results.jsonl", directory, Path("worker"))
    with pytest.raises(pytest.fail.Exception, match="disable evidence publication"):
        publisher.tick(0)
    assert not directory.exists()


def _functions(tree: ast.AST) -> Iterator[ast.FunctionDef | ast.AsyncFunctionDef]:
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            yield node


def _name(node: ast.AST) -> str | None:
    """The name a call, attribute, subscript key or variable refers to."""
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    if isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Constant):
        return str(node.slice.value)
    return None


def _calls(node: ast.AST, names: frozenset[str] | set[str]) -> list[ast.Call]:
    return [
        item
        for item in ast.walk(node)
        if isinstance(item, ast.Call) and _name(item.func) in names
    ]


# -- P1: a wait is not a failure; only a stall ends progressing work ------------------
#: Calls that end a lane's work or put a verdict on it.
ENDING = frozenset(
    {
        "_cancel_load",
        "_end_load",
        "_fail_slot",
        "_record_failure",
        "_retire",
        "_stalled",
        "_timeout",
        "cancel",
        "requeue",
    }
)


def unbounded_whiles(source: str) -> list[int]:
    """A loop waits on progress: it asks ``progress_verdict`` or its bound advances in its body."""
    bad = []
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.While):
            continue
        if _calls(node, {"progress_verdict"}):
            continue
        bounds = {
            name
            for item in ast.walk(node.test)
            if isinstance(item, ast.Compare)
            for part in ast.walk(item)
            if (name := _name(part)) is not None
        }
        advancing = any(
            _name(target) in bounds
            for statement in node.body
            for item in ast.walk(statement)
            if isinstance(item, (ast.Assign, ast.AugAssign, ast.AnnAssign))
            for target in (
                item.targets if isinstance(item, ast.Assign) else [item.target]
            )
        )
        if not advancing:
            bad.append(node.lineno)
    return bad


def _is_clock(node: ast.AST) -> bool:
    if isinstance(node, ast.Name) and node.id == "now":
        return True
    return isinstance(node, ast.Call) and _name(node.func) in {
        "now",
        "clock",
        "monotonic",
        "time",
    }


def fixed_caps_ending_work(source: str) -> list[int]:
    """A clock compared with a fixed offset (``now - since > CAP``) never ends work.

    Waits use the shared primitive (``progress_verdict``); a fixed cap may pace a poll or a
    backoff, but a branch that ends a lane, records a verdict or raises on it fails CI.
    """
    bad = []
    for function in _functions(ast.parse(source)):
        if _calls(function, {"progress_verdict"}):
            continue
        timed: set[str] = set()  # names assigned from the clock
        capped: set[str] = set()  # names assigned from an offset (a cap)
        for item in ast.walk(function):
            if isinstance(item, ast.Assign):
                names = {_name(t) for t in item.targets} - {None}
                if any(_is_clock(part) for part in ast.walk(item.value)):
                    timed |= names  # type: ignore[arg-type]
                if any(isinstance(part, ast.BinOp) for part in ast.walk(item.value)):
                    capped |= names  # type: ignore[arg-type]
        for item in ast.walk(function):
            if not isinstance(item, ast.If):
                continue
            compares = [c for c in ast.walk(item.test) if isinstance(c, ast.Compare)]
            for compare in compares:
                if _calls(compare, {"last_progress"}):
                    continue  # semantic output age, not a total stream duration
                parts = list(ast.walk(compare))
                clock = any(
                    _is_clock(p) or (isinstance(p, ast.Name) and p.id in timed)
                    for p in parts
                )
                cap = any(
                    isinstance(p, ast.BinOp)
                    or (isinstance(p, ast.Name) and p.id in capped)
                    for p in parts
                )
                ends = any(
                    _calls(statement, ENDING)
                    or any(
                        isinstance(s, ast.Raise)
                        and not (
                            isinstance(s.exc, ast.Call)
                            and _name(s.exc.func) == "EvidencePublicationTimeout"
                        )
                        for s in ast.walk(statement)
                    )
                    for statement in item.body
                )
                if clock and cap and ends:
                    bad.append(item.lineno)
                    break
    return bad


def test_wait_guard_accepts_progress_and_rejects_fixed_caps() -> None:
    assert unbounded_whiles("while True:\n    poll()") == [1]
    assert unbounded_whiles(
        "deadline = now() + 60\nwhile now() < deadline:\n    poll()"
    ) == [2]
    # A stall window: the bound advances when the work moves.
    assert unbounded_whiles("while now() < deadline:\n    deadline = now() + 60") == []
    assert (
        unbounded_whiles(
            "while progress_verdict(s, w, window=1, now=now()) is not STALLED:\n"
            "    poll()"
        )
        == []
    )
    capped = (
        "def f(self, slot, now):\n"
        "    if now - slot['since'] > self.cfg.blocked_seconds:\n"
        "        self._end_load(slot, 'x')\n"
    )
    assert fixed_caps_ending_work(capped) == [2]
    derived = (
        "def f(self, slot, now):\n"
        "    stalled = now - slot['at']\n"
        "    if stalled > self.cfg.copy_stall_seconds:\n"
        "        self._timeout(slot)\n"
    )
    assert fixed_caps_ending_work(derived) == [3]
    paced = (
        "def f(self, now):\n"
        "    if now - self.owner_at >= self.cfg.owner_poll_seconds:\n"
        "        self.check()\n"
    )
    assert fixed_caps_ending_work(paced) == []
    judged = (
        "def f(self, slot, now):\n"
        "    progress = progress_verdict(signal, slot, window=1, now=now)\n"
        "    if now - slot['at'] > 5:\n"
        "        self._timeout(slot)\n"
    )
    assert fixed_caps_ending_work(judged) == []
    # The optional repository publisher has its own bounded transport. Its typed
    # timeout must not end a hardware lane or spend a recipe attempt.
    transport = (
        "def command(now, started):\n"
        "    if now - started > 240:\n"
        "        raise EvidencePublicationTimeout('retry metadata transport')\n"
    )
    assert fixed_caps_ending_work(transport) == []
    assert fixed_caps_ending_work(
        transport.replace("EvidencePublicationTimeout", "TimeoutError")
    ) == [2]
    assert fixed_caps_ending_work(
        transport.replace(
            "raise EvidencePublicationTimeout",
            "self._end_load(slot)\n        raise EvidencePublicationTimeout",
        )
    ) == [2]


@pytest.mark.parametrize("path", SWEEP, ids=lambda p: p.name)
def test_every_sweep_wait_follows_progress_not_a_fixed_cap(path: Path) -> None:
    source = path.read_text()
    assert unbounded_whiles(source) == [], str(path)
    assert fixed_caps_ending_work(source) == [], str(path)


#: The one function outside ``verdict.py`` that writes a progress clock: the shift that does not
#: count the time this process was away.
CLOCK_SHIFT = ("sweep_platform.py", "adopt_in_flight")


PROGRESS_CLOCKS = frozenset({"progressed_at", "wait_started_at"})


CLOCK_METHODS = frozenset({"setdefault", "pop", "update"})


def _clock_key(node: ast.AST | None) -> bool:
    return isinstance(node, ast.Constant) and node.value in PROGRESS_CLOCKS


def clock_writes(source: str, exempt: str | None = None) -> list[int]:
    """Lines writing ``progressed_at`` / ``wait_started_at``, outside the function ``exempt``.

    A store or augmented store, ``del``, ``setdefault``/``pop``/``update`` with the key (also a
    dict literal or keyword).
    """
    tree = ast.parse(source)
    skipped = {
        id(inner)
        for function in _functions(tree)
        if function.name == exempt
        for inner in ast.walk(function)
    }
    lines: list[int] = []
    for node in ast.walk(tree):
        if id(node) in skipped:
            continue
        targets: list[ast.expr] = []
        if isinstance(node, ast.Assign):
            targets = node.targets
        elif isinstance(node, (ast.AugAssign, ast.AnnAssign)):
            targets = [node.target]
        elif isinstance(node, ast.Delete):
            targets = node.targets
        hit = any(
            isinstance(target, ast.Subscript) and _clock_key(target.slice)
            for target in targets
        )
        if isinstance(node, ast.Call) and _name(node.func) in CLOCK_METHODS:
            hit = hit or (
                bool(node.args)
                and (
                    _clock_key(node.args[0])
                    or (
                        isinstance(node.args[0], ast.Dict)
                        and any(_clock_key(k) for k in node.args[0].keys)
                    )
                )
            )
            hit = hit or any(
                keyword.arg in PROGRESS_CLOCKS for keyword in node.keywords
            )
        if hit:
            lines.append(node.lineno)  # type: ignore[attr-defined]
    return sorted(lines)


def test_the_clock_guard_finds_every_write_shape() -> None:
    source = (
        'watch["progressed_at"] = now\n'
        'watch.setdefault("wait_started_at", now)\n'
        "watch.update(wait_started_at=now)\n"
        'watch.pop("progressed_at", None)\n'
        'x = watch["progressed_at"]\n'
        'del watch["wait_started_at"]\n'
        'watch["progressed_at"] += 1\n'
        'watch.update({"progressed_at": now})\n'
        "def shift(watch):\n"
        '    watch["progressed_at"] = 0\n'
    )
    assert clock_writes(source) == [1, 2, 3, 4, 6, 7, 8, 10]
    assert clock_writes(source, exempt="shift") == [1, 2, 3, 4, 6, 7, 8]


@pytest.mark.parametrize("path", SWEEP, ids=lambda p: p.name)
def test_progress_clocks_are_written_only_by_the_verdict(path: Path) -> None:
    """A held receipt suspends the engine window, never the no-progress bound: no caller masks a clock."""
    if path.name == "verdict.py":
        return
    exempt = CLOCK_SHIFT[1] if path.name == CLOCK_SHIFT[0] else None
    assert clock_writes(path.read_text(), exempt) == [], str(path)


# -- P2: attempts are spent only on OBSERVE outcomes -----------------------------------
#: Counters that decide a recipe's fate.
FATE_COUNTERS = frozenset(
    {
        "attempts",
        "observe_failures",
        "review_defers",
        "review_freeing",
        "unattributed_requeues",
    }
)


#: Counters of the same name that pace a retry or re-plan and never decide a recipe's fate.
CADENCE = {
    (
        "_leave_fleet",
        "attempts",
    ): "backoff of a durable final fleet intent; never an exhaustion gate",
    ("cleanup_finished", "attempts"): "backoff exponent of an assignment removal retry",
    (
        "_defer_cleanup",
        "attempts",
    ): "backoff exponent of an unreadable cleanup receipt or a present target",
    (
        "_take_over",
        "attempts",
    ): "re-plan trigger: place on free online lanes; ends nothing",
    (
        "_record_pass",
        "attempts",
    ): "a pass is a definite outcome; no budget is consulted",
}


def _increments(function: ast.AST) -> list[tuple[int, str]]:
    found = []
    for item in ast.walk(function):
        if isinstance(item, ast.AugAssign) and isinstance(item.op, ast.Add):
            if (name := _name(item.target)) in FATE_COUNTERS:
                found.append((item.lineno, name))
        elif isinstance(item, ast.Assign) and any(
            isinstance(part, ast.BinOp) and isinstance(part.op, ast.Add)
            for part in ast.walk(item.value)
        ):
            found.extend(
                (item.lineno, name)
                for target in item.targets
                if (name := _name(target)) in FATE_COUNTERS
            )
        elif isinstance(item, ast.Call):
            found.extend(
                (item.lineno, keyword.arg)
                for keyword in item.keywords
                if keyword.arg in FATE_COUNTERS
                and any(
                    isinstance(part, ast.BinOp) and isinstance(part.op, ast.Add)
                    for part in ast.walk(keyword.value)
                )
            )
    return found


def counted_before_disposition(source: str) -> list[tuple[str, int, str]]:
    bad = []
    for function in _functions(ast.parse(source)):
        decided = [call.lineno for call in _calls(function, {"disposition"})]
        for line, name in _increments(function):
            if (function.name, name) in CADENCE:
                continue
            if not any(at <= line for at in decided):
                bad.append((function.name, line, name))
    return bad


def test_attempt_guard_requires_a_disposition_first() -> None:
    early = (
        "def f(self, entry, failure):\n"
        "    entry['attempts'] = entry.get('attempts', 0) + 1\n"
        "    if failure.transient:\n"
        "        return\n"
    )
    assert counted_before_disposition(early) == [("f", 2, "attempts")]
    decided = (
        "def f(self, entry, failure):\n"
        "    outcome = verdict.disposition(failure)\n"
        "    if outcome is WAIT:\n"
        "        return\n"
        "    entry['attempts'] = entry.get('attempts', 0) + 1\n"
    )
    assert counted_before_disposition(decided) == []
    assert counted_before_disposition("def g(e):\n    e.update(attempts=e['n'] + 1)\n")


@pytest.mark.parametrize("path", SWEEP, ids=lambda p: p.name)
def test_attempts_are_counted_only_after_a_disposition(path: Path) -> None:
    assert counted_before_disposition(path.read_text()) == [], str(path)


def test_cadence_exemptions_name_real_functions() -> None:
    names = {
        function.name
        for path in SWEEP
        for function in _functions(ast.parse(path.read_text()))
    }
    assert {function for function, _ in CADENCE} <= names


# -- P6: evidence is never lost --------------------------------------------------------
#: The lane exits: each writes its own row.
LANE_EXITS = frozenset(
    {
        "requeue",
        "_record_failure",
        "_record_pass",
        "_requeue_failed",
        "_schedule_retest",
    }
)


def _sets_status(function: ast.AST) -> bool:
    for item in ast.walk(function):
        if isinstance(item, ast.Assign) and any(
            isinstance(t, ast.Subscript) and _name(t) == "status" for t in item.targets
        ):
            return True
        if (
            isinstance(item, ast.Call)
            and _name(item.func) == "update"
            and any(k.arg == "status" for k in item.keywords)
        ):
            return True
    return False


def silent_lane_exits(source: str) -> list[str]:
    """Functions that move a recipe's result without writing a results row."""
    bad = []
    for function in _functions(ast.parse(source)):
        writes = bool(_calls(function, {"record_result"}))
        exit_without_row = function.name in LANE_EXITS and not writes
        silent_reset = _sets_status(function) and not (
            writes or _calls(function, LANE_EXITS)
        )
        if exit_without_row or silent_reset:
            bad.append(function.name)
    return bad


def stray_log_writers(source: str) -> list[str]:
    """``record_result`` is the one writer of results.jsonl."""
    return [
        function.name
        for function in _functions(ast.parse(source))
        if function.name != "record_result"
        and any(
            isinstance(call.func, ast.Attribute) and _name(call.func.value) == "log"
            for call in _calls(function, {"append"})
        )
    ]


def test_evidence_guard_finds_a_silent_requeue() -> None:
    silent = "def requeue(self, key, why):\n    self.entry(key)['status'] = 'pending'\n"
    assert silent_lane_exits(silent) == ["requeue"]
    reset = "def heal(self, entry):\n    entry.update(status='pending')\n"
    assert silent_lane_exits(reset) == ["heal"]
    via_exit = "def end(self, key):\n    self.requeue(key, 'x')\n"
    assert silent_lane_exits(via_exit) == []
    assert stray_log_writers("def f(self):\n    self.log.append(x=1)\n") == ["f"]


@pytest.mark.parametrize("path", SWEEP, ids=lambda p: p.name)
def test_every_lane_exit_writes_a_results_row(path: Path) -> None:
    source = path.read_text()
    assert silent_lane_exits(source) == [], str(path)
    assert stray_log_writers(source) == [], str(path)


def test_the_lane_exits_exist() -> None:
    source = run_source()
    names = {function.name for function in _functions(ast.parse(source))}
    assert LANE_EXITS | {"record_result"} <= names


# -- published vocabulary ----------------------------------------------------------------
def test_vocabulary_matches_published_controller_contract() -> None:
    published = json.loads((ROOT / "tests/fixtures/sweep-lifecycle.json").read_text())
    assert frozenset(published["LifecycleState"]["enum"]) == STATES
    assert ACTIVE | TERMINAL | WAITING == STATES
    assert not ACTIVE & TERMINAL
    assert not WAITING & TERMINAL
    assert "backoff" in ACTIVE
    assert "observing" in ACTIVE


def test_verdict_codes_match_the_published_enums() -> None:
    published = json.loads((ROOT / "tests/fixtures/sweep-vocabulary.json").read_text())
    words = {
        word
        for name, values in published.items()
        if name != "source"
        for word in values
    }

    used = {
        *SweepStorageCode,
        verdict.PHASE_RETRY,
        verdict.STALLED_CODE,
        verdict.NAS_SPACE_CODE,
        *verdict.PREPARATION_CODES,
        *policy.SWAP_WAIT_CODES,
        *policy.REVIEW_FINAL_CODES,
        *policy.CAPACITY_CODES,
        *verdict.CLIENT_WAIT_DECISIONS,
        verdict.CLIENT_EXIT_DECISION,
        CLIENT_CONTRACT_MISMATCH,
    }
    assert used <= words, sorted(used - words)


def _vocabulary() -> dict[str, Any]:
    return json.loads((ROOT / "tests/fixtures/sweep-vocabulary.json").read_text())


_BLOCKER_LISTS = (
    "RunSwitchCode",
    "RunAdmissionCode",
    "ResourceBlockerCode",
    "ProjectionCode",
)


def test_the_vocabulary_sources_pin_a_vonk_forge_commit() -> None:
    for name, url in _vocabulary()["source"].items():
        assert re.search(r"/blob/[0-9a-f]{40}/", url), f"{name}: pin the source commit"


def test_every_code_class_word_is_a_published_word_or_named_here() -> None:
    published = {w for n in (*_BLOCKER_LISTS, "ClientCode") for w in _vocabulary()[n]}
    # Not vonk-forge words: the sweep's own download-space and transport classes.
    own = {"storage.insufficient_capacity", "controller.transport_timeout"}
    keys = set(policy._CODE_CLASSES) - set(policy.RECIPE_FAILURE_CODES) - own
    assert keys <= published, sorted(keys - published)


def test_the_sweep_never_fails_what_the_controller_retries() -> None:
    waits = set(_vocabulary()["ControllerWaitCodes"])
    assert waits
    assert not policy.REVIEW_FINAL_CODES & waits
    for word in sorted(waits):
        got = verdict.disposition(policy.classify("review", word, "x"))
        assert got is not Disposition.FAIL, word


@pytest.mark.parametrize(
    "word", sorted({w for n in _BLOCKER_LISTS for w in _vocabulary()[n]})
)
def test_every_published_blocker_word_waits_unless_declared_final(word: str) -> None:
    got = verdict.disposition(policy.classify("review", word, "x"))
    if got is Disposition.FAIL:
        assert word in policy.REVIEW_FINAL_CODES | policy.RECIPE_FAILURE_CODES.keys()


@pytest.mark.parametrize("word", sorted(STATES))
def test_fake_can_emit_every_lifecycle_word(tmp_path: Path, word: str) -> None:

    sweep, fleet, _ = make_sweep(tmp_path, [FakeRecipe("a")], [FakeModel("m1")])
    fleet.observations.append((("recipe", "progress"), 0, {"id": "op", "state": word}))
    assert sweep.vk.call("recipe", "progress", "op")["state"] == word


# -- Testable is the enrolled topology, never the momentary online count ------------------
TOPOLOGY = frozenset(
    {
        "enrolled",
        "fleet_capacity",
        "_reconcile_all",
        "_reconcile_entry",
        "heal_fleet_skips",
    }
)


def online_reads(source: str, functions: frozenset[str] | None = None) -> list[str]:
    """Functions that decide from online Sparks: a ``sparks()`` call or an ``.online`` read."""
    return [
        function.name
        for function in _functions(ast.parse(source))
        if (functions is None or function.name in functions)
        and (
            _calls(function, {"sparks"})
            or any(
                isinstance(node, ast.Attribute) and node.attr == "online"
                for node in ast.walk(function)
            )
        )
    ]


def test_the_online_guard_finds_a_skip_from_the_online_count() -> None:
    bad = "def _reconcile_all(self):\n    usable = len(self.sparks())\n"
    assert online_reads(bad, TOPOLOGY) == ["_reconcile_all"]
    filtered = "def main(fleet):\n    return [s for s in fleet.sparks if s.online]\n"
    assert online_reads(filtered) == ["main"]


def test_testable_is_decided_from_enrolled_sparks_only() -> None:
    run = run_source()
    assert online_reads(run, TOPOLOGY) == []
    assert online_reads((ROOT / "spark_sweep/cli.py").read_text()) == []


def test_verdict_writers_do_not_select_identity_from_the_live_catalog() -> None:
    tree = ast.parse(run_source())
    writers = {"_record_pass", "_record_failure", "_facts", "_download_done"}
    checked = set()
    for function in _functions(tree):
        if function.name not in writers:
            continue
        checked.add(function.name)
        assert not any(
            isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Name)
            and node.value.id == "self"
            and node.attr == "recipes"
            for node in ast.walk(function)
        ), f"{function.name} must take accepted identity from the lane/download record"
        assert _calls(function, {"read"}), (
            f"{function.name} must read the frozen record"
        )
    assert checked == writers


# -- S3: counters may pace retries, never settle uncertain work ----------------------
def count_to_terminal(source: str) -> list[tuple[str, int]]:
    counters = FATE_COUNTERS | {"rerequests", "max_attempts", "MAX_REREQUESTS"}

    def counted(node):
        return any(_name(part) in counters for part in ast.walk(node)) or any(
            isinstance(part, ast.Call)
            and _name(part.func) == "get"
            and part.args
            and isinstance(part.args[0], ast.Constant)
            and part.args[0].value in counters
            for part in ast.walk(node)
        )

    def terminal(node):
        return bool(_calls(node, ENDING | {"on_failure"})) or any(
            isinstance(part, ast.Constant)
            and part.value in ("deferred", "failed", "skipped")
            for part in ast.walk(node)
        )

    bad = []
    for function in _functions(ast.parse(source)):
        for item in ast.walk(function):
            if (
                isinstance(item, ast.Call)
                and _name(item.func) == "_record_failure"
                and any(keyword.arg == "final" for keyword in item.keywords)
            ):
                bad.append((function.name, item.lineno))
            if (
                isinstance(item, ast.If)
                and counted(item.test)
                and terminal(function)
                and (
                    any(isinstance(part, ast.Return) for part in ast.walk(item))
                    or terminal(item)
                )
            ):
                # A counted early return also gates later terminal fallthrough.
                bad.append((function.name, item.lineno))
            if (
                isinstance(item, ast.Return)
                and item.value is not None
                and counted(item.value)
                and any(isinstance(part, ast.Compare) for part in ast.walk(item.value))
            ):
                bad.append((function.name, item.lineno))
    return bad


def test_count_to_terminal_detector_catches_fallthrough_and_cache_abandonment():
    assert count_to_terminal(
        "def f(self, n):\n self._record_failure(failure, final=n > 0)\n"
    )
    assert count_to_terminal(
        "def f(e):\n if e['attempts'] < 2: return\n e.update(status='deferred')\n"
    )
    assert count_to_terminal(
        "def f(e):\n return e.get('rerequests', 0) < MAX_REREQUESTS\n"
    )
    assert not count_to_terminal(
        "def f(e):\n e['next_check'] = now + min(2 ** e['attempts'], 600)\n"
    )


@pytest.mark.parametrize("path", SWEEP, ids=lambda p: p.name)
def test_no_sweep_counter_can_terminate_uncertain_work(path):
    assert count_to_terminal(path.read_text()) == [], str(path)


def unowned_stream_reads(source: str) -> list[int]:
    """Blocking HTTP iteration must have semantic inactivity supervision."""
    bad = []
    for function in _functions(ast.parse(source)):
        for item in ast.walk(function):
            if (
                isinstance(item, (ast.For, ast.AsyncFor))
                and _name(item.iter) == "response"
            ):
                bad.append(item.lineno)
            if (
                isinstance(item, ast.Call)
                and _name(item.func) in {"readline", "read1"}
                and not _calls(function, {"last_progress"})
            ):
                bad.append(item.lineno)
    return bad


def test_stream_read_guard_rejects_socket_only_inactivity():
    assert unowned_stream_reads("def f(response):\n for line in response: pass\n")
    assert unowned_stream_reads("def f(response):\n return response.readline()\n")
    assert not unowned_stream_reads(
        "def f(response):\n if now - last_progress() > window: raise TimeoutError\n return response.read1(64)\n"
    )


@pytest.mark.parametrize("path", SWEEP, ids=lambda p: p.name)
def test_blocking_stream_reads_have_semantic_progress_evidence(path):
    assert unowned_stream_reads(path.read_text()) == [], str(path)


def test_wait_record_requires_a_contract_reason_and_finite_expiry_evidence():

    fields = {
        "wait": SweepWait(reason=SweepWaitReason.BLOCKER),
        "started_at": 0,
        "deadline": 600,
        "observed_at": 601,
    }
    assert SweepWaitExpiry.model_validate(fields).wait.reason is SweepWaitReason.BLOCKER
    for required in fields:
        with pytest.raises(ValidationError):
            SweepWaitExpiry.model_validate(
                {key: value for key, value in fields.items() if key != required}
            )


def waits_without_evidence(source: str) -> list[int]:
    bad = []
    for function in _functions(ast.parse(source)):
        writes = [
            item
            for item in ast.walk(function)
            if isinstance(item, ast.Assign)
            and any(
                isinstance(target, ast.Subscript) and _name(target) == "waiting_on"
                for target in item.targets
            )
        ]
        writes += [
            item
            for item in ast.walk(function)
            if isinstance(item, ast.Call)
            and _name(item.func) == "update"
            and any(key.arg == "waiting_on" for key in item.keywords)
        ]
        if writes and function.name != "bounded_wait":
            bad.extend(item.lineno for item in writes)
    return bad


def test_wait_evidence_guard_rejects_free_text_only_holds():
    assert waits_without_evidence("def f(w):\n w['waiting_on'] = 'owner'\n")
    assert not waits_without_evidence(
        "def bounded_wait(w, wait):\n w.update(wait=wait.model_dump(), waiting_on=wait.description, wait_deadline=600)\n"
    )


@pytest.mark.parametrize("path", SWEEP, ids=lambda p: p.name)
def test_waits_must_carry_progress_evidence_and_a_typed_next_check(path):
    assert waits_without_evidence(path.read_text()) == [], str(path)


def test_assignment_failures_are_read_only_through_the_typed_resolver() -> None:
    """The Controller's failure rows name assignments by id; only ``policy.assignment_failures``
    may read them (and ``intended_profile``), or a lane is blamed for another's failure again."""
    allowed = ROOT / "spark_sweep" / "policy.py"
    offenders = []
    for path in sorted((ROOT / "spark_sweep").glob("*.py")):
        if path == allowed:
            continue
        for node in ast.walk(ast.parse(path.read_text())):
            # A read is a call argument (``.get("x")``, ``dig(d, "x")``) or a subscript.
            if isinstance(node, ast.Call):
                keys = [*node.args, *(k.value for k in node.keywords)]
            elif isinstance(node, ast.Subscript):
                keys = [node.slice]
            else:
                continue
            if any(
                isinstance(k, ast.Constant)
                and k.value in ("assignment_failures", "intended_profile")
                for k in keys
            ):
                offenders.append(f"{path.name}:{node.lineno}")
    assert not offenders, (
        f"read through policy.assignment_failures instead: {offenders}"
    )


def test_every_evidence_exit_has_its_own_status_message():
    """A new SweepEvidenceExit member must not fall into the generic 'exited N'."""

    tree = ast.parse((ROOT / "spark_sweep/evidence_publisher.py").read_text())
    tick = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == "_finish"
    )
    mapped = {
        node.attr
        for node in ast.walk(tick)
        if isinstance(node, ast.Attribute)
        and isinstance(node.value, ast.Name)
        and node.value.id == "SweepEvidenceExit"
    }
    assert mapped == {member.name for member in SweepEvidenceExit}


# -- lifecycle words come from the shared vocabulary ---------------------------------------
_LIFECYCLE_WORDS = frozenset(state.value for state in STATES)


#: The legacy spellings the lifecycle vocabulary retired (vonk-forge #2042). Spelled out here, not
#: read from the fixture's description prose, which no longer lists them.
_RETIRED_WORDS = frozenset(
    {"waiting", "partial", "cancelling", "expired", "waiting-for-operator"}
)


#: Words only a lifecycle state speaks: ``failed`` is also a recipe status and is judged by
#: the compare rule, not the collection rule.
_STATE_ONLY_WORDS = _LIFECYCLE_WORDS - {status.value for status in RecipeStatus}


_DRIFT_WORDS = _LIFECYCLE_WORDS | _RETIRED_WORDS


def _words(node: ast.AST, vocabulary: frozenset[str]) -> set[str]:
    return {
        item.value
        for item in ast.walk(node)
        if isinstance(item, ast.Constant) and isinstance(item.value, str)
    } & vocabulary


def _is_state_read(node: ast.AST) -> bool:
    """``x["state"]``, ``x.get("state")``, ``_text(x, "state")``, ``state`` or ``x.state``."""
    if isinstance(node, ast.Name):
        return node.id == "state"
    if isinstance(node, ast.Attribute):
        return node.attr == "state"
    if isinstance(node, ast.Subscript):
        return isinstance(node.slice, ast.Constant) and node.slice.value == "state"
    if isinstance(node, ast.Call):
        return any(
            isinstance(arg, ast.Constant) and arg.value == "state" for arg in node.args
        )
    return False


def _cli_values(node: ast.AST) -> set[int]:
    """Ids of strings that follow a ``--state`` flag: a profile CLI value, not a lifecycle state."""
    skipped: set[int] = set()
    for item in ast.walk(node):
        if isinstance(item, (ast.List, ast.Tuple)):
            for before, value in zip(item.elts, item.elts[1:], strict=False):
                if isinstance(before, ast.Constant) and before.value == "--state":
                    skipped.add(id(value))
    return skipped


def _local_lifecycle_literals(tree: ast.AST) -> list[int]:
    """Lines where a lifecycle word is spelled out instead of named through the vocabulary.

    A collection holding a state-only word or a retired spelling, or a ``state`` read compared
    with a lifecycle word or retired spelling (bare or inside a collection).
    """
    skipped = _cli_values(tree)
    lines = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Set, ast.Tuple, ast.List)):
            held = {
                item.value
                for item in node.elts
                if isinstance(item, ast.Constant)
                and isinstance(item.value, str)
                and id(item) not in skipped
            }
            if held & (_STATE_ONLY_WORDS | _RETIRED_WORDS):
                lines.add(node.lineno)
        elif isinstance(node, ast.Compare):
            sides = [node.left, *node.comparators]
            if any(_is_state_read(side) for side in sides) and any(
                _words(side, _DRIFT_WORDS) for side in sides
            ):
                lines.add(node.lineno)
    return sorted(lines)


def test_retired_spellings_are_not_lifecycle_states() -> None:
    assert not _RETIRED_WORDS & _LIFECYCLE_WORDS


@pytest.mark.parametrize(
    "source",
    [
        'ENDED = frozenset({"succeeded", "failed", "cancelled"})',
        'ENDED = frozenset({"needs-operator", "waiting-for-operator"})',
        'x = job["state"] != "failed"',
        'x = r.get("state") == "failed"',
        'x = r.get("state") not in ("failed", "retired")',
        'x = state in ("needs-operator",)',
        'x = job["state"] == "waiting-for-operator"',
        'x = ["cancelled"]',
    ],
)
def test_lifecycle_literal_guard_catches_drifted_spellings(source: str) -> None:
    assert _local_lifecycle_literals(ast.parse(source)) == [1]


@pytest.mark.parametrize(
    "source",
    [
        'x = {"other", "another"}',
        'x = entry["status"] == "failed"',
        'x = status in ("passed", "failed")',
        "x = state != LifecycleState.FAILED",
        'x = ["--state", "running"]',
        'x = state not in (LifecycleState.FAILED, "retired")',
    ],
)
def test_lifecycle_literal_guard_accepts_the_vocabulary_and_other_fields(
    source: str,
) -> None:
    assert not _local_lifecycle_literals(ast.parse(source))


@pytest.mark.parametrize("path", SWEEP, ids=lambda p: p.name)
def test_the_sweep_names_lifecycle_states_only_through_the_shared_vocabulary(
    path: Path,
) -> None:
    if path.name == "lifecycle.py" or path.suffix != ".py":
        return
    assert not _local_lifecycle_literals(ast.parse(path.read_text())), (
        f"{path.name}: use LifecycleState / TERMINAL / WAITING / ACTIVE from "
        "spark_sweep.lifecycle, not literal state words"
    )


# Named exemptions: "file:line" -> reason. Empty: every real writer is a literal.
_DOWNLOAD_WRITER_EXEMPTIONS: dict[str, str] = {}


def _is_downloads(node: ast.expr) -> bool:
    """`<x>.downloads`, a bare `downloads`, or `<x>["downloads"]`."""
    if isinstance(node, ast.Attribute):
        return node.attr == "downloads"
    if isinstance(node, ast.Name):
        return node.id == "downloads"
    return (
        isinstance(node, ast.Subscript)
        and isinstance(node.slice, ast.Constant)
        and node.slice.value == "downloads"
    )


def _has_accepted_content(value: ast.expr) -> bool:
    if not isinstance(value, ast.Dict):
        return False
    for key, item in zip(value.keys, value.values, strict=True):
        if isinstance(key, ast.Constant) and key.value == "accepted_content":
            return not (isinstance(item, ast.Constant) and item.value is None)
    return False


def _download_stores(node: ast.AST) -> bool:
    if isinstance(node, ast.Assign):
        targets = node.targets
    elif isinstance(node, ast.AnnAssign) and node.value is not None:
        targets = [node.target]
    else:
        return False
    return any(isinstance(t, ast.Subscript) and _is_downloads(t.value) for t in targets)


def _download_writers_without_accepted_content(tree: ast.AST) -> list[int]:
    """Lines storing a download record that is not a literal with accepted_content."""
    bad: list[int] = []
    for node in ast.walk(tree):
        if _download_stores(node):
            assert isinstance(node, (ast.Assign, ast.AnnAssign))
            if node.value is None or not _has_accepted_content(node.value):
                bad.append(node.lineno)
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and _is_downloads(node.func.value)
        ):
            if node.func.attr == "setdefault":
                if len(node.args) < 2 or not _has_accepted_content(node.args[1]):
                    bad.append(node.lineno)
            elif node.func.attr == "update":
                values: list[ast.expr] = [kw.value for kw in node.keywords]
                for arg in node.args:
                    if isinstance(arg, ast.Dict):
                        values.extend(arg.values)
                    else:
                        values.append(arg)  # not a literal: cannot be proven
                if not values or not all(_has_accepted_content(v) for v in values):
                    bad.append(node.lineno)
    return bad


def test_every_download_record_writer_sets_accepted_content() -> None:
    """The class behind the legacy-record heal: no writer may store a download record without it."""
    seen = 0
    for path in sorted((ROOT / "spark_sweep").rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        seen += sum(_download_stores(n) for n in ast.walk(tree))
        for line in _download_writers_without_accepted_content(tree):
            where = f"{path.relative_to(ROOT)}:{line}"
            assert where in _DOWNLOAD_WRITER_EXEMPTIONS, (
                f"{where} stores a download record without a literal "
                "accepted_content (State._adopt drops such records)"
            )
    assert seen, "the download record writers moved: update this guard"


@pytest.mark.parametrize(
    "source",
    [
        'self.state.downloads[k] = {"request_intent": 1}',
        'self.state.downloads[k] = {"accepted_content": None}',
        'rec = {"accepted_content": 1}\nself.state.downloads[k] = rec',
        'self.state.downloads.setdefault(k, {"state": "x"})',
        "self.state.downloads.setdefault(k, rec)",
        'self.state.downloads.update({k: {"state": "x"}})',
        "self.state.downloads.update(other)",
        'self.state.data["downloads"][k] = {"state": "x"}',
        "downloads[k] = make()",
    ],
)
def test_download_writer_guard_flags_every_unproven_shape(source: str) -> None:
    assert _download_writers_without_accepted_content(ast.parse(source))


@pytest.mark.parametrize(
    "source",
    [
        'self.state.downloads[k] = {"accepted_content": c}',
        'self.state.downloads.setdefault(k, {"accepted_content": c})',
        'self.state.downloads.update({k: {"accepted_content": c}})',
        'self.state.data["downloads"][k] = {"accepted_content": c}',
        'self.state.downloads[k]["retry_at"] = 1',
        "self.state.downloads.get(k, {})",
    ],
)
def test_download_writer_guard_accepts_literals_with_accepted_content(
    source: str,
) -> None:
    assert not _download_writers_without_accepted_content(ast.parse(source))


# ----------------------------------------------------------------------------
# The sweep's WorkloadExitCause enum and the helper's ExitCause tokens are one vocabulary.


# Vendored verbatim from vonk-forge (the one owner of the exit-cause tokens:
# its agent_protocol tests prove the vector equals ExitCause::token()).
VECTOR = FIXTURES / "exit-causes-v1.json"


# Source: https://github.com/CarstVaartjes/vonk-forge/blob/02f7a66b4273e1ed803ef03ef6b9fe9215af12dd/
#   agent_protocol/src/vonk_agent_protocol/vectors/exit-causes-v1.json
RECIPE_EXIT = {
    "bad_arguments",
    "python_exception",
    "missing_file",
    "unsupported_gpu_arch",
    "image_arch_mismatch",
}


def _tokens() -> set[str]:
    return set(json.loads(VECTOR.read_text(encoding="utf-8"))["tokens"].values())


def test_exit_cause_enum_and_helper_vector_hold_the_same_tokens() -> None:
    assert {c.value for c in WorkloadExitCause} == _tokens()


@pytest.mark.parametrize("token", sorted(_tokens()))
def test_every_helper_exit_cause_is_classified_by_the_sweep(token: str) -> None:
    failure = workload_exit.classify_application_failure(
        "start", "runtime_process_exited", f"exit_cause={token}"
    )
    assert failure.evidence["exit_cause"] == token  # parsed as a fact, not dropped
    if token in RECIPE_EXIT:
        assert failure.code == QualificationCauseCode.RUNTIME_EXIT
    elif token == "oom_killed":
        assert failure.code == QualificationCauseCode.RUNTIME_OOM
    else:
        assert failure.klass == SweepFailureClass.PLATFORM_EXIT
        assert failure.code not in policy.RECIPE_FAILURE_CODES


# ----------------------------------------------------------------------------
# The sweep's trigger enum and the helper's host-memory-guard triggers are one vocabulary.


# Vendored verbatim from vonk-forge (the one owner of the trigger words: the
# helper's Trigger::ALL, asserted against this vector by the helper's own tests).
TRIGGER_VECTOR = FIXTURES / "host-memory-guard-summary-v1.json"


# Source: https://github.com/CarstVaartjes/vonk-forge/blob/27d09b02cc0f757b3522c317fa94bffe220bcb9d/
#   agent_protocol/src/vonk_agent_protocol/vectors/host-memory-guard-summary-v1.json
def _worst_case() -> dict[str, str]:
    summaries = json.loads(TRIGGER_VECTOR.read_text(encoding="utf-8"))["worst_case"]
    return {re.findall(r"trigger=([a-z_]+)", s)[0]: s for s in summaries}


def test_trigger_enum_and_helper_vector_hold_the_same_words() -> None:
    vector = set(_worst_case())
    assert vector, "the vector lists no trigger"
    for word in vector:
        assert WorkloadMemoryTrigger(word)  # a helper word the sweep cannot parse
    # memory_stall (forge R6) is ahead of the vendored vector; drop the exclusion on re-vendor.
    ahead = {WorkloadMemoryTrigger.MEMORY_STALL.value}
    assert {t.value for t in WorkloadMemoryTrigger} - ahead == vector


@pytest.mark.parametrize("word", sorted(_worst_case()))
def test_every_helper_kill_summary_parses_and_is_not_a_recipe_failure(
    word: str,
) -> None:
    summary = _worst_case()[word]
    facts = WorkloadExitFacts.model_validate(
        dict(re.findall(r"(?:^|\s)(exit_cause|trigger)=([a-z_]+)(?=\s|$)", summary))
    )
    assert facts.trigger == word
    failure = workload_exit.classify_application_failure(
        "start", "application.failed", summary
    )
    if word == WorkloadMemoryTrigger.NVIDIA_ALLOCATION_FAILURE:
        assert failure.code == QualificationCauseCode.RUNTIME_OOM
    else:
        assert failure.klass == SweepFailureClass.PLATFORM_EXIT
        assert failure.code not in policy.RECIPE_FAILURE_CODES

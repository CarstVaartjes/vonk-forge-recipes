"""Failures and blame: one blame rule, the blamed recipe of a shared load, failure evidence."""

from __future__ import annotations

import ast
import contextlib
import io
import json
import threading
import urllib
import urllib.error
from dataclasses import replace
from email.message import Message
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest
from repo_root import FIXTURES
from sweep_fakes import (
    FakeModel,
    FakeRecipe,
    Gateway,
    make_sweep,
    record_swallowed_pass_errors,
)
from sweep_sources import RUN_FILES
from test_qualification_status import Blame as PublishedBlame
from test_qualification_status import Outcome, historical
from test_sweep_vonkctl_smoke import _recipe

from spark_sweep import policy, verdict, workload_exit
from spark_sweep.auth_contract import SmokeAuthClass
from spark_sweep.catalog import parse_fleet
from spark_sweep.definitions import Definitions
from spark_sweep.lifecycle import RecipeStatus
from spark_sweep.policy import TimeoutPolicy, classify, redact
from spark_sweep.qualification import from_history
from spark_sweep.smoke import (
    AssertionFailed,
    HttpConfig,
    _assertion_failure,
    _transport_failure,
    smoke_service,
)
from spark_sweep.smoke_job import _tail
from spark_sweep.sweep_contract import (
    MEMORY_FRAGMENTED_WARNING,
    RunExit,
    SweepFailureClass,
    SweepWaitCode,
    WorkloadExitCause,
    WorkloadMemoryTrigger,
)
from spark_sweep.sweep_failure import FAILURE_FIELDS
from spark_sweep.sweep_support import IDENTICAL_EXIT_LIMIT
from spark_sweep.verdict import Blame, Disposition, disposition, reply_disposition
from spark_sweep.vonkctl import Vonkctl, VonkctlTimeout
from vonk_forge_contracts import QualificationBlame, QualificationCauseCode
from vonk_forge_contracts import QualificationCauseCode as Code

# ----------------------------------------------------------------------------
# One blame rule, proved from the producers: every class a producer can emit is declared,
# and the row the sweep writes for it reads back with the same blame in the published status.


SOURCES = (*RUN_FILES, "smoke.py", "smoke_job.py", "prefetch.py", "workload_exit.py")


CALLS = {"classify", "classify_application_failure"}


UNNAMED = "a-class-nobody-named"


def _values(expr: ast.expr, scope: dict[str, Any], name: str) -> set[str]:
    """The string classes an expression can evaluate to (both arms of a conditional)."""
    if isinstance(expr, ast.IfExp):
        return _values(expr.body, scope, name) | _values(expr.orelse, scope, name)
    value = None
    # A name that cannot be resolved here (a variable, an attribute of a runtime value) is
    # skipped; the scan only counts classes it can read from the source.
    with contextlib.suppress(Exception):
        value = eval(compile(ast.Expression(expr), name, "eval"), scope)  # noqa: S307 - evaluates an expression taken from the repository's own sweep source
    return {str(value)} if isinstance(value, str) and value else set()


def _call_site_classes(texts: dict[str, str] | None = None) -> set[str]:
    """Every class a classify call or a local ``klass`` in the producers can name (AST scan).

    A call without ``klass`` takes the class ``policy.classify`` gives its literal phase.
    """
    root = Path(policy.__file__).parent
    texts = texts or {name: (root / name).read_text() for name in SOURCES}
    scope = {**vars(policy), **vars(verdict), "SmokeAuthClass": SmokeAuthClass}
    found: set[str] = set()
    for name, text in texts.items():
        for node in ast.walk(ast.parse(text)):
            if isinstance(node, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id == "klass" for t in node.targets
            ):
                found |= _values(node.value, scope, name)
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            called = getattr(func, "attr", None) or getattr(func, "id", None)
            if called not in CALLS:
                continue
            args = [kw.value for kw in node.keywords if kw.arg == "klass"]
            if not args and called == "classify" and len(node.args) >= 4:
                args = [node.args[3]]
            for arg in args:
                found |= _values(arg, scope, name)
            if not args and node.args:
                for phase in _values(node.args[0], scope, name):
                    found.add(policy.classify(phase, "", "").klass)
    return found


def _producer_pairs() -> set[tuple[str, str]]:
    """Every (class, code) a producer can emit."""
    pairs = {(klass, code) for code, klass in policy._CODE_CLASSES.items()}
    classes = (
        set(policy._FIXED_CLASS.values())
        | set(policy._CHILD_PHASE.values())
        | {
            str(member)
            for enum in (SmokeAuthClass, SweepFailureClass)
            for member in enum
        }
        | {str(member) for member in SweepWaitCode}
        | _call_site_classes()
    )
    return pairs | {(klass, "") for klass in classes}


def _unnamed() -> list[tuple[str, str]]:
    return sorted(
        (klass, code)
        for klass, code in _producer_pairs()
        if klass not in verdict.DECLARED_CLASSES
        and code not in policy.RECIPE_FAILURE_CODES
    )


def test_the_producer_scan_finds_the_known_call_sites():
    found = _call_site_classes()
    assert {"smoke-assertion", "recipe-data", "smoke-timeout"} <= found


def test_every_class_a_producer_emits_is_declared():
    assert _unnamed() == []


def test_the_guard_fails_for_a_new_classify_call_site():
    source = {"new.py": "policy.classify('warmup', '', detail)"}
    assert "warmup" in _call_site_classes(source) - verdict.DECLARED_CLASSES


def test_the_scan_reads_the_local_klass_variable_and_the_phase_fallback():
    found = _call_site_classes()
    assert {"smoke-request", "smoke-refused", "download", "readiness"} <= found


def test_the_guard_fails_for_a_new_phase_nobody_declared(monkeypatch):
    monkeypatch.setitem(policy._CHILD_PHASE, "warm-up", "warmup")
    assert ("warmup", "") in _unnamed()


@pytest.mark.parametrize(
    ("klass", "code", "expected"),
    [
        *[(k, "", Blame.RECIPE) for k in sorted(verdict.FAIL_CLASSES)],
        *[
            (k, "", Blame.PLATFORM)
            for k in sorted(
                verdict.WAIT_CLASSES
                | verdict.OBSERVE_CLASSES
                | verdict.RECORDED_CLASSES
                | verdict.SKIP_CLASSES
            )
        ],
        (UNNAMED, min(policy.RECIPE_FAILURE_CODES), Blame.RECIPE),
        (verdict.UNATTRIBUTED, min(policy.RECIPE_FAILURE_CODES), Blame.PLATFORM),
        ("review", min(policy.REVIEW_FINAL_CODES), Blame.PLATFORM),
    ],
)
def test_each_class_has_its_blame(klass, code, expected):
    assert verdict.blame(klass, code) is expected


def test_an_unnamed_class_is_observed_never_failed():
    failure = policy.classify("start", "", "x", klass=UNNAMED)
    assert verdict.disposition(failure) is Disposition.OBSERVE


def test_the_controllers_final_word_is_recorded_but_is_the_platforms():
    failure = policy.classify("review", min(policy.REVIEW_FINAL_CODES), "x")
    assert verdict.blame(failure.klass, failure.code) is Blame.PLATFORM
    assert verdict.disposition(failure) is Disposition.FAIL


# -- the boundary: the row _record_failure writes, read back by the published status ------
def _record(tmp_path: Path, failure: policy.Failure):
    recipe = FakeRecipe("a", ("1" * 64,), content="a" * 64)
    sweep, _, _ = make_sweep(tmp_path, [recipe], [FakeModel("1" * 64)])
    sweep.refresh_catalog()
    key = next(iter(sweep.recipes))
    sweep._record_failure(key, failure, None)
    return sweep, key


def _verdict_rows(sweep, key):
    return [
        r
        for r in sweep.log.entries()
        if r.get("recipe") == key and r.get("status") in ("failed", "deferred")
    ]


@pytest.mark.parametrize(
    ("klass", "code"), sorted(_producer_pairs() - {("", "")}), ids=str
)
def test_the_sweep_status_and_the_published_blame_agree(tmp_path, klass, code):
    failure = policy.classify("smoke", code, "detail", klass=klass)
    sweep, key = _record(tmp_path, failure)
    rows = _verdict_rows(sweep, key)
    if verdict.disposition(failure) is not Disposition.FAIL:
        assert rows == []  # a wait, a retry or a skip is not a verdict row
        return
    (row,) = rows
    imported = from_history({**historical(), **row, "recipe": historical()["recipe"]})
    assert imported is not None
    recipe_failed = row["status"] == "failed"
    assert recipe_failed == (verdict.blame(failure.klass, failure.code) is Blame.RECIPE)
    assert imported.blame == (
        PublishedBlame.RECIPE if recipe_failed else PublishedBlame.PLATFORM
    )
    assert imported.outcome == Outcome.FAILED


def test_an_unnamed_class_on_one_identity_ends_after_three_identical_outcomes(tmp_path):

    recipe = FakeRecipe("a", ("1" * 64,), content="a" * 64)
    sweep, _, _ = make_sweep(tmp_path, [recipe], [FakeModel("1" * 64)])
    sweep.refresh_catalog()
    key = next(iter(sweep.recipes))
    failure = policy.classify("start", "x.code", "boom", klass=UNNAMED)
    for _ in range(IDENTICAL_EXIT_LIMIT - 1):
        sweep._record_failure(key, failure, None)
        assert _verdict_rows(sweep, key) == []
    sweep._record_failure(key, failure, None)
    (row,) = _verdict_rows(sweep, key)
    assert row["evidence"]["identical_exits"] == IDENTICAL_EXIT_LIMIT
    assert row["failure_class"] == UNNAMED
    assert row["code"] == "x.code"
    assert row["status"] == "deferred"  # the platform's, reopened by a release change
    imported = from_history({**historical(), **row, "recipe": historical()["recipe"]})
    assert imported is not None
    assert imported.blame == PublishedBlame.PLATFORM


def test_a_different_unnamed_class_restarts_the_count(tmp_path):

    recipe = FakeRecipe("a", ("1" * 64,), content="a" * 64)
    sweep, _, _ = make_sweep(tmp_path, [recipe], [FakeModel("1" * 64)])
    sweep.refresh_catalog()
    key = next(iter(sweep.recipes))
    for i in range(IDENTICAL_EXIT_LIMIT * 2):
        sweep._record_failure(
            key, policy.classify("start", "", "boom", klass=f"{UNNAMED}-{i % 2}"), None
        )
    assert _verdict_rows(sweep, key) == []


# ----------------------------------------------------------------------------
# A load that carries several recipes waits or fails for one of them: only that one is blamed.


PREP = "profile.preparation_unavailable"


@pytest.fixture
def gateway():
    gateway = Gateway()
    yield gateway
    gateway.stop()


def _timeouts(seconds: float = 600.0) -> TimeoutPolicy:
    return TimeoutPolicy(
        first_start_seconds=seconds, floor_seconds=seconds, cap_seconds=seconds
    )


# A held admission's wait is the Controller's: its expiry records the content identity.
DIGEST = "1" * 64


def _trio(**held):
    return [
        FakeRecipe("bad", (DIGEST,), content="b" * 64, local="cached", **held),
        FakeRecipe("good1", (DIGEST,), content="c" * 64, local="cached"),
        FakeRecipe("good2", (DIGEST,), content="d" * 64, local="cached"),
    ]


def _make(tmp_path, gateway, recipes, **overrides):
    return make_sweep(
        tmp_path,
        recipes,
        [FakeModel("m1", local="cached")],
        gateway=gateway,
        timeouts=_timeouts(),
        **overrides,
    )


def _status(sweep, slug):
    return sweep.state.recipes[f"vonk-forge/{slug}"]


def _results(sweep):
    return [e["status"] for e in sweep.state.recipes.values()]


def _events(sweep):
    return " | ".join(str(e) for e in sweep.state.data.get("events", []))


def test_blockers_carry_the_identifiers_they_name() -> None:
    document = {
        "progress": {
            "blockers": [
                {
                    "code": PREP,
                    "detail": "x",
                    "severity": "error",
                    "assignment": {"alias": "dg", "node_id": "spk_1"},
                    "recipes": ["vonk-forge/dg-single"],
                }
            ]
        }
    }
    (blocker,) = policy.admission_blockers(document)
    assert {"dg", "spk_1", "vonk-forge/dg-single"} <= set(blocker["refs"])


def test_blamed_prefers_the_recipe_over_its_spark() -> None:
    lanes = {
        "vonk-forge/a": {
            "names": ["alias-a", "vonk-forge/a", "a"],
            "places": ["spk_1"],
        },
        "vonk-forge/b": {
            "names": ["alias-b", "vonk-forge/b", "b"],
            "places": ["spk_1"],
        },
    }
    by_alias = {"refs": ["alias-b", "spk_1"], "detail": ""}
    assert policy.blamed([by_alias], lanes) == {"vonk-forge/b"}
    by_node = {"refs": ["spk_1"], "detail": ""}
    assert policy.blamed([by_node], lanes) == {"vonk-forge/a", "vonk-forge/b"}
    in_text = {"refs": [], "detail": "image for vonk-forge/a is missing"}
    assert policy.blamed([in_text], lanes) == {"vonk-forge/a"}
    assert policy.blamed([{"refs": [], "detail": "nothing here"}], lanes) == set()


def _make_held(tmp_path, gateway, release, **held):
    return make_sweep(
        tmp_path,
        _trio(blocked=True, blocker_code=PREP, **held),
        [FakeModel(DIGEST, local="cached")],
        gateway=gateway,
        timeouts=_timeouts(),
        blocked_release_seconds=release,
    )


def test_a_hold_is_waited_for_and_every_recipe_then_passes(tmp_path, gateway) -> None:
    sweep, _, _ = _make_held(tmp_path, gateway, release=10**9, blocked_for=3000)
    sweep.run()
    assert _results(sweep) == ["passed", "passed", "passed"]
    assert not any(e.get("failure_class") for e in sweep.state.recipes.values())


def test_the_ready_recipes_are_released_early_and_pass(tmp_path, gateway) -> None:
    sweep, _, _ = _make_held(tmp_path, gateway, release=60, blocked_for=3000)
    sweep.run()
    # Independent applications let the healthy recipes finish before preparation
    # ends; the held recipe keeps its own attempt and later passes.
    assert _status(sweep, "good1")["status"] == "passed"
    assert _status(sweep, "good2")["status"] == "passed"
    bad = _status(sweep, "bad")
    assert bad["status"] == "passed"
    assert bad["attempts"] == 1
    assert all(
        _status(sweep, key)["finished_at"] < bad["finished_at"]
        for key in ("good1", "good2")
    )


def test_an_unnamed_hold_blames_nobody_and_everyone_waits(tmp_path, gateway) -> None:
    sweep, _, _ = _make_held(
        tmp_path, gateway, release=10**9, blocker_unnamed=True, blocked_for=3000
    )
    sweep.run()
    assert _results(sweep) == ["passed", "passed", "passed"]


def test_the_controllers_own_end_of_a_hold_names_the_recipe(tmp_path, gateway) -> None:
    sweep, _, _ = _make_held(
        tmp_path,
        gateway,
        release=10**9,
        blocked_for=3000,
        blocked_then="admission refused: does not fit",
    )
    sweep.run()
    assert _status(sweep, "bad")["status"] == "deferred"
    assert "admission refused" in _status(sweep, "bad")["error"]
    assert _status(sweep, "good1")["status"] == "passed"
    assert _status(sweep, "good2")["status"] == "passed"


def test_an_application_failure_names_the_failing_assignment(tmp_path, gateway) -> None:
    sweep, _, _ = _make(
        tmp_path,
        gateway,
        [
            FakeRecipe("bad", ("m1",), fail_load="boom", fail_phase="runtime-install"),
            FakeRecipe("good1", ("m1",), local="cached"),
            FakeRecipe("good2", ("m1",), local="cached"),
        ],
    )
    sweep.run()
    assert _status(sweep, "bad")["status"] == "deferred"
    assert _status(sweep, "good1")["status"] == "passed"
    assert _status(sweep, "good2")["status"] == "passed"


@pytest.mark.parametrize(
    ("summary", "expected_code"),
    [
        ("exit_code=2 oom_killed=false exit_cause=bad_arguments", Code.RUNTIME_EXIT),
        (
            (
                "exit_code=1 oom_killed=false exit_cause=python_exception "
                'exception="RuntimeError: engine adapter initialization failed"'
            ),
            Code.RUNTIME_EXIT,
        ),
        ("exit_code=127 exit_cause=missing_file", Code.RUNTIME_EXIT),
        ("exit_code=1 exit_cause=unsupported_gpu_arch", Code.RUNTIME_EXIT),
        ("exit_code=1 exit_cause=image_arch_mismatch", Code.RUNTIME_EXIT),
        ("exit_code=137 oom_killed=true exit_cause=oom_killed", Code.RUNTIME_OOM),
        (
            (
                "reason=workload.host_memory_exhausted exit_cause=host_memory_exhausted "
                "mem_available_bytes=1 memory_full_avg10=99 "
                "trigger=nvidia_allocation_failure sustained_ms=3000"
            ),
            Code.RUNTIME_OOM,
        ),
        (
            (
                "reason=workload.host_memory_exhausted exit_cause=host_memory_exhausted "
                "mem_available_bytes=1 memory_full_avg10=99 trigger=memory_stall"
            ),
            Code.RUNTIME_OOM,
        ),
    ],
)
def test_controller_exit_summary_blames_only_its_recipe(
    tmp_path, gateway, summary, expected_code
) -> None:
    sweep, fleet, _ = make_sweep(
        tmp_path,
        [
            FakeRecipe(
                "bad",
                ("a" * 64,),
                content="c" * 64,
                fail_load=f"runtime_process_exited: {summary}",
                fail_phase="start",
            ),
            FakeRecipe("good1", ("a" * 64,), content="d" * 64, local="cached"),
        ],
        [FakeModel("a" * 64, local="cached")],
        gateway=gateway,
    )
    original = fleet._app_doc

    def controller_reply(app):
        document = original(app)
        # The real switch adapter carries a reason, not a recipe failure code.
        for failure in document["progress"]["switch_adapter"]["assignment_failures"]:
            failure.pop("code", None)
        return document

    fleet._app_doc = controller_reply
    sweep.run()
    failed = _status(sweep, "bad")
    assert failed["status"] == RecipeStatus.FAILED
    assert failed["code"] == expected_code
    assert failed["attempts"] == 1
    assert summary in failed["error"]
    assert _status(sweep, "good1")["status"] == RecipeStatus.PASSED
    row = next(
        row for row in sweep.log.entries() if row.get("status") == RecipeStatus.FAILED
    )
    record = from_history(row)
    assert record is not None
    assert record.blame == QualificationBlame.RECIPE
    assert record.cause_code == expected_code


@pytest.mark.parametrize(
    ("phase", "code", "summary"),
    [
        ("start", "application.failed", "exit_code=1 exit_cause=unclassified"),
        ("start", "application.failed", "runtime_process_exited: exit_code=1"),
        ("start", "application.failed", "exit_code=1 exit_cause=future_unknown_cause"),
        ("start", "application.failed", "exit_code=139 exit_cause=crashed_by_signal"),
        ("start", "application.failed", "exit_code=1 exit_cause=start_refused"),
        (
            "start",
            "application.failed",
            "exit_cause=host_memory_exhausted trigger=sustained_full_psi",
        ),
        (
            "start",
            "application.failed",
            "exit_cause=host_memory_exhausted trigger=memavailable_exhausted",
        ),
        (
            "start",
            "application.failed",
            'exit_cause=unclassified exception="exit_cause=bad_arguments"',
        ),
        (
            "start",
            "application.failed",
            "exit_cause=unclassified exit_cause=bad_arguments",
        ),
        ("install", "application.failed", "exit_cause=python_exception"),
        ("review", "application.failed", "exit_cause=bad_arguments"),
        ("start", "controller.transport_timeout", "exit_cause=python_exception"),
        ("start", "storage.insufficient_capacity", "exit_cause=python_exception"),
        ("start", "runtime_unavailable", "exit_cause=python_exception"),
    ],
)
def test_exit_facts_do_not_blame_platform_failures_on_recipes(
    phase, code, summary
) -> None:
    failure = workload_exit.classify_application_failure(phase, code, summary)
    assert failure.code not in policy.RECIPE_FAILURE_CODES
    if code == "application.failed" and phase == "start":
        assert disposition(failure) == Disposition.OBSERVE


# The Controller's real reason shape (copied from a live sweep result): about 110 characters
# of prefix before the exit facts, longer than the text the signature normaliser keeps.
REAL_PREFIX = (
    "1 assignment(s) need reconciliation: run-switch phase operation failed: "
    "failed: the workload process exited: exit_code=1 oom_killed=false exit_cause="
)


def _exit(cause: str) -> str:
    return REAL_PREFIX + cause


UNCLASSIFIED = _exit("unclassified")


def _exit_sweep(tmp_path, gateway, fail_load=UNCLASSIFIED):
    recipe = FakeRecipe(
        "bad",
        ("a" * 64,),
        content="c" * 64,
        fail_load=fail_load,
        fail_phase="start",
    )
    sweep, fleet, clock = make_sweep(
        tmp_path,
        [recipe],
        [FakeModel("a" * 64, local="cached")],
        gateway=gateway,
    )
    return recipe, sweep, fleet, clock


def _observed(sweep):
    return [
        row
        for row in sweep.log.entries()
        if row.get("disposition") == Disposition.OBSERVE
    ]


def test_identical_unclassified_exit_recovers_without_verdict(
    tmp_path, gateway
) -> None:
    recipe, sweep, fleet, clock = _exit_sweep(tmp_path, gateway)

    def recover(_now):
        if _status(sweep, "bad").get("attempts", 0) >= 1:
            fleet.recipes[recipe.key].fail_load = None

    clock.hooks.append(recover)
    sweep.run()
    assert _status(sweep, "bad")["status"] == RecipeStatus.PASSED
    rows = _observed(sweep)
    assert len(rows) == 1
    assert all(row["code"] not in policy.RECIPE_FAILURE_CODES for row in rows)
    # Retry observations are not recipe verdicts or public hardware failures.
    assert all(from_history(row) is None for row in rows)


def test_three_identical_unclassified_exits_fail_with_evidence(
    tmp_path, gateway
) -> None:
    _, sweep, _, _ = _exit_sweep(tmp_path, gateway)
    sweep.run()
    failed = _status(sweep, "bad")
    assert failed["status"] == RecipeStatus.FAILED
    assert failed["attempts"] == 3
    assert failed["code"] == Code.RUNTIME_EXIT
    assert failed["evidence"]["identical_exits"] == 3
    assert "exit_cause=unclassified" in failed["evidence"]["detail"]
    assert len(_observed(sweep)) == 2


def test_different_exit_summary_restarts_the_count(tmp_path, gateway) -> None:
    recipe, sweep, fleet, clock = _exit_sweep(tmp_path, gateway)
    other = _exit("start_refused")

    def vary(_now):
        attempts = _status(sweep, "bad").get("attempts", 0)
        fleet.recipes[recipe.key].fail_load = {0: UNCLASSIFIED, 1: UNCLASSIFIED}.get(
            attempts, other if attempts == 2 else None
        )

    clock.hooks.append(vary)
    sweep.run()
    # Two identical exits, then a different one, then a pass: never three alike.
    assert _status(sweep, "bad")["status"] == RecipeStatus.PASSED
    assert _status(sweep, "bad")["exit_repeat"] is None


def test_three_different_exit_causes_behind_the_real_prefix_do_not_fail(
    tmp_path, gateway
) -> None:
    recipe, sweep, fleet, clock = _exit_sweep(tmp_path, gateway)
    causes = ("unclassified", "start_refused", "crashed_by_signal")

    def vary(_now):
        attempts = _status(sweep, "bad").get("attempts", 0)
        fleet.recipes[recipe.key].fail_load = (
            None if attempts >= 3 else _exit(causes[attempts])
        )

    clock.hooks.append(vary)
    sweep.run()
    assert _status(sweep, "bad")["status"] == RecipeStatus.PASSED


def test_retry_failed_after_the_verdict_gets_three_attempts_again(
    tmp_path, gateway
) -> None:
    recipe, sweep, _, _ = _exit_sweep(tmp_path, gateway)
    sweep.run()
    assert _status(sweep, "bad")["status"] == RecipeStatus.FAILED
    assert "exit_repeat" not in _status(sweep, "bad")
    sweep._requeue_failed(recipe.key, "operator: --retry-failed")
    assert _status(sweep, "bad")["attempts"] == 0
    sweep.run()
    again = _status(sweep, "bad")
    assert again["status"] == RecipeStatus.FAILED
    assert again["attempts"] == 3


def test_a_pass_after_a_failure_carries_no_failure_code(tmp_path, gateway) -> None:
    recipe, sweep, fleet, _ = _exit_sweep(tmp_path, gateway)
    sweep.run()
    assert _status(sweep, "bad")["status"] == RecipeStatus.FAILED
    entry = _status(sweep, "bad")
    entry.update(status="pending", attempts=0, diagnostics={"read": "failed"})
    fleet.recipes[recipe.key].fail_load = None
    sweep.run()
    assert _status(sweep, "bad")["status"] == RecipeStatus.PASSED
    row = next(
        row
        for row in reversed(sweep.log.entries())
        if row.get("recipe") == recipe.key and row.get("status") == RecipeStatus.PASSED
    )
    assert not set(FAILURE_FIELDS) & row.keys()


def test_the_count_survives_a_sweep_restart(tmp_path, gateway) -> None:
    _, sweep, _, clock = _exit_sweep(tmp_path, gateway)
    reloaded = []

    def restart(_now):
        if _status(sweep, "bad").get("attempts", 0) == 2 and not reloaded:
            reloaded.append(True)
            sweep.state.save()
            sweep.state = type(sweep.state).load(sweep.state.path, clock.now)

    clock.hooks.append(restart)
    sweep.run()
    assert reloaded
    assert _status(sweep, "bad")["status"] == RecipeStatus.FAILED
    assert _status(sweep, "bad")["attempts"] == 3


def test_identity_change_restarts_the_count(tmp_path, gateway) -> None:
    recipe, sweep, fleet, clock = _exit_sweep(tmp_path, gateway)
    changed = []

    def edit(_now):
        attempts = _status(sweep, "bad").get("attempts", 0)
        if attempts == 2 and not changed:
            changed.append(True)  # the recipe is edited while it still exits alike
            fleet.recipes[recipe.key].content = "d" * 64
        if attempts >= 4:
            fleet.recipes[recipe.key].fail_load = None

    clock.hooks.append(edit)
    sweep.run()
    # Two exits before the edit and two after it: never three alike on one identity.
    assert _status(sweep, "bad")["status"] == RecipeStatus.PASSED


@pytest.mark.parametrize(
    ("summary", "expected_code"),
    [
        ("exit_code=2 exit_cause=bad_arguments", Code.RUNTIME_EXIT),
        ("exit_code=1 exit_cause=python_exception", Code.RUNTIME_EXIT),
        (
            "exit_cause=host_memory_exhausted trigger=nvidia_allocation_failure",
            Code.RUNTIME_OOM,
        ),
        (
            "exit_cause=host_memory_exhausted trigger=memory_stall",
            Code.RUNTIME_OOM,
        ),
    ],
)
def test_real_assignment_failure_shape_uses_its_exit_reason(
    tmp_path, gateway, summary, expected_code
) -> None:
    recipe = FakeRecipe(
        "bad",
        ("a" * 64,),
        content="c" * 64,
        fail_load=f"the workload process exited: runtime_process_exited: {summary}",
        fail_phase="start",
    )
    sweep, fleet, _ = make_sweep(
        tmp_path,
        [recipe],
        [FakeModel("a" * 64, local="cached")],
        gateway=gateway,
    )
    original = fleet._app_doc

    def controller_reply(app):
        document = original(app)
        failures = document["progress"]["switch_adapter"]["assignment_failures"]
        # FleetProfileAssignmentFailure's exact projection: no code or alias.
        for failure in failures:
            reason = failure["reason"]
            failure.clear()
            failure.update(
                queue_index=0,
                assignment_id="00000000-0000-4000-8000-000000000001",
                operation_id="00000000-0000-4000-8000-000000000002",
                reason=reason,
                terminal=True,
            )
        return document

    fleet._app_doc = controller_reply
    sweep.run()
    failed = _status(sweep, "bad")
    assert failed["status"] == RecipeStatus.FAILED
    assert failed["code"] == expected_code
    assert failed["attempts"] == 1
    row = next(
        row for row in sweep.log.entries() if row.get("status") == RecipeStatus.FAILED
    )
    record = from_history(row)
    assert record is not None
    assert record.blame == QualificationBlame.RECIPE


# The Controller's FleetProfileAssignmentFailure, field for field
# (control/src/vonk_control/fleet_profile_contract/switch_state.py).
ASSIGNMENT_FAILURE_FIELDS = {
    "queue_index",
    "assignment_id",
    "operation_id",
    "reason",
    "terminal",
}


# FleetProfileApplicationView (fleet_profile_contract/review.py), field for field.
APPLICATION_VIEW_FIELDS = {
    "id",
    "request_key",
    "profile_id",
    "profile_digest",
    "plan_digest",
    "attempt",
    "retry_of_application_id",
    "superseded_by",
    "reason_code",
    "state",
    "current_step",
    "total_steps",
    "current_operation_id",
    "status_reason",
    "progress",
    "cancellation",
    "result",
    "projection_issue",
    "blockers",
    "wait",
    "next_attempt_at",
    "created_at",
    "updated_at",
}


# A real runtime exit: the Controller's reason carries the helper's exit facts and, like the
# real one, names no recipe or alias.
EXIT = "runtime_process_exited: exit_code=2 exit_cause=bad_arguments exception={}"


def _shared(tmp_path, gateway, bad, other):
    """Two lanes in one application: the whole-profile load adopted the first lane's load."""
    sweep, fleet, clock = make_sweep(
        tmp_path,
        [bad, other],
        [FakeModel("m1", local="cached"), FakeModel("m2", local="cached")],
        gateway=gateway,
        only=("bad",),
    )
    sweep.preflight()
    sweep.refresh_catalog()
    sweep._tick()
    clock.sleep(20)
    sweep._tick()
    sweep.cfg = replace(sweep.cfg, only=())
    sweep.refresh_catalog()
    clock.sleep(20)
    sweep._tick()
    keys = [bad.key, other.key]
    request = sweep.state.slots[keys[1]]["request_key"]
    assert sweep.state.data["loads"][request]["adopted_requests"]
    # What polling the whole-profile application does for every adopted lane.
    sweep._carry_loading_slots(request)
    assert len({sweep.state.slots[k]["request_key"] for k in keys}) == 1
    return sweep, fleet, clock


def _settle(sweep, clock):
    for _ in range(400):
        clock.sleep(20)
        sweep._tick()
        if all(
            e["status"] in (RecipeStatus.FAILED, RecipeStatus.PASSED)
            for e in sweep.state.recipes.values()
        ):
            return


def _recipes(first, second=None):
    """Two lanes; the second fails with its own reason, or runs on and passes."""
    return tuple(
        FakeRecipe(
            slug,
            (model,),
            local="cached",
            load_seconds=300,
            **({"fail_load": reason, "fail_phase": "start"} if reason else {}),
        )
        for slug, model, reason in (("bad", "m1", first), ("good", "m2", second))
    )


FIXTURE = FIXTURES / "sweep-verdicts"


def test_the_real_failed_application_resolves_each_failure_to_its_lane() -> None:
    """Application 11a29362 (2026-10-28): one assignment failure, one adopted lane's run effect."""
    document = json.loads((FIXTURE / "failed-adopted-lane.json").read_text())
    own, adopted = policy.assignment_failures(document)
    assert (own.alias, own.from_effect) == ("glm-5.3-flash-d3490", False)
    assert "exit_cause=oom_killed" in own.reason
    assert own.node_ids == ("spk_9a86fdbab116442ab6707bf4181a3c1c",)
    assert (adopted.alias, adopted.from_effect) == ("glm-5.3-flash", True)
    assert adopted.failure_code == "workload.host_memory_exhausted"
    assert "host_memory_exhausted" in adopted.reason
    assert adopted.node_ids == ("spk_2818d189042b4c77aefa7796f4befd23",)
    lanes = {
        "own": {"names": [own.alias], "places": list(own.node_ids)},
        "adopted": {"names": [adopted.alias], "places": list(adopted.node_ids)},
    }
    assert policy.blamed([f.as_state() for f in (own, adopted)], lanes) == {
        "own",
        "adopted",
    }
    assert policy.blamed([own.as_state()], lanes) == {"own"}


def test_the_fake_matches_the_real_documents_shape(tmp_path, gateway) -> None:
    real = json.loads((FIXTURE / "failed-adopted-lane.json").read_text())["progress"]
    sweep, fleet, clock = _shared(tmp_path, gateway, *_recipes(EXIT.format("fault1")))
    _settle(sweep, clock)
    app = next(a for a in fleet.apps.values() if a.get("failures"))
    application = fleet._app_doc(app)
    assert set(application) <= APPLICATION_VIEW_FIELDS
    fake = application["progress"]
    (real_failure,) = real["switch_adapter"]["assignment_failures"]
    failures = fake["switch_adapter"]["assignment_failures"]
    assert failures
    for failure in failures:
        assert set(failure) == set(real_failure) == ASSIGNMENT_FAILURE_FIELDS
    (real_owner, _) = real["intended_profile"]["assignments"]
    for owner in fake["intended_profile"]["assignments"]:
        assert set(owner) <= set(real_owner)
        assert set(owner["nodes"][0]) <= set(real_owner["nodes"][0])
    # Both directions: what the sweep reads from the real document exists in the fake's.
    for failure in policy.assignment_failures({"progress": fake}):
        assert failure.alias
        assert failure.node_ids


def test_each_failing_lane_of_a_shared_application_gets_its_own_verdict(
    tmp_path, gateway
) -> None:
    sweep, _, clock = _shared(
        tmp_path, gateway, *_recipes(EXIT.format("fault1"), EXIT.format("fault2"))
    )
    _settle(sweep, clock)
    for slug, fault in (("bad", "fault1"), ("good", "fault2")):
        entry = _status(sweep, slug)
        assert entry["status"] == RecipeStatus.FAILED
        assert entry["attempts"] == 1
        assert entry["code"] == Code.RUNTIME_EXIT
        assert f"exception={fault}" in entry["error"]


def test_an_adopted_lanes_own_failed_run_effect_is_its_own_result(
    tmp_path, gateway
) -> None:
    sweep, fleet, clock = _shared(
        tmp_path, gateway, *_recipes(EXIT.format("fault1"), EXIT.format("fault2"))
    )
    original = fleet._app_doc

    def controller_reply(app):
        document = original(app)
        progress = document["progress"]
        owners = {a["id"]: a for a in progress["intended_profile"]["assignments"]}
        failures = progress["switch_adapter"]["assignment_failures"]
        # The adopted lane failed under an earlier application: only its run effect says so.
        for failure in [f for f in failures if "fault2" in f["reason"]]:
            failures.remove(failure)
            owner = owners[failure["assignment_id"]]
            progress["effects"] = [
                {
                    "effect_id": "e1",
                    "application_id": "00000000-0000-4000-8000-0000000000aa",
                    "kind": "run",
                    "target_id": failure["assignment_id"],
                    "node_ids": [n["node_id"] for n in owner["nodes"]],
                    "state": "failed",
                    "progress": {"members": [{"error": failure["reason"]}]},
                    "result": {
                        "run_switch": {"failure_code": "workload.host_memory_exhausted"}
                    },
                }
            ]
        return document

    fleet._app_doc = controller_reply
    _settle(sweep, clock)
    entry = _status(sweep, "good")
    assert entry["status"] == RecipeStatus.FAILED
    assert entry["attempts"] == 1
    assert "exception=fault2" in entry["error"]
    assert _status(sweep, "bad")["attempts"] == 1


@pytest.mark.parametrize(
    ("cause", "expected_code"),
    [
        (WorkloadExitCause.BAD_ARGUMENTS, Code.RUNTIME_EXIT),
        (WorkloadExitCause.OOM_KILLED, Code.RUNTIME_OOM),
    ],
)
def test_assignment_reason_alone_supplies_the_lane_code(
    tmp_path, gateway, cause, expected_code
) -> None:
    bad, good = _recipes(f"runtime_process_exited: exit_cause={cause}")
    sweep, fleet, clock = _shared(tmp_path, gateway, bad, good)
    original = fleet._app_doc

    def controller_reply(app):
        # No aggregate cause: the only failure facts belong to the assignment.
        document = {
            key: value
            for key, value in original(app).items()
            if key in APPLICATION_VIEW_FIELDS
        }
        document["status_reason"] = None
        return document

    fleet._app_doc = controller_reply
    observed = []
    fail_slot = sweep._fail_slot

    def record_failure(key, failure, app):
        observed.append(dict(app))
        return fail_slot(key, failure, app)

    sweep._fail_slot = record_failure
    _settle(sweep, clock)
    assert observed
    assert _status(sweep, "bad")["code"] == expected_code
    assert _status(sweep, "good")["status"] == RecipeStatus.PASSED
    assert all("failure_code" not in app for app in observed)


# ----------------------------------------------------------------------------
# Failure handling: classes, retry, timeouts, evidence, clusters, model-level causes.


# Vendored verbatim from vonk-forge: control/tests/test_vonkctl_json_contract.py produces it from
# what `vonkctl --json fleet` prints.
RUN_EXITS_SOURCE = (
    "https://github.com/CarstVaartjes/vonk-forge/blob/7e3fd2729369965a889d8df8a1b5d6d2135958f9/"
    "schemas/vonkctl/vectors/fleet-run-exits-v1.json"
)


RUN_EXITS = FIXTURES / "fleet-run-exits-v1.json"


def _entry(sweep, slug: str) -> dict[str, Any]:
    return sweep.state.recipes[f"vonk-forge/{slug}"]


def test_failed_load_is_recorded_with_phase_class_and_evidence(
    tmp_path: Path, gateway: Gateway
) -> None:
    good = FakeRecipe("good", ("m1",))
    bad = FakeRecipe(
        "bad",
        ("m2",),
        fail_load="runtime_process_exited: exit_cause=bad_arguments exception=container exited with code 1: unsupported kernel",
        fail_phase="start",
    )
    sweep, fleet, _ = make_sweep(
        tmp_path, [good, bad], [FakeModel("m1"), FakeModel("m2")], gateway=gateway
    )
    sweep.run()
    assert _entry(sweep, "good")["status"] == "passed"  # the other lane is unaffected
    failed = _entry(sweep, "bad")
    assert failed["status"] == "failed"
    assert (failed["phase"], failed["failure_class"]) == ("start", "start")
    assert "unsupported kernel" in failed["error"]
    assert Path(failed["evidence_bundle"]).exists()  # `fleet evidence` was downloaded
    line = next(
        json.loads(x)
        for x in (tmp_path / "results.jsonl").read_text().splitlines()
        if '"failed"' in x
    )
    assert line["recipe"] == "vonk-forge/bad"
    assert line["phase"] == "start"
    assert line["evidence"]
    # A failed recipe is stopped and removed from the lane profile.
    assert fleet.profiles[90]["assignments"] == []


def test_transient_failure_recovers_beyond_the_old_attempt_limit(
    tmp_path: Path, gateway: Gateway
) -> None:
    flaky = FakeRecipe(
        "flaky",
        fail_load="runtime_process_exited: exit_cause=unclassified",
        fail_phase="start",
    )
    sweep, fleet, clock = make_sweep(
        tmp_path, [flaky], [FakeModel("m1")], gateway=gateway
    )

    def recover(_now):
        attempts = sweep.state.recipes.get(flaky.key, {}).get("attempts", 0)
        # Alike exits end in a verdict at three; these differ, so they keep being retried.
        causes = ("exit_cause=unclassified", "exit_cause=start_refused")
        fleet.recipes[flaky.key].fail_load = (
            "" if attempts >= 4 else f"runtime_process_exited: {causes[attempts % 2]}"
        )

    clock.hooks.append(recover)
    sweep.run()
    entry = _entry(sweep, "flaky")
    assert entry["status"] == "passed"
    assert entry["attempts"] >= 4


def test_non_transient_failure_is_not_retried(tmp_path: Path, gateway: Gateway) -> None:
    oom = FakeRecipe(
        "oom",
        fail_load="runtime_process_exited: exit_cause=oom_killed exception=CUDA error: out of memory",
        fail_phase="start",
    )
    sweep, _, _ = make_sweep(tmp_path, [oom], [FakeModel("m1")], gateway=gateway)
    sweep.run()
    assert _entry(sweep, "oom")["attempts"] == 1
    assert _entry(sweep, "oom")["failure_class"] == "oom"


def test_load_timeout_cancels_the_application(tmp_path: Path, gateway: Gateway) -> None:
    slow = FakeRecipe("slow", load_seconds=10**6)
    sweep, fleet, _ = make_sweep(
        tmp_path,
        [slow],
        [FakeModel("m1")],
        gateway=gateway,
        timeouts=TimeoutPolicy(first_start_seconds=300),
    )
    sweep.run()
    entry = _entry(sweep, "slow")
    assert (entry["status"], entry["phase"]) == ("deferred", "timeout")
    assert any(c[:2] == ("profile", "cancel") for p, c in fleet.calls if p == 90)


def test_smoke_failure_is_a_smoke_phase_failure(
    tmp_path: Path, gateway: Gateway
) -> None:
    gateway.broken.add("broken")
    sweep, _, _ = make_sweep(
        tmp_path, [FakeRecipe("broken")], [FakeModel("m1")], gateway=gateway
    )
    sweep.run()
    entry = _entry(sweep, "broken")
    assert (entry["status"], entry["phase"], entry["failure_class"]) == (
        "deferred",
        "smoke",
        "smoke-request",
    )


def test_an_expired_gateway_key_is_not_the_recipes_fault_and_heals_with_a_new_key(
    tmp_path: Path, gateway: Gateway
) -> None:

    key_file = tmp_path / "sweep.key"
    key_file.write_text("sk-expired\n")
    gateway.key = "sk-renewed"
    sweep, _, clock = make_sweep(
        tmp_path,
        [FakeRecipe("good", ("m1",))],
        [FakeModel("m1")],
        gateway=gateway,
        http=HttpConfig(key_file=key_file),
    )
    seen: list[str] = []

    def operator(_: float) -> None:
        # Once the gateway has refused the key, the recipe carries no verdict;
        # the operator then puts a renewed key in the file.
        if gateway.refused and not seen:
            seen.append(sweep.state.recipes["vonk-forge/good"]["status"])
            key_file.write_text("sk-renewed\n")

    clock.hooks.append(operator)
    sweep.run()

    assert gateway.refused
    assert seen
    assert seen[0] not in ("failed", "deferred")
    assert _entry(sweep, "good")["status"] == "passed"
    assert not sweep.state.data["infra"]


def test_recipes_needing_more_sparks_are_skipped_not_tested(
    tmp_path: Path, gateway: Gateway
) -> None:
    big = FakeRecipe("big", node_count=4)
    sweep, fleet, _ = make_sweep(
        tmp_path, [big, FakeRecipe("ok")], [FakeModel("m1")], gateway=gateway
    )
    sweep.run()
    assert _entry(sweep, "big")["status"] == "skipped"
    assert "needs 4 Sparks" in _entry(sweep, "big")["reason"]
    assert not any(
        "big" in " ".join(c) for _, c in fleet.calls if c[:2] == ("recipe", "download")
    )


def test_model_level_download_failure_still_tests_siblings_independently(
    tmp_path: Path, gateway: Gateway
) -> None:
    lead = FakeRecipe(
        "lead",
        ("m1",),
        fail_download="sha256 mismatch for model-00001.safetensors",
        fail_download_code="model.digest_mismatch",
    )
    sibling = FakeRecipe("sibling", ("m1",), engine="sglang")
    other = FakeRecipe("other", ("m2",))
    sweep, fleet, _ = make_sweep(
        tmp_path,
        [lead, sibling, other],
        [FakeModel("m1"), FakeModel("m2")],
        gateway=gateway,
    )
    sweep.run()
    assert _entry(sweep, "lead")["failure_class"] == "model-integrity"
    assert _entry(sweep, "sibling")["status"] == "passed"
    assert "inherited_from" not in _entry(sweep, "sibling")
    assert _entry(sweep, "other")["status"] == "passed"
    downloads = [c[2] for _, c in fleet.calls if c[:2] == ("recipe", "download")]
    assert "vonk-forge/sibling" in downloads


def test_build_policy_failure_does_not_condemn_siblings(
    tmp_path: Path, gateway: Gateway
) -> None:
    lead = FakeRecipe("lead", ("m1",), fail_download="policy")
    sibling = FakeRecipe("sibling", ("m1",), engine="sglang")
    sweep, _, _ = make_sweep(
        tmp_path, [lead, sibling], [FakeModel("m1")], gateway=gateway
    )
    sweep.run()
    assert _entry(sweep, "lead")["failure_class"] == "build-policy"
    assert _entry(sweep, "sibling")["status"] == "passed"


def test_same_root_cause_forms_one_cluster(tmp_path: Path, gateway: Gateway) -> None:
    recipes = [
        FakeRecipe(
            "a",
            ("m1",),
            fail_load="runtime_process_exited: exit_cause=bad_arguments exception=kernel image 123 not found for device 7",
            fail_phase="start",
        ),
        FakeRecipe(
            "b",
            ("m2",),
            fail_load="runtime_process_exited: exit_cause=bad_arguments exception=kernel image 456 not found for device 9",
            fail_phase="start",
        ),
        FakeRecipe(
            "c",
            ("m3",),
            fail_load="runtime_process_exited: exit_cause=bad_arguments exception=driver mismatch",
            fail_phase="start",
        ),
    ]
    sweep, _, _ = make_sweep(
        tmp_path,
        recipes,
        [FakeModel("m1"), FakeModel("m2"), FakeModel("m3")],
        gateway=gateway,
    )
    sweep.run()
    report = json.loads((tmp_path / "report.json").read_text())
    sizes = sorted(len(c["recipes"]) for c in report["failure_clusters"])
    assert sizes == [1, 2]


def test_a_bad_checkpoint_download_pushes_its_siblings_to_the_back_but_still_tests_them(
    tmp_path: Path, gateway: Gateway
) -> None:
    lead = FakeRecipe(
        "lead",
        ("m1",),
        fail_download="invalid model: corrupt safetensors header",
        fail_download_code="model.digest_mismatch",
    )
    sibling = FakeRecipe("sibling", ("m1",), engine="sglang")
    others = [FakeRecipe(f"other{i}", (f"m{i + 2}",)) for i in range(3)]
    sweep, fleet, _ = make_sweep(
        tmp_path,
        [lead, sibling, *others],
        [FakeModel(f"m{i + 1}") for i in range(4)],
        gateway=gateway,
        sparks=("spark-a",),
    )
    sweep.run()
    order = [c[2] for p, c in fleet.calls if p == 90 and c[:2] == ("profile", "add")]
    assert order[-1] == "vonk-forge/sibling"  # siblings last
    assert sweep.state.recipes["vonk-forge/lead"]["failure_class"] == "model-integrity"
    assert (
        sweep.state.recipes["vonk-forge/sibling"]["status"] == "passed"
    )  # still tested, not condemned


def test_a_transport_unknown_download_recovers_without_recipe_blame(
    tmp_path: Path, gateway: Gateway
) -> None:
    flaky = FakeRecipe(
        "flaky",
        fail_download="connection reset by peer",
        fail_download_code="controller.transport_timeout",
    )
    sweep, fleet, clock = make_sweep(
        tmp_path, [flaky], [FakeModel("m1")], gateway=gateway
    )

    def repair(now: float) -> None:
        if now >= 1_000_000 + 200:
            fleet.recipes[flaky.key].fail_download = None

    clock.hooks.append(repair)
    assert sweep.run() == 0
    entry = _entry(sweep, "flaky")
    assert entry["status"] == "passed"
    assert not sweep.state.data["model_failures"]
    assert not [
        json.loads(line)
        for line in (tmp_path / "results.jsonl").read_text().splitlines()
        if json.loads(line)["status"] == "failed"
    ]


def test_a_controller_that_stops_answering_costs_a_pass_not_the_sweep(
    tmp_path: Path, gateway: Gateway
) -> None:
    sweep, fleet, clock = make_sweep(
        tmp_path, [FakeRecipe("a")], [FakeModel("m1")], gateway=gateway
    )
    real = fleet.runner
    outage = {"until": clock.now() + 100}

    def runner(argv, timeout):
        if clock.now() < outage["until"] and "library" in argv:
            raise VonkctlTimeout(argv, None, "vonkctl timed out")
        return real(argv, timeout)

    sweep.vk.runner = runner
    assert sweep.run() == 0
    assert _entry(sweep, "a")["status"] == "passed"
    assert any(
        "library page failed" in e["message"] for e in sweep.state.data["events"]
    )


@pytest.mark.parametrize(
    "detail",
    ["CUDA error: out of memory", "sha256 mismatch for model-00001.safetensors"],
)
def test_generic_platform_fault_never_blames_recipe_or_siblings(
    tmp_path: Path, gateway: Gateway, detail: str
) -> None:
    lead = FakeRecipe("lead", fail_download=detail)
    sibling = FakeRecipe("sibling", engine="sglang")
    sweep, fleet, clock = make_sweep(
        tmp_path, [lead, sibling], [FakeModel("m1")], gateway=gateway
    )

    def bounded(_now: float) -> None:
        assert clock.sleeps < 200, (
            "platform fault must finish this pass without a terminal loop"
        )

    clock.hooks.append(bounded)
    assert sweep.run() == 0
    entry = _entry(sweep, "lead")
    assert entry["status"] == "deferred"
    assert entry["failure_class"] == "download"
    assert detail in entry["error"]
    assert _entry(sweep, "sibling")["status"] == "passed"
    assert not sweep.state.data["model_failures"]
    assert "vonk-forge/sibling" in [
        c[2] for _, c in fleet.calls if c[:2] == ("recipe", "download")
    ]


def _vector_exit(cause: str) -> dict[str, Any]:
    vector = json.loads(RUN_EXITS.read_text())
    return next(i for i in vector["nodes"][0]["run_exits"] if i.get("cause") == cause)


def test_a_workload_that_exits_during_its_smoke_is_the_recipes_runtime_exit(
    tmp_path: Path, gateway: Gateway
) -> None:
    """The engine dies of its own exception mid-smoke (sweep 6e6e2ebc): the gateway answers 500,
    and the agent's exit report reaches the fleet view only after that failure was judged."""
    gateway.broken.add("crash")
    sweep, fleet, clock = make_sweep(
        tmp_path, [FakeRecipe("crash")], [FakeModel("m1")], gateway=gateway
    )
    crashed = _vector_exit("python_exception")
    first_request: list[float] = []

    def agent_reports(now: float) -> None:
        if gateway.requests and not first_request:
            first_request.append(now)
        if first_request and now >= first_request[0] + 30 and not fleet.run_exits:
            for run in fleet.runs:
                for node in run["node_ids"]:
                    fleet.run_exits[node] = [{**crashed, "run_id": run["run_id"]}]

    clock.hooks.append(agent_reports)
    sweep.run()
    entry = _entry(sweep, "crash")
    assert (entry["status"], entry["code"]) == (
        "failed",
        QualificationCauseCode.RUNTIME_EXIT,
    )
    assert entry["evidence"]["exit_cause"] == "python_exception"
    assert entry["evidence"]["failure_class"] == "smoke-request"


def test_an_engine_killed_mid_stream_is_the_recipes_oom_not_an_assertion(
    tmp_path: Path, gateway: Gateway
) -> None:
    """The gateway answers the stream with an error event; the agent reports the OOM kill
    about 10 s later: the engine's own exit decides, not a smoke assertion."""
    gateway.stream_errors.add("crash")
    sweep, fleet, clock = make_sweep(
        tmp_path, [FakeRecipe("crash")], [FakeModel("m1")], gateway=gateway
    )
    killed = {**_vector_exit("python_exception"), "cause": "oom_killed"}
    streamed: list[float] = []

    def agent_reports(now: float) -> None:
        if not streamed and any(body.get("stream") for body in gateway.bodies):
            streamed.append(now)
        if streamed and now >= streamed[0] + 10 and not fleet.run_exits:
            for run in fleet.runs:
                for node in run["node_ids"]:
                    fleet.run_exits[node] = [{**killed, "run_id": run["run_id"]}]

    clock.hooks.append(agent_reports)
    sweep.run()
    entry = _entry(sweep, "crash")
    assert (entry["status"], entry["code"]) == (
        RecipeStatus.FAILED,
        QualificationCauseCode.RUNTIME_OOM,
    )
    assert entry["evidence"]["failure_class"] == verdict.SMOKE_ASSERTION
    assert entry["evidence"]["assertion"] == verdict.ENGINE_ERROR


def test_an_exit_the_run_recovered_from_before_serving_is_not_its_smokes(
    tmp_path: Path, gateway: Gateway
) -> None:
    """A rank crashed during the load and was recovered under the same run id: a later 5xx
    from the live workload keeps its class."""
    gateway.broken.add("crash")
    sweep, fleet, clock = make_sweep(
        tmp_path, [FakeRecipe("crash")], [FakeModel("m1")], gateway=gateway
    )
    crashed = _vector_exit("python_exception")

    def crashed_during_load(_now: float) -> None:
        for run in fleet.runs:
            for node in run["node_ids"]:
                fleet.run_exits.setdefault(node, [{**crashed, "run_id": run["run_id"]}])

    clock.hooks.append(crashed_during_load)
    sweep.run()
    entry = _entry(sweep, "crash")
    assert (entry["status"], entry["failure_class"]) == ("deferred", "smoke-request")


def test_a_rank_killed_from_outside_decides_over_another_ranks_engine_exit() -> None:
    """The memory guard killed one rank; the other then died of its own exception."""
    guard = RunExit.model_validate(_vector_exit("host_memory_exhausted"))
    engine = RunExit.model_validate(_vector_exit("python_exception"))
    assert guard.trigger == "swap_nearly_full_and_filling"
    assert guard.killed_from_outside
    request = policy.classify("smoke", "", "HTTP 500", "smoke-request")
    failure = workload_exit.smoke_exit_failure(request, [engine, guard])
    assert failure is not None
    assert failure.klass == SweepFailureClass.PLATFORM_EXIT


def test_an_engine_error_event_takes_the_runs_recorded_exit() -> None:
    """The engine was OOM-killed mid-stream: the gateway's error event is no assertion."""
    killed = RunExit.model_validate(
        {**_vector_exit("python_exception"), "cause": "oom_killed"}
    )
    event = policy.classify(
        "smoke",
        "case.stream",
        "the stream ended with an engine error event",
        verdict.SMOKE_ASSERTION,
        {"case": "stream", "assertion": verdict.ENGINE_ERROR},
    )
    failure = workload_exit.smoke_exit_failure(event, [killed])
    assert failure is not None
    assert failure.code == Code.RUNTIME_OOM
    wrong = policy.classify(
        "smoke",
        "case.chat",
        "no",
        verdict.SMOKE_ASSERTION,
        {"assertion": "path.equals"},
    )
    assert workload_exit.smoke_exit_failure(wrong, [killed]) is None


def test_a_memory_stall_run_exit_validates_and_is_the_recipes_oom() -> None:
    stalled = RunExit.model_validate(
        {
            **_vector_exit("host_memory_exhausted"),
            "trigger": "memory_stall",
        }
    )
    assert stalled.trigger == WorkloadMemoryTrigger.MEMORY_STALL
    assert workload_exit.recipe_code(stalled.facts) == Code.RUNTIME_OOM


FRAGMENTED = {"code": MEMORY_FRAGMENTED_WARNING, "detail": "x", "severity": "warning"}


def _fragment(fleet: Any) -> None:
    for node, _name in fleet.sparks:
        fleet.warnings[node] = [FRAGMENTED]


def _crashing(summary: str) -> FakeRecipe:
    return FakeRecipe(
        "bad",
        ("a" * 64,),
        fail_load=f"runtime_process_exited: {summary}",
        fail_phase="start",
    )


_VERDICT = ("status", "phase", "failure_class", "code")
#: A cause (with a guard trigger where the memory guard names one) and the runs it takes on a
#: Spark without the warning, and on one with it.
_ENDS = [
    ("python_exception", 1, IDENTICAL_EXIT_LIMIT),
    ("host_memory_exhausted trigger=memory_stall", 1, IDENTICAL_EXIT_LIMIT),
    (
        "host_memory_exhausted trigger=memavailable_exhausted",
        IDENTICAL_EXIT_LIMIT,
        IDENTICAL_EXIT_LIMIT,
    ),
    ("unclassified", IDENTICAL_EXIT_LIMIT, IDENTICAL_EXIT_LIMIT),
    ("crashed_by_signal", IDENTICAL_EXIT_LIMIT, IDENTICAL_EXIT_LIMIT),
    ("start_refused", IDENTICAL_EXIT_LIMIT, IDENTICAL_EXIT_LIMIT),
    ("oom_killed", 1, 1),
    *((cause, 1, 1) for cause in sorted(workload_exit.DETERMINISTIC_EXIT_CAUSES)),
]


def test_every_exit_cause_has_a_fragmentation_case() -> None:
    assert {cause.split()[0] for cause, *_ in _ENDS} == set(WorkloadExitCause)


@pytest.mark.parametrize(("cause", "clean", "fragmented"), _ENDS)
def test_fragmented_memory_repeats_an_exit_it_can_cause_and_never_changes_its_verdict(
    tmp_path, gateway, cause, clean, fragmented
) -> None:
    blamed: list[set[str]] = []  # the models each verdict counts against

    def ended(name: str, warned: bool) -> tuple[dict[str, Any], int]:
        sweep, fleet, _ = make_sweep(
            tmp_path / name,
            [_crashing(f"exit_code=1 exit_cause={cause}")],
            [FakeModel("a" * 64, local="cached")],
            gateway=gateway,
        )
        if warned:
            _fragment(fleet)
        sweep.run()
        runs = _entry(sweep, "bad")["attempts"]
        sweep.run()  # a verdict: nothing waits for the host, nothing is loaded again
        assert _entry(sweep, "bad")["attempts"] == runs
        blamed.append(set(sweep.state.data["model_failures"]))
        return _entry(sweep, "bad"), runs

    expected, clean_runs = ended("clean", False)
    entry, runs = ended("fragmented", True)
    assert (clean_runs, runs) == (clean, fragmented)
    assert {k: entry[k] for k in _VERDICT} == {k: expected[k] for k in _VERDICT}
    assert entry["status"] == RecipeStatus.FAILED
    assert entry["evidence"]["exit_cause"] == cause.split()[0]
    assert blamed[0] == blamed[1]
    could_cause = cause not in {
        *workload_exit.DETERMINISTIC_EXIT_CAUSES,
        WorkloadExitCause.OOM_KILLED,
    }
    assert bool(entry["evidence"].get(verdict.MEMORY_FRAGMENTED)) == could_cause


def test_a_run_repeated_beside_fragmented_memory_waits_behind_untried_work(
    tmp_path,
) -> None:
    sweep, _, _ = make_sweep(
        tmp_path,
        [FakeRecipe(n, ("a" * 64,), local="cached") for n in ("tried", "untried")],
        [FakeModel("a" * 64, local="cached")],
    )
    sweep.preflight()
    sweep.refresh_catalog()
    sweep.cached_models = sweep._cached_models()
    tried, untried = (sweep.recipes[f"vonk-forge/{n}"] for n in ("tried", "untried"))
    sweep.queue = [tried.key, untried.key]
    assert [r.key for r in sweep.ready_candidates()] == [tried.key, untried.key]
    failure = policy.classify(
        "smoke",
        "job.failed",
        "x",
        klass=verdict.JOB_FAILED,
        evidence={verdict.MEMORY_FRAGMENTED: True},
    )
    assert disposition(failure) is Disposition.OBSERVE
    sweep._bound_identical_exit(sweep.state.entry(tried.key), failure, tried)
    assert [r.key for r in sweep.ready_candidates()] == [untried.key, tried.key]
    sweep.recipes[tried.key] = replace(tried, content_sha256="e" * 64)  # fixed
    assert [r.key for r in sweep.ready_candidates()] == [tried.key, untried.key]


def test_a_smoke_exit_beside_fragmented_memory_is_the_recipes_once_it_repeats(
    tmp_path: Path, gateway: Gateway
) -> None:
    gateway.broken.add("crash")
    sweep, fleet, clock = make_sweep(
        tmp_path, [FakeRecipe("crash")], [FakeModel("m1")], gateway=gateway
    )
    _fragment(fleet)
    crashed = _vector_exit("python_exception")
    asked: dict[str, int] = {}

    def agent_reports(_now: float) -> None:
        for run in fleet.runs:
            before = asked.setdefault(run["run_id"], len(gateway.requests))
            if len(gateway.requests) > before:  # it crashed on this run's request
                for node in run["node_ids"]:
                    fleet.run_exits[node] = [{**crashed, "run_id": run["run_id"]}]

    clock.hooks.append(agent_reports)
    sweep.run()
    entry = _entry(sweep, "crash")
    assert (entry["status"], entry["code"]) == (
        RecipeStatus.FAILED,
        QualificationCauseCode.RUNTIME_EXIT,
    )
    assert entry["attempts"] == IDENTICAL_EXIT_LIMIT
    # The class the request first failed with stays in the evidence.
    assert entry["evidence"]["failure_class"] == "smoke-request"
    assert entry["evidence"]["exit_cause"] == WorkloadExitCause.PYTHON_EXCEPTION


def test_a_job_that_fails_beside_fragmented_memory_is_the_recipes_once_it_repeats(
    tmp_path: Path,
) -> None:
    job = FakeRecipe("ocr", adapter="artifact-job")
    sweep, fleet, _ = make_sweep(tmp_path, [job], [FakeModel("m1")])
    _fragment(fleet)
    real = fleet._recipe_job
    submitted = []

    def fail_on_submit(a: list[str]) -> tuple[int, Any]:
        code, job_doc = real(a)
        if a[0] == "submit":
            submitted.append(a)
            job_doc.update(state="failed", status_reason="exit", output_files=[])
        return code, job_doc

    fleet._recipe_job = fail_on_submit
    sweep.run()
    entry = sweep.state.recipes[job.key]
    assert (entry["status"], entry["failure_class"]) == (
        RecipeStatus.FAILED,
        verdict.JOB_FAILED,
    )
    assert len(submitted) == IDENTICAL_EXIT_LIMIT


def test_a_repeat_on_a_spark_without_the_warning_is_its_verdict(
    tmp_path, gateway
) -> None:
    sweep, fleet, clock = make_sweep(
        tmp_path,
        [_crashing("exit_code=1 exit_cause=python_exception")],
        [FakeModel("a" * 64, local="cached")],
        gateway=gateway,
    )
    _fragment(fleet)

    def heal(_now: float) -> None:
        if _entry(sweep, "bad").get("exit_repeat"):
            fleet.warnings.clear()

    clock.hooks.append(heal)
    sweep.run()
    entry = _entry(sweep, "bad")
    assert (entry["status"], entry["attempts"]) == (RecipeStatus.FAILED, 2)
    assert "exit_repeat" not in entry  # a retest counts from the start


def test_a_saved_deferral_that_names_the_host_is_loaded_again(
    tmp_path, gateway
) -> None:
    sweep, fleet, _ = make_sweep(
        tmp_path,
        [FakeRecipe("held", ("a" * 64,))],
        [FakeModel("a" * 64, local="cached")],
        gateway=gateway,
    )
    _fragment(fleet)  # the host has not healed and no release changed
    sweep.state.recipes["vonk-forge/held"] = {
        "status": "deferred",
        "phase": "start",
        "failure_class": "host-fault",
        "code": "memory_fragmented",
        "release": fleet.release_sha,
        "evidence": {"exit_cause": "python_exception", "identical_exits": 3},
    }
    sweep.run()
    assert _entry(sweep, "held")["status"] == RecipeStatus.PASSED


def test_run_exits_read_as_typed_facts_and_an_unknown_cause_as_none() -> None:
    fleet = parse_fleet(json.loads(RUN_EXITS.read_text()), 0)
    assert [(item.cause, item.killed_from_outside) for item in fleet.exits] == [
        (WorkloadExitCause.PYTHON_EXCEPTION, False),
        (WorkloadExitCause.HOST_MEMORY_EXHAUSTED, True),
    ]


def test_a_failed_attempt_row_carries_no_timings_from_an_earlier_pass(
    tmp_path: Path, gateway: Gateway
) -> None:
    bad = FakeRecipe(
        "bad", fail_load="boom: exit_cause=bad_arguments", fail_phase="start"
    )
    sweep, _, _ = make_sweep(tmp_path, [bad], [FakeModel("m1")], gateway=gateway)
    sweep.state.entry(bad.key).update(timings={"load_s": 2647.5, "total_s": 3210.4})
    sweep.run()
    rows = [
        json.loads(x) for x in (tmp_path / "results.jsonl").read_text().splitlines()
    ]
    failed = [
        row
        for row in rows
        if row.get("recipe") == bad.key and row["status"] == "failed"
    ]
    assert failed
    assert all("timings" not in row for row in failed)


# ----------------------------------------------------------------------------
# Every recorded failure carries its evidence; the sweep survives its tool vanishing.


class _Bad:
    def __init__(self, status: int, body: bytes) -> None:
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:
                return

            def _go(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                self.rfile.read(length)
                self.send_response(outer.status)
                self.send_header("Content-Length", str(len(outer.body)))
                self.end_headers()
                self.wfile.write(outer.body)

            do_GET = do_POST = _go  # noqa: N815 - http.server dispatches on the do_<METHOD> names

        self.status, self.body = status, body
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    @property
    def base(self) -> str:
        return f"http://127.0.0.1:{self.server.server_address[1]}/x"


def test_http_400_keeps_case_status_and_a_redacted_bounded_body(tmp_path: Path) -> None:
    key = tmp_path / "key"
    key.write_text("s3cr3t-key-value\n")
    body = (
        b'{"error":"bad request, Authorization: Bearer abc.def-123 key s3cr3t-key-value "}'
        + b" " * 5000
    )
    server = _Bad(400, body)
    try:
        result = smoke_service(
            _recipe(),
            Definitions.load(),
            server.base,
            "x",
            HttpConfig(key_file=key),
        )
    finally:
        server.server.shutdown()
    failure = result.failure
    assert failure is not None
    assert failure.evidence["case"] == "stream"
    assert failure.evidence["http_status"] == 400
    text = failure.evidence["body"]
    assert "bad request" in text
    assert len(text) <= 2048
    assert "abc.def-123" not in text
    assert "s3cr3t-key-value" not in text
    assert "HTTP 400" in failure.describe()
    assert "case=stream" in failure.describe()


def test_assertion_failure_keeps_the_offending_value() -> None:
    failure = _assertion_failure(
        AssertionFailed("path.equals failed", "wrong", "path.equals"), "A391"
    )
    assert failure.evidence["case"] == "A391"
    assert failure.evidence["value"] == "wrong"


def test_redaction() -> None:
    assert "tok" not in redact(
        '{"api_key": "tok123", "x": 1} Bearer tok456 sk-abcdefgh12'
    )
    assert "keep" in redact("keep", ["", "zzz"])


def test_every_classified_failure_has_evidence() -> None:
    failures = [
        classify("download", "", ""),
        classify("review", "review.blocked", "not allowed"),
        classify("start", "application.failed", "container exited"),
        classify("readiness", "endpoint", "x"),
        classify("smoke", "smoke.crash", "ValueError()"),
        classify("timeout"),
        classify("install", "copy.stalled", "no progress", "copy-stalled"),
        _transport_failure(OSError("refused"), "M0"),
        _transport_failure(
            urllib.error.HTTPError(
                "http://x", 503, "unavailable", Message(), io.BytesIO(b"busy")
            ),
            "M0",
        ),
        _assertion_failure(AssertionFailed("nope"), "T_REPORT"),
    ]
    for failure in failures:
        assert failure.evidence, failure
        assert {"phase", "code", "detail"} <= set(failure.evidence)


def test_failed_load_row_carries_operation_and_reason(
    tmp_path: Path, gateway: Gateway
) -> None:
    bad = FakeRecipe(
        "bad",
        ("m2",),
        fail_load="runtime_process_exited: exit_cause=bad_arguments exception=container exited with code 1",
        fail_phase="start",
    )
    sweep, _, _ = make_sweep(tmp_path, [bad], [FakeModel("m2")], gateway=gateway)
    sweep.run()
    row = sweep.state.recipes["vonk-forge/bad"]
    proof = policy.evidence_of(row)
    assert row["status"] == "failed"
    assert proof["operation_id"]
    assert "fleet evidence" in proof["evidence_command"]
    assert "container exited" in json.dumps(proof)
    status = (tmp_path / "status.md").read_text()
    assert "evidence:" in status
    assert "operation_id=" in status


def test_a_failed_smoke_row_and_status_carry_the_evidence(
    tmp_path: Path, gateway: Gateway
) -> None:
    r = FakeRecipe("r")
    sweep, _, _ = make_sweep(tmp_path, [r], [FakeModel("m1")], gateway=gateway)
    gateway.broken.add(r.alias or "")
    sweep.run()
    row = sweep.state.recipes["vonk-forge/r"]
    if row["status"] == "failed":
        assert policy.evidence_of(row).get("case")


# -- the tool binary vanishing -----------------------------------------------------------------
def test_a_missing_vonkctl_is_infrastructure_not_a_crash() -> None:
    def missing(argv, timeout):
        raise FileNotFoundError(2, "No such file or directory", "vonkctl")

    reply = Vonkctl("vonkctl", runner=missing).run("fleet", "show")
    assert reply.document is None
    assert "FileNotFoundError" in reply.error_text

    assert reply_disposition(reply) is Disposition.WAIT


def test_the_sweep_waits_out_a_missing_binary_at_start_and_mid_run(
    tmp_path: Path, gateway: Gateway
) -> None:
    sweep, fleet, _ = make_sweep(
        tmp_path, [FakeRecipe("good")], [FakeModel("m1")], gateway=gateway
    )
    real = fleet.runner
    state = {"calls": 0}

    def flaky(argv, timeout):
        state["calls"] += 1
        # gone for the first calls (startup), and again around call 60 (mid-run)
        if state["calls"] <= 6 or 60 <= state["calls"] < 80:
            raise FileNotFoundError(2, "No such file or directory: 'vonkctl'")
        return real(argv, timeout)

    sweep.vk.runner = flaky
    assert sweep.run() == 0
    assert sweep.state.recipes["vonk-forge/good"]["status"] == "passed"
    assert state["calls"] > 80


@pytest.mark.swallowed_pass_error
def test_an_unexpected_exception_in_a_pass_is_an_infra_event_and_the_loop_continues(
    tmp_path: Path, gateway: Gateway, monkeypatch: pytest.MonkeyPatch
) -> None:
    swallowed = record_swallowed_pass_errors(monkeypatch)
    sweep, _, _ = make_sweep(
        tmp_path, [FakeRecipe("good")], [FakeModel("m1")], gateway=gateway
    )
    real = sweep._tick
    boom = {"n": 0}

    def tick() -> None:
        boom["n"] += 1
        if boom["n"] <= 2:
            raise KeyError("surprise")
        real()

    sweep._tick = tick
    assert sweep.run() == 0
    assert sweep.state.recipes["vonk-forge/good"]["status"] == "passed"
    # The harness sees both swallowed errors (and fails any unmarked test on them).
    assert [type(error) for error in swallowed] == [KeyError, KeyError]


@pytest.mark.swallowed_pass_error
def test_an_unexpected_exception_outside_the_pass_does_not_end_the_loop(
    tmp_path: Path, gateway: Gateway, monkeypatch: pytest.MonkeyPatch
) -> None:
    swallowed = record_swallowed_pass_errors(monkeypatch)
    sweep, _, _ = make_sweep(
        tmp_path, [FakeRecipe("good")], [FakeModel("m1")], gateway=gateway
    )
    real = sweep.done
    boom = {"n": 0}

    def done() -> bool:
        boom["n"] += 1
        if boom["n"] <= 2:
            raise RuntimeError("surprise")
        return real()

    sweep.done = done
    assert sweep.run() == 0
    assert sweep.state.recipes["vonk-forge/good"]["status"] == "passed"
    assert [type(error) for error in swallowed] == [RuntimeError, RuntimeError]


def test_an_interrupt_still_ends_the_loop(tmp_path: Path, gateway: Gateway) -> None:
    sweep, _, _ = make_sweep(
        tmp_path, [FakeRecipe("good")], [FakeModel("m1")], gateway=gateway
    )

    def tick() -> None:
        raise KeyboardInterrupt

    sweep._tick = tick
    assert sweep.run() == 130


# ----------------------------------------------------------------------------
# Progress redraws must not hide the exception in durable job evidence.


def test_error_before_thousands_of_tqdm_redraws_is_retained() -> None:
    error = "TRELLIS.2 produced an invalid GLB artifact: bad embedded image"
    progress = "\r\x1b[AGathering results from xatlas: 100%|████| 75649/75649 [00:00<00:00, 126434it/s]"
    assert _tail(error + "\n" + progress * 1000) == error


def test_error_after_concatenated_progress_keeps_only_diagnostics() -> None:
    progress = "Gathering results from xatlas: 100%|████| 75649/75649 [00:00<00:00, 126434it/s]"
    assert _tail(progress * 5 + "\nValueError: bad image") == "ValueError: bad image"


def test_non_progress_percentages_and_utf8_limit_are_preserved() -> None:
    assert _tail("ValueError: 100% of model inputs are invalid") == (
        "ValueError: 100% of model inputs are invalid"
    )
    assert len(_tail("é" * 2000, limit=31).encode("utf-8")) <= 31
    assert _tail("\rdecode: 100%|████| 2/2 [00:00<00:00, 10it/s]")


def test_a_stale_evidence_diagnostic_does_not_reach_a_later_attempts_row(
    tmp_path: Path,
) -> None:
    recipe = FakeRecipe("a", ("1" * 64,), content="a" * 64)
    sweep, _, _ = make_sweep(tmp_path, [recipe], [FakeModel("1" * 64)])
    sweep.refresh_catalog()
    key = next(iter(sweep.recipes))
    sweep.state.recipes[key]["diagnostics"] = [{"code": "sweep.evidence_unavailable"}]
    failure = policy.classify("start", "x.code", "boom")
    sweep._record_failure(key, failure, None)
    (row,) = _verdict_rows(sweep, key)
    assert "diagnostics" not in row

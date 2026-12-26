"""The smoke harness: audio, voices, sampling, strict JSON, budgets, crashes and quality notes."""

from __future__ import annotations

import email
import email.message
import io
import json
import shutil
import threading
import urllib
import urllib.error
import wave
from collections.abc import Iterator
from concurrent.futures import Future, wait
from email import message_from_bytes
from email.policy import HTTP
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from repo_root import ROOT
from sweep_fakes import (
    GB,
    FakeModel,
    FakeRecipe,
    Gateway,
    make_definitions,
    make_sweep,
    production_service_cases,
)
from test_sweep_vonkctl_smoke import _ALWAYS_ON, _SWITCH, _facts

from recipe_tooling.qualification.case_assertions import invalid_case_assertions
from recipe_tooling.qualification.documents import recipe, recipe_api
from spark_sweep import (
    memory,
    policy,
    recovery,
    run,
    smoke,
    sweep_smoke,
    sweep_support,
    verdict,
)
from spark_sweep.definitions import CaseRenderError, Definitions
from spark_sweep.fanout import DaemonExecutor
from spark_sweep.issues import file_issues
from spark_sweep.memory import OS_FLOOR_BYTES
from spark_sweep.qualification import HistoricalQualityCheck, history_evidence
from spark_sweep.qualification import quality_notes as published_notes
from spark_sweep.report import build_report, build_status, quality_notes
from spark_sweep.smoke import STRUCTURED_OUTPUT_CASE, SmokeResult
from spark_sweep.smoke_job import job_budget_seconds
from spark_sweep.vonkctl import Reply
from vonk_forge_contracts.api import ApiTokenValue
from vonk_forge_contracts.qualification_status import QualificationQualityNote

# ----------------------------------------------------------------------------
# What a recorded smoke failure is compared with (``Definitions.smoke_digest``).


def test_the_smoke_digest_follows_the_cases_job_and_api_facts_a_recipe_is_tested_by() -> (
    None
):
    chat, ocr = FakeRecipe("chat"), FakeRecipe("ocr", adapter="artifact-job")

    def digests(
        change: Any = lambda document: None, api: Any = None
    ) -> tuple[str, str]:
        definitions = make_definitions([chat, ocr])
        change(definitions.document)
        if api is not None:
            definitions._recipe_apis = {"chat": api, "ocr": api}
        return definitions.smoke_digest(chat.key), definitions.smoke_digest(ocr.key)

    before = digests()
    assert digests() == before
    # A case it does not select, and a job case the sweep never runs, are not its smoke.
    assert digests(lambda d: d["service_case_templates"].pop("MIS_A391")) == before
    assert digests(lambda d: d["recipes"][ocr.key].update(cases=[{}])) == before
    case = digests(lambda d: d["service_case_templates"]["A391"].update(x=1))
    assert (case[0] != before[0], case[1] == before[1]) == (True, True)
    fixture = digests(lambda d: d["fixtures"]["service-digit7-png"].update(sha256="0"))
    assert (fixture[0] == before[0], fixture[1] != before[1]) == (True, True)
    facts = digests(api=recipe_api("agents-a1-nvfp4-r0b0tlab-vllm-single", ROOT))
    assert (facts[0] != before[0], facts[1] == before[1]) == (True, True)


# ----------------------------------------------------------------------------
# A smoking job lane shows the budget its smoke enforces, and only its own wait.
#
# Recorded on the hardware sweep (2026-10-16): Step1X job lanes showed the 20-minute
# load window as their limit while the job smoke followed its job for the job's
# ``timeout_seconds`` plus the grace, and kept showing the load's last wait
# ("controller retry") for the whole smoke.


class _Following:
    """An executor whose job smokes are still following their jobs."""

    def submit(self, *_args, **_kwargs) -> Future[Any]:
        return Future()


def test_a_smoking_job_lane_shows_its_smokes_own_budget_and_wait(
    tmp_path: Path,
) -> None:
    job = FakeRecipe("ocr", adapter="artifact-job")
    sweep, _fleet, clock = make_sweep(tmp_path, [job], [FakeModel("m1")])
    sweep.executor = _Following()
    sweep.refresh_catalog()
    for _ in range(200):
        sweep.tick()
        slot = sweep.state.slots.get(job.key)
        if slot is not None and slot["phase"] == "smoking":
            break
        if slot is not None:
            # The load's last observation was a wait on the Controller's retry.
            slot.setdefault("watch", {})["waiting_on"] = "controller retry"
        clock.sleep(sweep.cfg.poll_seconds)
    else:
        raise AssertionError("the job lane never reached its smoke")

    clock.sleep(120)
    (lane,) = [
        item
        for items in build_status(sweep)["lanes"].values()
        for item in items
        if item["recipe"] == job.key
    ]
    budget = job_budget_seconds(sweep.defs.artifact(job.key))
    assert lane["phase"] == "smoking"
    assert lane["limit_s"] == round(budget)
    assert lane["elapsed_s"] == 120
    assert lane["waiting_on"] is None


# ----------------------------------------------------------------------------
# A crash of the sweep's own smoke code is a tool fault: evidence kept, no attempt spent.
#
# The live sweep lost a recipe to ``smoke.crash: FileNotFoundError(2, ...)``: its source
# tree lost ``qualification/fixtures`` after it started, the diffusiongemma V_RED case read
# its image fixture lazily, and the row kept only ``repr(error)`` and spent the attempt.


DIFFUSIONGEMMA = "vonk-forge/diffusiongemma-26b-nvfp4-r0b0tlab-vllm-single"


QUALIFICATION = ROOT / "qualification"


@pytest.fixture
def gateway():
    gateway = Gateway()
    yield gateway
    gateway.stop()


def _rows(tmp_path: Path) -> list[dict[str, Any]]:
    if not (tmp_path / "results.jsonl").exists():
        return []
    return [
        json.loads(line)
        for line in (tmp_path / "results.jsonl").read_text().splitlines()
    ]


def _read_missing_fixture(*_: Any) -> Any:
    return (Path("/nonexistent-sweep-src") / "fixtures" / "tiny.png.b64").read_bytes()


def test_a_crashing_smoke_keeps_its_evidence_and_spends_no_attempt(
    tmp_path: Path, gateway: Gateway, monkeypatch: pytest.MonkeyPatch
) -> None:
    recipe = FakeRecipe("r")
    sweep, _, clock = make_sweep(tmp_path, [recipe], [FakeModel("m1")], gateway=gateway)
    real_smoke = sweep_smoke.smoke_service
    monkeypatch.setattr(sweep_smoke, "smoke_service", _read_missing_fixture)

    def crashed() -> list[dict[str, Any]]:
        return [r for r in _rows(tmp_path) if r.get("code") == "smoke.crash"]

    for _ in range(2000):
        sweep.tick()
        if crashed():
            break
        clock.sleep(sweep.cfg.poll_seconds)
    (row,) = crashed()

    assert (row["status"], row["disposition"]) == ("requeued", "observe")
    assert row["failure_class"] == verdict.SWEEP_CRASH
    evidence = row["evidence"]
    assert evidence["type"] == "FileNotFoundError"
    assert evidence["filename"] == "/nonexistent-sweep-src/fixtures/tiny.png.b64"
    assert "tiny.png.b64" in evidence["message"]
    assert 1 <= len(evidence["frames"]) <= sweep_support.CRASH_FRAMES
    # The worker thread's frames survive ``future.result()``: where it raised is named.
    assert any("_read_missing_fixture" in frame for frame in evidence["frames"])
    assert sweep.state.status(recipe.key) == "pending"
    assert sweep.state.entry(recipe.key).get("attempts", 0) == 0
    assert any(
        "crashed in the sweep" in e["message"] and "tiny.png.b64" in e["message"]
        for e in sweep.state.data["events"]
    )
    assert "smoke-tool" in sweep.state.data["infra"]

    # The tool is fixed: the recipe gets its run, and the tool fault clears on a pass.
    monkeypatch.setattr(sweep_smoke, "smoke_service", real_smoke)
    for _ in range(4000):
        sweep.tick()
        if sweep.state.status(recipe.key) == "passed":
            break
        clock.sleep(sweep.cfg.poll_seconds)
    assert sweep.state.status(recipe.key) == "passed"
    assert "smoke-tool" not in sweep.state.data["infra"]


def test_diffusiongemma_smoke_renders_its_image_fixture() -> None:
    definitions = Definitions.load()
    alias = "diffusiongemma-26b-a4b-it-nvfp4"
    cases = {c["id"]: c for c in definitions.service_cases(DIFFUSIONGEMMA, alias)}
    assert set(cases) == {"M0", "A391", "T_REPORT", "V_RED"}
    content = cases["V_RED"]["body"]["messages"][0]["content"]
    assert content[0]["image_url"]["url"].startswith("data:image/png;base64,")


def test_definitions_hold_their_fixtures_when_the_tree_changes(
    tmp_path: Path,
) -> None:
    """A sweep runs for days; its source tree losing fixtures must not crash a smoke."""
    root = tmp_path / "qualification"
    shutil.copytree(QUALIFICATION, root)
    definitions = Definitions.load(root)
    shutil.rmtree(root / "fixtures")
    cases = definitions.service_cases(DIFFUSIONGEMMA, "alias")
    assert any(c["id"] == "V_RED" for c in cases)


def _crashing_sweep(
    tmp_path: Path,
    gateway: Gateway,
    monkeypatch: pytest.MonkeyPatch,
    messages: list[str],
) -> tuple[Any, Any, list[int]]:
    """A sweep whose smoke raises ``KeyError(message)`` for each message in turn, then passes."""
    recipe = FakeRecipe("r")
    sweep, _, clock = make_sweep(tmp_path, [recipe], [FakeModel("m1")], gateway=gateway)
    real_smoke = sweep_smoke.smoke_service
    calls: list[int] = []

    def smoke(*args: Any) -> Any:
        calls.append(1)
        if len(calls) <= len(messages):
            raise KeyError(messages[len(calls) - 1])
        return real_smoke(*args)

    monkeypatch.setattr(sweep_smoke, "smoke_service", smoke)
    return sweep, clock, calls


def _tick_until(sweep: Any, clock: Any, done: Any) -> None:
    for _ in range(6000):
        sweep.tick()
        if done():
            return
        clock.sleep(sweep.cfg.poll_seconds)
    raise AssertionError("the sweep never reached the expected state")


def test_three_identical_smoke_crashes_are_one_fail_with_evidence(
    tmp_path: Path, gateway: Gateway, monkeypatch: pytest.MonkeyPatch
) -> None:
    sweep, clock, calls = _crashing_sweep(tmp_path, gateway, monkeypatch, ["x"] * 9)
    _tick_until(
        sweep,
        clock,
        lambda: any(r.get("disposition") == "fail" for r in _rows(tmp_path)),
    )
    for _ in range(300):  # no further retries after the verdict
        sweep.tick()
        clock.sleep(sweep.cfg.poll_seconds)

    (failed,) = [r for r in _rows(tmp_path) if r.get("disposition") == "fail"]
    assert len(calls) == sweep_support.IDENTICAL_EXIT_LIMIT
    assert failed["evidence"]["identical_exits"] == sweep_support.IDENTICAL_EXIT_LIMIT
    assert failed["evidence"]["type"] == "KeyError"
    assert sweep.state.status("vonk-forge/r") != "pending"


def test_a_different_smoke_crash_restarts_the_count(
    tmp_path: Path, gateway: Gateway, monkeypatch: pytest.MonkeyPatch
) -> None:
    sweep, clock, calls = _crashing_sweep(
        tmp_path, gateway, monkeypatch, ["a", "a", "b", "b"]
    )
    _tick_until(sweep, clock, lambda: sweep.state.status("vonk-forge/r") == "passed")

    assert len(calls) == 5
    assert not [r for r in _rows(tmp_path) if r.get("disposition") == "fail"]


def test_a_fix_to_the_sweep_source_reopens_its_crash_deferral(
    tmp_path: Path, gateway: Gateway, monkeypatch: pytest.MonkeyPatch
) -> None:
    sweep, clock, _ = _crashing_sweep(tmp_path, gateway, monkeypatch, ["x"] * 9)
    _tick_until(sweep, clock, lambda: sweep.state.status("vonk-forge/r") == "deferred")
    sweep.requeue_for_changed_owner()
    assert sweep.state.status("vonk-forge/r") == "deferred"  # same code, same wait
    sweep.sweep_source = "f" * 64  # the sweep's code changed: a fix may have landed
    sweep.requeue_for_changed_owner()
    assert sweep.state.status("vonk-forge/r") == "pending"


def test_a_controller_release_also_reopens_a_sweep_crash_deferral(
    tmp_path: Path, gateway: Gateway, monkeypatch: pytest.MonkeyPatch
) -> None:

    sweep, clock, _ = _crashing_sweep(tmp_path, gateway, monkeypatch, ["x"] * 9)
    _tick_until(sweep, clock, lambda: sweep.state.status("vonk-forge/r") == "deferred")
    entry = sweep.state.entry("vonk-forge/r")
    assert recovery.changed_release(entry, "e" * 40) == {"controller_release": "e" * 40}


# ----------------------------------------------------------------------------
# The smoke's recipe facts are read on the smoke's worker thread, once per content.
#
# Resolving the facts reads the recipe document from the Controller (``vonkctl recipe
# detail``, up to a minute). That wait belongs to the lane's worker thread: the tick that
# schedules every other lane never blocks on it, and the pass that follows reuses the read.


def test_the_facts_are_resolved_off_the_tick_thread(
    tmp_path: Path, gateway: Gateway, monkeypatch: pytest.MonkeyPatch
) -> None:
    recipe = FakeRecipe("r")
    sweep, _, clock = make_sweep(tmp_path, [recipe], [FakeModel("m1")], gateway=gateway)
    sweep.executor = DaemonExecutor()
    main = threading.current_thread()
    seen: list[threading.Thread] = []
    release = threading.Event()

    def slow(*_: Any) -> None:
        seen.append(threading.current_thread())
        release.wait(5)  # a slow `recipe detail`

    monkeypatch.setattr(run.Sweep, "_chat_facts", slow)
    blocked_ticks = 0
    for _ in range(4000):
        sweep.tick()
        clock.sleep(sweep.cfg.poll_seconds)
        if seen:
            blocked_ticks += 1
            if blocked_ticks >= 20:
                break
    release.set()
    # While the read was outstanding the scheduler kept ticking, on its own thread.
    assert blocked_ticks >= 20
    assert seen
    assert seen[0] is not main
    wait(sweep.futures.values(), timeout=60)
    for _ in range(4000):
        sweep.tick()
        if sweep.state.status(recipe.key) == "passed":
            break
        clock.sleep(sweep.cfg.poll_seconds)
    assert sweep.state.status(recipe.key) == "passed"


def test_one_read_of_the_recipe_document_serves_the_smoke_and_the_pass(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recipe_row = FakeRecipe("r")
    sweep, _, _ = make_sweep(tmp_path, [recipe_row], [FakeModel("m1")])
    reads: list[tuple[str, ...]] = []

    def counting(*argv: str, **_: Any) -> Reply:
        reads.append(argv)
        return Reply(argv, 0, {"document": {}}, "")

    sentinel = object()
    monkeypatch.setattr(sweep.vk, "run", counting)
    monkeypatch.setattr(memory, "ran_recipe", lambda *_: sentinel)

    class Row:
        key = "vonk-forge/r"
        content_sha256 = "c1"

    assert sweep._ran_recipe(Row()) is sentinel
    assert sweep._ran_recipe(Row()) is sentinel
    assert len(reads) == 1


# ----------------------------------------------------------------------------
# The smoke harness never fails a recipe for a sampling parameter its model family refuses.


REFUSAL = (
    "The temperature, min_p, seed, min_tokens, logit_bias, bad_words, and "
    "allowed_token_ids sampling parameters are not yet supported with diffusion models."
)


class _Reply(io.BytesIO):
    status = 200

    def __enter__(self):
        return self

    def __exit__(self, *_) -> None:
        return None


def _server(monkeypatch, refuse: bool, status: int = 500):
    seen: list[dict[str, Any]] = []

    def fake(request, timeout, context):
        body = json.loads(request.data)
        seen.append(body)
        if refuse and any(k in body for k in smoke.SAMPLING_PARAMS):
            raise urllib.error.HTTPError(
                request.full_url,
                status,
                "err",
                email.message.Message(),
                io.BytesIO(REFUSAL.encode()),
            )
        return _Reply(b'{"choices": [{"message": {"content": "hi"}}]}')

    monkeypatch.setattr(smoke, "_open", fake)
    return seen


@pytest.mark.parametrize("status", [400, 500])
def test_a_refused_sampling_parameter_is_retried_without_them(
    monkeypatch, status
) -> None:
    seen = _server(monkeypatch, True, status)
    case = {
        "id": "stream",
        "method": "POST",
        "path": "/chat/completions",
        "body": {"model": "m", "temperature": 0, "seed": 42, "messages": []},
        "assertions": [{"kind": "path.nonempty", "path": "choices"}],
    }
    record = smoke.run_case("http://x/v1", case, smoke.HttpConfig())
    assert record["http_status"] == 200
    assert "temperature" not in seen[-1]
    assert "seed" not in seen[-1]
    assert seen[-1]["model"] == "m"
    assert len(seen) == 2


def test_other_errors_still_fail_and_keep_their_body(monkeypatch) -> None:
    def fake(request, timeout, context):
        raise urllib.error.HTTPError(
            request.full_url,
            500,
            "err",
            email.message.Message(),
            io.BytesIO(b"engine crashed"),
        )

    monkeypatch.setattr(smoke, "_open", fake)
    with pytest.raises(urllib.error.HTTPError) as caught:
        smoke.open_with_body("http://x", {"temperature": 0}, {}, 5, None)
    failure = smoke._transport_failure(caught.value, "stream")
    assert "engine crashed" in failure.evidence["body"]


def test_the_stream_probe_sends_no_sampling_parameters(monkeypatch) -> None:
    sent: list[dict[str, Any]] = []

    def fake(request, timeout, context):
        sent.append(json.loads(request.data))
        return _Reply(
            b'data: {"choices": [{"delta": {"content": "a"}}]}\n\ndata: [DONE]\n'
        )

    monkeypatch.setattr(smoke, "_open", fake)
    smoke.stream_probe("http://x/v1", "m", smoke.HttpConfig())
    assert not set(sent[0]) & smoke.SAMPLING_PARAMS


def _probe_failure(monkeypatch, stream: bytes) -> smoke.Failure:
    monkeypatch.setattr(smoke, "_open", lambda *_: _Reply(stream))
    with pytest.raises(smoke.AssertionFailed) as caught:
        smoke.stream_probe("http://x/v1", "m", smoke.HttpConfig())
    return smoke._assertion_failure(caught.value, "stream")


def test_an_sse_error_event_is_an_engine_error(monkeypatch) -> None:
    failure = _probe_failure(
        monkeypatch, b'data: {"error": {"message": "engine died"}}\n\n'
    )
    assert failure.evidence["assertion"] == "engine-error"
    assert "engine died" in failure.evidence["value"]


def test_a_stream_cut_by_length_with_no_visible_content_is_its_own_cause(
    monkeypatch,
) -> None:
    failure = _probe_failure(
        monkeypatch,
        b'data: {"choices": [{"delta": {}, "finish_reason": "length"}]}\n\n'
        b'data: {"choices": [], "usage": {"completion_tokens": 64, '
        b'"completion_tokens_details": {"reasoning_tokens": 0}}}\n\n'
        b"data: [DONE]\n",
    )
    assert failure.evidence["assertion"] == "token-budget"
    assert "length" in failure.evidence["value"]
    assert "reasoning_tokens" in failure.evidence["value"]


def test_an_empty_stream_stays_a_plain_no_tokens_failure(monkeypatch) -> None:
    failure = _probe_failure(monkeypatch, b"data: [DONE]\n")
    assert failure.evidence["assertion"] == "no-tokens"


def _sent_probe_body(monkeypatch, facts) -> dict[str, Any]:
    sent: list[dict[str, Any]] = []

    def fake(request, timeout, context):
        sent.append(json.loads(request.data))
        return _Reply(b'data: {"choices": [{"delta": {"content": "a"}}]}\n\n')

    monkeypatch.setattr(smoke, "_open", fake)
    smoke.stream_probe("http://x/v1", "m", smoke.HttpConfig(), facts)
    return sent[0]


def test_the_stream_probe_turns_declared_thinking_off(monkeypatch) -> None:
    body = _sent_probe_body(monkeypatch, _facts(reasoning=_SWITCH))
    assert body["chat_template_kwargs"] == {"enable_thinking": False}


def test_the_stream_probe_gives_always_on_reasoning_its_own_allowance(
    monkeypatch,
) -> None:
    facts = _facts(
        reasoning=_ALWAYS_ON,
        default_output=ApiTokenValue(value=4096),
        max_output=ApiTokenValue(value=8192),
    )
    assert _sent_probe_body(monkeypatch, facts)["max_tokens"] == 4096


def test_the_probe_stops_reading_after_its_token_allowance(monkeypatch) -> None:
    piece = b'data: {"choices": [{"delta": {"content": "a"}}]}\n\n'
    reply = _Reply(piece * (smoke.PERF_TOKENS + 50))
    monkeypatch.setattr(smoke, "_open", lambda *_: reply)
    perf = smoke.stream_probe("http://x/v1", "m", smoke.HttpConfig())
    assert perf["tokens"] == smoke.PERF_TOKENS


# ----------------------------------------------------------------------------
# The sweep reads model replies as strictly as the platform: NaN and duplicate keys are refused.


STRICT_REFUSED = [
    b'{"choices": [{"message": {"content": "hi"}}], "score": NaN}',
    b'{"choices": [{"message": {"content": "hi"}}], "score": Infinity}',
    b'{"choices": [{"message": {"content": "hi"}}], "choices": []}',
]


@pytest.mark.parametrize("reply", STRICT_REFUSED)
def test_run_case_refuses_a_non_strict_reply(monkeypatch, reply: bytes) -> None:
    monkeypatch.setattr(smoke, "_open", lambda *_: _Reply(reply))
    case = {"id": "c", "method": "GET", "path": "/x"}
    with pytest.raises(ValueError):
        smoke.run_case("http://x", case, smoke.HttpConfig())


@pytest.mark.parametrize("value", ['{"a": 1, "a": 1}'])
def test_json_equals_refuses_a_non_strict_value(value: str) -> None:
    assertion = {"kind": "path.json-equals", "path": "v", "value": {"a": 1}}
    with pytest.raises(smoke.AssertionFailed):
        smoke.check_assertions({"v": value}, "", [assertion])


# ----------------------------------------------------------------------------
# A TTS recipe's smoke path never renders ``$VOICE`` without its voice.
#
# The live sweep crash-looped on a TTS recipe: ``Sweep._chat_facts`` rendered the cases only
# to ask "does this recipe have any?", and rendering ``$VOICE`` without the api document's
# voice raised ``CaseRenderError``, which the sweep counted as a smoke-tool crash and retried
# (reloading the 64 GB model each time).


SLUG = "qwen3-tts-12hz-1-7b-customvoice-vllm-omni-single"


def _tts_definitions(recipe: FakeRecipe, *, with_api: bool) -> Definitions:
    shared = json.loads((ROOT / "qualification" / "shared.json").read_text("utf-8"))
    definitions = Definitions(
        {
            "fixtures": shared["fixtures"],
            "service_case_templates": shared["service_case_templates"],
            "service_recipes": {
                recipe.key: {"alias": recipe.slug, "smoke_cases": ["TTS_SPEECH"]}
            },
            "recipes": {},
        },
        ROOT / "qualification",
    )
    if with_api:
        definitions._recipe_apis[SLUG] = recipe_api(SLUG, ROOT)
    return definitions


def _drive(sweep: Any, clock: Any, done: Any) -> None:
    for _ in range(4000):
        sweep.tick()
        if done():
            return
        clock.sleep(sweep.cfg.poll_seconds)
    raise AssertionError("the sweep never reached the expected state")


def _codes(tmp_path: Path) -> list[str]:
    path = tmp_path / "results.jsonl"
    rows = path.read_text().splitlines() if path.exists() else []
    return [json.loads(line).get("code", "") for line in rows]


def test_a_tts_recipe_with_voices_passes_the_chat_facts_check(
    tmp_path: Path, gateway: Gateway, monkeypatch: pytest.MonkeyPatch
) -> None:
    recipe = FakeRecipe(SLUG)
    sweep, _, clock = make_sweep(tmp_path, [recipe], [FakeModel("m1")], gateway=gateway)
    sweep.defs = _tts_definitions(recipe, with_api=True)
    smoked: list[Any] = []

    def stub(*args: Any) -> SmokeResult:
        smoked.append(args[5])  # the facts the sweep resolved
        return SmokeResult(ok=True, kind="service")

    monkeypatch.setattr(sweep_smoke, "smoke_service", stub)
    _drive(sweep, clock, lambda: sweep.state.status(recipe.key) == "passed")

    assert smoked == [None]  # reviewed cases carry their own request: no fallback facts
    assert "smoke.crash" not in _codes(tmp_path)
    assert "smoke-tool" not in sweep.state.data["infra"]


def test_a_tts_recipe_without_voices_is_one_typed_failure_not_a_retry_loop(
    tmp_path: Path, gateway: Gateway
) -> None:
    recipe = FakeRecipe(SLUG)
    sweep, _, clock = make_sweep(tmp_path, [recipe], [FakeModel("m1")], gateway=gateway)
    sweep.defs = _tts_definitions(recipe, with_api=False)

    _drive(sweep, clock, lambda: "case.cases" in _codes(tmp_path))
    for _ in range(300):  # a retry loop would keep going: run on and count
        sweep.tick()
        clock.sleep(sweep.cfg.poll_seconds)

    codes = _codes(tmp_path)
    assert codes.count("case.cases") == 1
    assert "smoke.crash" not in codes
    assert "smoke-tool" not in sweep.state.data["infra"]


def test_a_case_render_error_from_the_smoke_is_one_typed_failure(
    tmp_path: Path, gateway: Gateway, monkeypatch: pytest.MonkeyPatch
) -> None:
    recipe = FakeRecipe(SLUG)
    sweep, _, clock = make_sweep(tmp_path, [recipe], [FakeModel("m1")], gateway=gateway)
    calls: list[int] = []

    def raising(*_: Any) -> SmokeResult:
        calls.append(1)
        raise CaseRenderError("a $VOICE case needs the recipe's audio_speech voices")

    monkeypatch.setattr(sweep_smoke, "smoke_service", raising)
    _drive(sweep, clock, lambda: "case.cases" in _codes(tmp_path))
    for _ in range(300):
        sweep.tick()
        clock.sleep(sweep.cfg.poll_seconds)

    codes = _codes(tmp_path)
    assert codes.count("case.cases") == 1
    assert "smoke.crash" not in codes
    assert "smoke-tool" not in sweep.state.data["infra"]
    assert len(calls) == 1


def test_a_chat_recipe_with_reviewed_cases_still_gets_its_facts(
    tmp_path: Path, gateway: Gateway, monkeypatch: pytest.MonkeyPatch
) -> None:
    slug = "agents-a1-nvfp4-r0b0tlab-vllm-single"
    fake = FakeRecipe(slug)
    sweep, _, clock = make_sweep(tmp_path, [fake], [FakeModel("m1")], gateway=gateway)
    sweep.defs = _tts_definitions(fake, with_api=False)
    sweep.defs._recipe_apis[slug] = recipe_api(slug, ROOT)
    assert sweep.defs.has_service_cases(fake.key)
    monkeypatch.setattr(sweep, "_ran_recipe", lambda _recipe: recipe(slug, ROOT))
    smoked: list[Any] = []

    def stub(*args: Any) -> SmokeResult:
        smoked.append(args[5])
        return SmokeResult(ok=True, kind="service")

    monkeypatch.setattr(sweep_smoke, "smoke_service", stub)
    _drive(sweep, clock, lambda: sweep.state.status(fake.key) == "passed")

    assert smoked[0] is not None


# ----------------------------------------------------------------------------
# The sweep proves a recipe runs; a wrong answer is a quality note, not a failure.


def _entry(sweep, slug: str = "a") -> dict[str, Any]:
    return sweep.state.recipes[f"vonk-forge/{slug}"]


def _smoke_line(tmp_path: Path) -> dict[str, Any]:
    return next(
        json.loads(x)
        for x in (tmp_path / "results.jsonl").read_text().splitlines()
        if '"step": "smoke"' in x or '"step":"smoke"' in x
    )


def test_a_wrong_but_well_formed_answer_runs_with_a_quality_note(
    tmp_path: Path, gateway: Gateway
) -> None:
    gateway.messages["a"] = {"content": "305"}
    sweep, _, _ = make_sweep(
        tmp_path, [FakeRecipe("a")], [FakeModel("m1")], gateway=gateway
    )
    sweep.run()
    entry = _entry(sweep)
    assert entry["status"] == "passed"
    assert entry["quality"] == [
        {"case": "A391", "expected": "391", "got": "305", "ok": False}
    ]
    line = _smoke_line(tmp_path)
    assert line["status"] == "passed"
    assert line["result"]["quality"] == [
        {"case": "A391", "expected": "391", "got": "305", "ok": False},
        {
            "case": "A391",
            "expected": "only the integer in content",
            "got": "305",
            "ok": True,
        },
    ]


def test_a_correct_answer_in_prose_runs_with_a_format_note(
    tmp_path: Path, gateway: Gateway
) -> None:
    gateway.messages["a"] = {"content": "The answer is 391"}
    sweep, _, _ = make_sweep(
        tmp_path, [FakeRecipe("a")], [FakeModel("m1")], gateway=gateway
    )
    sweep.run()
    entry = _entry(sweep)
    assert entry["status"] == "passed"
    assert entry["quality"] == [
        {
            "case": "A391",
            "expected": "only the integer in content",
            "got": "The answer is 391",
            "ok": False,
        }
    ]


@pytest.mark.parametrize(
    ("observed", "noted"),
    [(105 * GB, False), (40 * GB + OS_FLOOR_BYTES - 4 * GB, False), (60 * GB, True)],
    ids=["under-envelope", "within-os-allowance", "over-envelope"],
)
def test_memory_beyond_the_declared_envelope_is_a_quality_note(
    tmp_path: Path, gateway: Gateway, observed: int, noted: bool
) -> None:
    """Decided by what the run holds once serving, never by the engine's settings."""
    declared = 115 * GB if observed == 105 * GB else 40 * GB
    sweep, _, _ = make_sweep(
        tmp_path,
        [FakeRecipe("a", memory=declared, observed_memory=observed)],
        [FakeModel("m1")],
        gateway=gateway,
    )
    sweep.run()
    entry = _entry(sweep)
    assert entry["status"] == "passed"
    notes = [n for n in entry.get("quality", []) if n["case"] == "memory-envelope"]
    assert bool(notes) is noted
    memory = _smoke_line(tmp_path)["memory"]
    assert memory["declared_bytes"] == declared
    [node] = memory["nodes"]
    assert node["alone"] is True
    assert node["used_bytes"] == observed + 4 * GB  # the fake Spark's OS share


def test_the_expected_answer_leaves_no_note(tmp_path: Path, gateway: Gateway) -> None:
    sweep, _, _ = make_sweep(
        tmp_path, [FakeRecipe("a")], [FakeModel("m1")], gateway=gateway
    )
    sweep.run()
    assert _entry(sweep)["status"] == "passed"
    assert "quality" not in _entry(sweep)
    checks = _smoke_line(tmp_path)["result"]["quality"]
    assert checks
    assert all(check["ok"] is True for check in checks)


@pytest.mark.parametrize(
    "message",
    [
        {"content": ""},
        {"content": None},
        {"content": "391", "reasoning_content": "<think>working it out</think>"},
    ],
    ids=["empty", "no-content", "leaked-think-tag"],
)
def test_a_malformed_or_leaking_reply_still_fails_the_recipe(
    tmp_path: Path, gateway: Gateway, message: dict[str, Any]
) -> None:
    gateway.messages["a"] = message
    sweep, _, _ = make_sweep(
        tmp_path, [FakeRecipe("a")], [FakeModel("m1")], gateway=gateway
    )
    sweep.run()
    entry = _entry(sweep)
    assert (entry["status"], entry["phase"], entry["failure_class"]) == (
        "failed",
        "smoke",
        "smoke-assertion",
    )


def test_quality_notes_are_reported_apart_from_failures(
    tmp_path: Path, gateway: Gateway
) -> None:
    gateway.messages["a"] = {"content": "305"}
    sweep, _, _ = make_sweep(
        tmp_path, [FakeRecipe("a")], [FakeModel("m1")], gateway=gateway
    )
    sweep.run()
    recipes = sweep.state.recipes
    assert list(quality_notes(recipes)) == ["vonk-forge/a"]
    report = build_report(recipes)
    assert report["failure_clusters"] == []


def test_answer_quality_notes_file_no_issue(tmp_path: Path, gateway: Gateway) -> None:
    gateway.messages["a"] = {"content": "305"}
    sweep, _, _ = make_sweep(
        tmp_path, [FakeRecipe("a")], [FakeModel("m1")], gateway=gateway
    )
    sweep.run()
    calls: list[list[str]] = []

    def gh(argv):
        calls.append(list(argv))
        return 0, "[]"

    assert file_issues(sweep.state.recipes, "o/r", gh) == []
    assert not any(c[:2] == ["issue", "create"] for c in calls)


def _structured(content: str, *, ok: bool = False) -> dict[str, Any]:
    check = {"case": STRUCTURED_OUTPUT_CASE, "expected": "e", "got": "g", "ok": ok}
    return {"status": "passed", "content_sha256": content, "quality": [check]}


class _Issues:
    """A fake ``gh``: issue numbers in creation order, and the issues it closed."""

    def __init__(self) -> None:
        self.created: list[str] = []
        self.closed: list[str] = []

    def __call__(self, argv) -> tuple[int, str]:
        if list(argv[:2]) == ["issue", "create"]:
            self.created.append(
                f"https://github.com/o/r/issues/{len(self.created) + 1}"
            )
            return 0, self.created[-1]
        if list(argv[:2]) == ["issue", "close"]:
            self.closed.append(argv[2])
        return 0, "[]"


def test_a_structured_output_miss_files_one_issue_per_recipe_identity() -> None:
    gh = _Issues()
    recipes = {"r/a": _structured("c" * 64)}
    file_issues(recipes, "o/r", gh)
    recipes["r/a"].pop("quality")  # a run whose probe recorded nothing (a wait)
    file_issues(recipes, "o/r", gh)
    assert (len(gh.created), gh.closed) == (1, [])
    recipes["r/a"].update(_structured("e" * 64))  # changed, and missed again
    file_issues(recipes, "o/r", gh)
    assert (len(gh.created), gh.closed) == (2, gh.created[:1])


def test_a_passing_structured_output_probe_closes_the_issue() -> None:
    gh = _Issues()
    recipes = {"r/a": _structured("c" * 64)}
    file_issues(recipes, "o/r", gh)
    recipes["r/a"].update(_structured("c" * 64, ok=True))
    file_issues(recipes, "o/r", gh)
    assert (gh.closed, "structured_output_issue" in recipes["r/a"]) == (
        gh.created,
        False,
    )


def test_a_pass_keeps_the_passing_structured_output_check_without_a_note(
    tmp_path: Path, gateway: Gateway, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(run.Sweep, "_chat_facts", lambda *_: _facts(reasoning=_SWITCH))
    sweep, _, _ = make_sweep(
        tmp_path, [FakeRecipe("a")], [FakeModel("m1")], gateway=gateway
    )
    sweep.run()
    (entry,) = sweep.state.recipes.values()
    assert entry["status"] == "passed"
    assert [(c["case"], c["ok"]) for c in entry["quality"]] == [
        (STRUCTURED_OUTPUT_CASE, True)
    ]
    assert quality_notes(sweep.state.recipes) == {}
    passed = [
        e["message"] for e in sweep.state.data["events"] if "passed" in e["message"]
    ]
    assert passed
    assert not any("quality note" in message for message in passed)


def test_a_structured_output_miss_is_published_as_its_own_note() -> None:
    structured = HistoricalQualityCheck(ok=False, case=STRUCTURED_OUTPUT_CASE)
    answer = HistoricalQualityCheck(ok=False, case="chat")
    assert published_notes([structured]) == (
        QualificationQualityNote.STRUCTURED_OUTPUT_NOT_HONOURED,
    )
    assert published_notes(
        [structured, answer, HistoricalQualityCheck(ok=True, case="chat")]
    ) == (
        QualificationQualityNote.ANSWER_VARIANCE,
        QualificationQualityNote.STRUCTURED_OUTPUT_NOT_HONOURED,
    )


def test_history_evidence_keeps_the_quality_notes(
    tmp_path: Path, gateway: Gateway
) -> None:
    private_answer = "private model answer 305"
    gateway.messages["a"] = {"content": private_answer}
    digest = "d" * 64
    sweep, _, _ = make_sweep(
        tmp_path,
        [FakeRecipe("a", digests=(digest,), content="c" * 64)],
        [FakeModel(digest)],
        gateway=gateway,
    )
    sweep.run()
    records = [
        evidence.records[0]
        for row in sweep.log.entries()
        if (evidence := history_evidence(row))
    ]
    assert records[-1].quality_notes == (QualificationQualityNote.ANSWER_VARIANCE,)
    assert private_answer not in "".join(r.model_dump_json() for r in records)
    # The same row, its miss a structured-output one: the case id picks the word.
    row = next(r for r in reversed(sweep.log.entries()) if history_evidence(r))

    def structured(checks: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [{**check, "case": STRUCTURED_OUTPUT_CASE} for check in checks]

    row["quality"] = structured(row.get("quality") or [])
    row["result"] = {
        **(row.get("result") or {}),
        "quality": structured((row.get("result") or {}).get("quality") or []),
    }
    evidence = history_evidence(row)
    assert evidence is not None
    assert evidence.records[0].quality_notes == (
        QualificationQualityNote.STRUCTURED_OUTPUT_NOT_HONOURED,
    )


def test_a_recipe_that_failed_on_an_answer_under_the_old_rules_is_requeued(
    tmp_path: Path, gateway: Gateway
) -> None:
    gateway.messages["a"] = {"content": "305"}
    recipe = FakeRecipe("a")
    sweep, fleet, _ = make_sweep(tmp_path, [recipe], [FakeModel("m1")], gateway=gateway)
    sweep.run()
    # As the old sweep left it: the exact answer failed the smoke case.
    entry = _entry(sweep)
    entry.update(
        status="failed",
        phase="smoke",
        failure_class="smoke-assertion",
        error="path.regex failed at choices.0.message.content: got '305'",
    )
    entry.pop("smoke_rules", None)
    entry.pop("quality", None)
    sweep.state.data["schema"] = 1
    sweep.state.save()
    again, _, _ = make_sweep(tmp_path, [recipe], [FakeModel("m1")], fleet=fleet)
    assert again.run() == 0
    assert _entry(again)["status"] == "passed"
    assert _entry(again)["quality"][0]["got"] == "305"
    assert any(
        "adopted " in row["message"]
        and "smoke rules changed: answer quality no longer fails a recipe"
        in row["message"]
        for row in again.state.data["events"]
    )
    rows = [row for row in again.log.entries() if row.get("step") == "requeue"]
    assert len(rows) == 1
    assert rows[0]["previous"]["status"] == "failed"


def test_a_functional_failure_under_the_new_rules_is_not_requeued_again(
    tmp_path: Path, gateway: Gateway
) -> None:
    gateway.messages["a"] = {"content": ""}
    recipe = FakeRecipe("a")
    sweep, fleet, _ = make_sweep(tmp_path, [recipe], [FakeModel("m1")], gateway=gateway)
    sweep.run()
    assert _entry(sweep)["smoke_rules"] == policy.SMOKE_RULES
    again, _, _ = make_sweep(tmp_path, [recipe], [FakeModel("m1")], fleet=fleet)
    again.run()
    assert not [
        x
        for x in (tmp_path / "results.jsonl").read_text().splitlines()
        if '"requeue"' in x
    ]
    assert _entry(again)["status"] == "failed"


# ----------------------------------------------------------------------------
# The sweep's audio cases call the gateway exactly as an OpenAI client does.
#
# A local server parses the multipart upload and the speech request, so the cases
# are proven on the wire: method, path, client key, form fields, file part, and
# the judgement of a binary reply.


SHARED: dict[str, Any] = json.loads((QUALIFICATION / "shared.json").read_text("utf-8"))


JFK = (QUALIFICATION / "fixtures/jfk-inaugural-10s.wav").read_bytes()


KEY = "client-key-123"


def make_wav(seconds: float, rate: int = 24000) -> bytes:
    out = io.BytesIO()
    with wave.open(out, "wb") as writer:
        writer.setnchannels(1)
        writer.setsampwidth(2)
        writer.setframerate(rate)
        writer.writeframes(b"\x01\x00" * int(rate * seconds))
    return out.getvalue()


class AudioGateway:
    """Records each request and answers like an OpenAI-compatible gateway."""

    def __init__(self) -> None:
        self.seen: list[dict[str, Any]] = []
        self.transcript = {
            "text": "Ask not what your country can do. Final judge. Land we love."
        }
        self.speech = (make_wav(2.0), "audio/wav")
        # A chunked reply that stops after this many bytes (no last chunk): http.client
        # raises IncompleteRead for it; a short Content-Length body is only read short.
        self.truncate_at: int | None = None


@pytest.fixture
def audio_gateway(
    tmp_path: Path,
) -> Iterator[tuple[AudioGateway, str, smoke.HttpConfig]]:
    state = AudioGateway()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            pass

        def do_POST(self) -> None:
            body = self.rfile.read(int(self.headers["Content-Length"]))
            record: dict[str, Any] = {
                "path": self.path,
                "auth": self.headers.get("Authorization"),
                "accept": self.headers.get("Accept"),
                "content_type": self.headers["Content-Type"],
            }
            if self.path.endswith("/audio/transcriptions"):
                message = message_from_bytes(
                    b"Content-Type: "
                    + record["content_type"].encode()
                    + b"\r\n\r\n"
                    + body,
                    policy=HTTP,
                )
                parts = list(message.iter_parts())
                record["multipart"] = message.get_content_type()
                record["fields"] = {
                    p.get_param("name", header="content-disposition"): p.get_content()
                    for p in parts
                    if p.get_filename() is None
                }
                record["order"] = [
                    p.get_param("name", header="content-disposition") for p in parts
                ]
                (upload,) = [p for p in parts if p.get_filename() is not None]
                record["file"] = {
                    "name": upload.get_filename(),
                    "type": upload.get_content_type(),
                    "bytes": upload.get_payload(decode=True),
                }
                reply, kind = json.dumps(state.transcript).encode(), "application/json"
            else:
                record["json"] = json.loads(body)
                reply, kind = state.speech
            state.seen.append(record)
            self.send_response(200)
            self.send_header("Content-Type", kind)
            if state.truncate_at is not None:
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                cut = reply[: state.truncate_at]
                self.wfile.write(f"{len(cut):x}\r\n".encode() + cut + b"\r\n")
                return
            self.send_header("Content-Length", str(len(reply)))
            self.end_headers()
            self.wfile.write(reply)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    key_file = tmp_path / "key"
    key_file.write_text(KEY + "\n", encoding="utf-8")
    try:
        yield (
            state,
            f"http://127.0.0.1:{server.server_port}/v1",
            smoke.HttpConfig(key_file=key_file),
        )
    finally:
        server.shutdown()
        server.server_close()


def cases(voice: str | None = "vivian") -> dict[str, dict[str, Any]]:
    document = {
        "service_recipes": {
            "k": {
                "alias": "alias-x",
                "smoke_cases": ["ASR_TRANSCRIPTION_JFK", "TTS_SPEECH"],
            }
        },
        "service_case_templates": SHARED["service_case_templates"],
        "fixtures": SHARED["fixtures"],
    }
    rendered = Definitions(document, QUALIFICATION).service_cases("k", "alias-x", voice)
    return {case["id"]: case for case in rendered}


def test_the_shared_audio_cases_follow_the_assertion_contract() -> None:
    assert invalid_case_assertions(SHARED) == []


def test_transcription_is_an_openai_multipart_upload(audio_gateway) -> None:
    state, base, config = audio_gateway
    record = smoke.run_case(base, cases()["ASR_TRANSCRIPTION_JFK"], config)
    (seen,) = state.seen
    assert seen["path"] == "/v1/audio/transcriptions"
    assert seen["auth"] == f"Bearer {KEY}"
    assert seen["multipart"] == "multipart/form-data"
    assert seen["fields"] == {
        "model": "alias-x",
        "language": "en",
        "response_format": "json",
    }
    assert seen["order"] == ["model", "language", "response_format", "file"]
    assert seen["file"] == {
        "name": "speech.wav",
        "type": "audio/wav",
        "bytes": JFK,
    }
    assert record["http_status"] == 200
    assert [note["ok"] for note in record["quality"]] == [True, True]


def test_an_empty_transcript_fails_and_a_wrong_one_is_only_a_quality_note(
    audio_gateway,
) -> None:
    state, base, config = audio_gateway
    case = cases()["ASR_TRANSCRIPTION_JFK"]
    state.transcript = {"text": "  "}
    with pytest.raises(smoke.AssertionFailed):
        smoke.run_case(base, case, config)
    state.transcript = {"text": "something else"}
    record = smoke.run_case(base, case, config)
    assert [note["ok"] for note in record["quality"]] == [False, False]


def test_speech_is_an_openai_json_request_and_the_wav_is_judged(audio_gateway) -> None:
    state, base, config = audio_gateway
    record = smoke.run_case(base, cases()["TTS_SPEECH"], config)
    (seen,) = state.seen
    assert seen["path"] == "/v1/audio/speech"
    assert seen["auth"] == f"Bearer {KEY}"
    assert seen["content_type"] == "application/json"
    assert seen["accept"] == "application/octet-stream"
    assert seen["json"] == {
        "model": "alias-x",
        "input": (QUALIFICATION / "fixtures/tts-text.txt").read_text("utf-8"),
        "voice": "vivian",
        "response_format": "wav",
    }
    assert record["response_bytes"] == len(state.speech[0])
    assert [note["ok"] for note in record["quality"]] == [True]


@pytest.mark.parametrize(
    ("reply", "kind"),
    [
        (make_wav(0.2), "audio/wav"),  # under the 0.5 s floor
        (b"not a wav", "audio/wav"),
        (make_wav(2.0), "application/json"),  # not an audio type
    ],
)
def test_a_reply_that_is_not_speech_fails_the_case(audio_gateway, reply, kind) -> None:
    state, base, config = audio_gateway
    state.speech = (reply, kind)
    with pytest.raises(smoke.AssertionFailed):
        smoke.run_case(base, cases()["TTS_SPEECH"], config)


def test_a_non_audio_reply_keeps_its_body_in_the_failure_row(audio_gateway) -> None:
    state, base, config = audio_gateway
    state.speech = (b'{"error": "voice not found"}', "application/json")
    with pytest.raises(smoke.AssertionFailed) as caught:
        smoke.run_case(base, cases()["TTS_SPEECH"], config)
    assert "voice not found" in vars(caught.value)["body"]


def test_a_missing_voice_is_a_typed_recipe_failure(audio_gateway) -> None:
    _, base, config = audio_gateway
    document = {
        "service_recipes": {"k": {"alias": "a", "smoke_cases": ["TTS_SPEECH"]}},
        "service_case_templates": SHARED["service_case_templates"],
        "fixtures": SHARED["fixtures"],
    }
    recipe: Any = SimpleNamespace(key="k", slug="k", checks=())
    result = smoke.smoke_service(
        recipe, Definitions(document, QUALIFICATION), base, "a", config
    )
    assert not result.ok
    assert result.failure is not None
    assert result.failure.evidence["case"] == "cases"


def test_a_short_wav_that_decodes_is_only_a_quality_note(audio_gateway) -> None:
    state, base, config = audio_gateway
    state.speech = (make_wav(0.8), "audio/wav")
    record = smoke.run_case(base, cases()["TTS_SPEECH"], config)
    assert [note["ok"] for note in record["quality"]] == [False]


def test_speech_needs_the_recipes_voice() -> None:
    with pytest.raises(ValueError, match="voices"):
        cases(voice=None)


def test_every_service_recipe_renders_its_cases() -> None:
    definitions = Definitions.load(QUALIFICATION)
    for key in definitions.document["service_recipes"]:
        production_service_cases(definitions, key, "alias")


def test_a_fixture_digest_mismatch_is_a_sweep_fault_not_a_recipe_failure(
    audio_gateway, tmp_path
) -> None:
    _, base, config = audio_gateway
    fixtures = json.loads(json.dumps(SHARED["fixtures"]))
    fixtures["tts-text"]["sha256"] = "0" * 64
    document = {
        "service_recipes": {"k": {"alias": "a", "smoke_cases": ["TTS_SPEECH"]}},
        "service_case_templates": SHARED["service_case_templates"],
        "fixtures": fixtures,
    }
    recipe: Any = SimpleNamespace(key="k", slug="k", checks=())
    definitions = Definitions(document, QUALIFICATION)
    definitions.recipe_api = lambda slug: None
    with pytest.raises(ValueError, match="digest") as caught:
        smoke.smoke_service(recipe, definitions, base, "a", config)
    assert not isinstance(caught.value, CaseRenderError)


def test_a_truncated_response_is_a_typed_recipe_failure_not_a_sweep_crash(
    audio_gateway,
) -> None:
    state, base, config = audio_gateway
    state.truncate_at = 10
    recipe: Any = SimpleNamespace(key="k", slug="k", checks=())
    definitions = Definitions({}, QUALIFICATION)
    definitions.recipe_api = lambda slug: None
    definitions.service_cases = lambda *_a, **_k: [cases()["ASR_TRANSCRIPTION_JFK"]]
    result = smoke.smoke_service(recipe, definitions, base, "a", config)
    assert not result.ok
    assert result.failure is not None
    assert "IncompleteRead" in result.failure.detail

"""The quick probe: its lanes, its budget, its contract and evidence, and its hold."""

from __future__ import annotations

import json
import threading
from concurrent.futures import Future
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from sweep_fakes import (
    FakeModel,
    FakeRecipe,
    Gateway,
    ImmediateCatalogExecutor,
    make_sweep,
)

from recipe_tooling.catalog_index import published_quick_probe
from recipe_tooling.qualification import documents
from recipe_tooling.qualification.documents import ROOT, recipe_api
from recipe_tooling.qualification.evidence_retention import retained
from recipe_tooling.qualification.evidence_store import merge_evidence
from spark_sweep.qualification import history_evidence
from spark_sweep.quick_probe import burst, corpus, runner
from spark_sweep.quick_probe.budget import PROBE_SECONDS, Budget
from spark_sweep.quick_probe.client import ProbeGapError, Reply, StreamTrace
from spark_sweep.quick_probe.plan import ProbePlan, plan_for
from spark_sweep.quick_probe.runner import ProbeStep, result, run_probe
from vonk_forge_contracts import (
    QuickProbeGap,
    QuickProbeLane,
    QuickProbeLaneResult,
    QuickProbeResult,
    RecipeQualificationEvidence,
)
from vonk_forge_contracts.api import ChatApi, EmbeddingApi
from vonk_forge_contracts.quick_probe import CheckMeasure, DecodeMeasure

SINGLE = (
    "agents-a1-nvfp4-r0b0tlab-vllm-single"  # chat, 4K window, tools, concurrency 32
)
KEY = "vonk-forge/a"
RAN = "a" * 64


class Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


class FakeRoute:
    """A route on a fake clock: 10 ms a token, and one 3 s stall on its first request."""

    def __init__(self, clock: Clock, *, refuse: frozenset[str] = frozenset()) -> None:
        self.clock = clock
        self.refuse = refuse
        self.streams: list[dict[str, Any]] = []
        self.answer = ""
        self.finish_reason: str | None = None
        call = {"function": {"name": "get_weather", "arguments": '{"city": "Utrecht"}'}}
        self.tool_reply: Any = {"choices": [{"message": {"tool_calls": [call]}}]}

    def stream_chat(
        self, body: dict[str, Any], timeout: float, *, first_only: bool = False
    ) -> StreamTrace:
        self.streams.append(body)
        text = json.dumps(body["messages"])
        for word in self.refuse:
            if word in text:
                raise ProbeGapError(QuickProbeGap.REFUSED, "HTTP 400")
        started = self.clock.now
        # The first request after the probe began stalls three seconds once.
        stall = 3.0 if len(self.streams) == 1 else 0.0
        first = started + stall + 0.1
        tokens = 1 if first_only else min(int(body.get("max_tokens", 64)), 101)
        last = first + (tokens - 1) * 0.01
        self.clock.now = last
        return StreamTrace(
            started=started,
            first=first,
            last=last,
            pieces=tokens,
            max_gap=0.01,
            text=self.answer,
            completion_tokens=tokens,
            prompt_tokens=1000,
            temperature=body.get("temperature"),
            finish_reason=self.finish_reason,
        )

    def post_json(self, path: str, body: dict[str, Any], timeout: float) -> Reply:
        started = self.clock.now
        self.clock.now += 0.5
        document: Any = self.tool_reply
        if path == "/embeddings":
            document = {"data": [{"embedding": [0.0]}] * len(body["input"])}
        return Reply(started, self.clock.now, document, b"", "application/json")

    def post_bytes(
        self, path: str, data: bytes, content_type: str, timeout: float
    ) -> Reply:
        raise AssertionError("no transcription lane here")


def chat_plan(**api_changes: Any) -> ProbePlan:
    definition = documents.recipe(SINGLE)
    api = recipe_api(SINGLE, ROOT).api
    assert isinstance(api, ChatApi)
    plan = plan_for(api.model_copy(update=api_changes), definition, "a", nonce="n0")
    assert plan is not None
    return plan


def budget(clock: Clock, deadline: float) -> Budget:
    """A probe budget on the fake clock that never really sleeps."""
    return Budget(clock, deadline, sleep=lambda _: None)


def lanes_of(results: list[QuickProbeLaneResult]) -> dict[str, Any]:
    return {item.lane: item.measure or item.gap for item in results}


# ----------------------------------------------------------------------------- plan


def test_the_plan_asks_only_what_the_launch_serves_within_its_window() -> None:
    small = chat_plan()  # a 4K window: no 8K or 32K prompt fits
    assert small.lanes == {
        QuickProbeLane.DECODE_CODE,
        QuickProbeLane.DECODE_PROSE,
        QuickProbeLane.BURST_C4,
        QuickProbeLane.TOOL_CALL,
    }
    assert small.concurrency == 32
    definition = documents.recipe(SINGLE)
    api = recipe_api(SINGLE, ROOT).api
    assert isinstance(api, ChatApi)
    no_tools = plan_for(
        api.model_copy(update={"tools": {"kind": "none"}, "streaming": False}),
        definition,
        "a",
        nonce="n0",
    )
    assert no_tools is None  # nothing left to ask
    embedding = EmbeddingApi.model_validate(
        {
            "mode": "embedding",
            "max_input_tokens": 8192,
            "input_modalities": {
                "text": True,
                "image": False,
                "video": False,
                "audio": False,
                "pdf": False,
            },
            "output_dimensions": 1024,
            "matryoshka_min_dimensions": None,
            "encoding_formats": ["float"],
        }
    )
    plan = plan_for(embedding, definition, "a", nonce="n0")
    assert plan is not None
    assert plan.lanes == {QuickProbeLane.EMBEDDING}


# ----------------------------------------------------------------------------- runner


def test_decode_is_scored_on_a_warm_request_greedy_and_the_stall_stays_out() -> None:
    clock = Clock()
    route = FakeRoute(clock)
    results = lanes_of(run_probe(chat_plan(), route, budget(clock, 180.0)))
    # The warm-up took the one-off stall and is not a lane.
    assert route.streams[0]["max_tokens"] == 16
    code = results[QuickProbeLane.DECODE_CODE]
    assert isinstance(code, DecodeMeasure)
    assert code.tokens_per_second == 100.0  # 0.01 s a token, not the 3 s stall
    assert code.temperature == 0.0
    assert route.streams[1]["temperature"] == 0.0
    assert set(results) == chat_plan().lanes
    assert all(not isinstance(item, QuickProbeGap) for item in results.values())
    called = results[QuickProbeLane.TOOL_CALL]
    assert isinstance(called, CheckMeasure)
    assert called.passed


def test_a_refused_lane_is_not_measured_and_the_others_still_run() -> None:
    clock = Clock()
    route = FakeRoute(clock, refuse=frozenset({"inventory service"}))  # the code task
    results = lanes_of(run_probe(chat_plan(), route, budget(clock, 180.0)))
    assert results[QuickProbeLane.DECODE_CODE] is QuickProbeGap.REFUSED
    assert isinstance(results[QuickProbeLane.DECODE_PROSE], DecodeMeasure)


def test_a_tool_answer_cut_by_its_token_budget_is_not_measured() -> None:
    clock = Clock()
    route = FakeRoute(clock)
    route.tool_reply = {
        "choices": [{"message": {"content": "Let me"}, "finish_reason": "length"}]
    }
    results = lanes_of(run_probe(chat_plan(), route, budget(clock, 180.0)))
    assert results[QuickProbeLane.TOOL_CALL] is QuickProbeGap.NO_OUTPUT


def test_an_engine_that_died_after_the_smoke_ends_the_probe_as_not_measured() -> None:
    clock = Clock()
    route = FakeRoute(clock, refuse=frozenset({"inventory service", "ready"}))
    results = lanes_of(run_probe(chat_plan(), route, budget(clock, 180.0)))
    # Asked again, the route no longer answers: not the lane's refusal, the run ended.
    assert set(results.values()) == {QuickProbeGap.ENDED}
    assert set(results) == chat_plan().lanes


def test_lanes_the_deadline_leaves_no_time_for_are_budget_gaps() -> None:
    clock = Clock()
    route = FakeRoute(clock)
    # The warm-up's stall and the first decode use up a 6-second probe.
    results = lanes_of(run_probe(chat_plan(), route, budget(clock, 6.0)))
    assert isinstance(results[QuickProbeLane.DECODE_CODE], DecodeMeasure)
    assert results[QuickProbeLane.DECODE_PROSE] is QuickProbeGap.BUDGET
    assert results[QuickProbeLane.TOOL_CALL] is QuickProbeGap.BUDGET


def test_the_needle_is_found_in_the_32k_prompt_or_not_measured_without_an_answer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(corpus, "words_for", lambda tokens: 40)  # small prompts
    needle = corpus.needle_document(32768, corpus.SEED + 32, "n0")
    assert needle.value in needle.text
    clock = Clock()
    route = FakeRoute(clock)
    plan = chat_plan()
    big = ProbePlan(
        alias="a",
        lanes=frozenset({QuickProbeLane.PREFILL_32K, QuickProbeLane.NEEDLE_32K}),
        nonce="n0",
        api=plan.api,
    )
    route.answer = f"The code is {needle.value}."
    found = lanes_of(run_probe(big, route, budget(clock, 180.0)))
    measure = found[QuickProbeLane.NEEDLE_32K]
    assert isinstance(measure, CheckMeasure)
    assert measure.passed
    prefill = found[QuickProbeLane.PREFILL_32K]
    assert prefill.prompt_tokens == 1000
    assert prefill.replay_speedup is not None
    # The replay repeats the exact prompt bytes.
    assert route.streams[-1]["messages"] == route.streams[-2]["messages"]
    route.answer = ""
    silent = lanes_of(run_probe(big, route, budget(clock, clock.now + 180.0)))
    assert silent[QuickProbeLane.NEEDLE_32K] is QuickProbeGap.NO_OUTPUT
    assert not isinstance(silent[QuickProbeLane.PREFILL_32K], QuickProbeGap)
    # An answer its token budget cut before the value is not measured either.
    route.answer, route.finish_reason = "Let me look through the", "length"
    cut = lanes_of(run_probe(big, route, budget(clock, clock.now + 180.0)))
    assert cut[QuickProbeLane.NEEDLE_32K] is QuickProbeGap.NO_OUTPUT


# ----------------------------------------------------------------------------- contract


def test_a_lane_carries_its_own_kind_of_measure_or_a_gap_exactly() -> None:
    check = CheckMeasure(passed=True, latency_ms=1.0)
    with pytest.raises(ValueError, match="does not carry"):
        QuickProbeLaneResult(lane=QuickProbeLane.DECODE_CODE, measure=check)
    with pytest.raises(ValueError, match="exactly one"):
        QuickProbeLaneResult(
            lane=QuickProbeLane.TOOL_CALL, measure=check, gap=QuickProbeGap.BUDGET
        )


# ----------------------------------------------------------------------------- evidence


def probe(
    content: str, day: int, gap: QuickProbeGap, choice: str = "default"
) -> QuickProbeResult:
    return result(
        content,
        {"context": choice},
        datetime(2026, 12, day, tzinfo=UTC),
        [QuickProbeLaneResult(lane=QuickProbeLane.TOOL_CALL, gap=gap)],
    )


def test_the_newest_probe_of_a_content_wins_and_never_outlives_its_records() -> None:
    older = RecipeQualificationEvidence(
        recipe_key=KEY, quick_probe=(probe(RAN, 1, QuickProbeGap.BUSY),)
    )
    newer = RecipeQualificationEvidence(
        recipe_key=KEY, quick_probe=(probe(RAN, 2, QuickProbeGap.REFUSED),)
    )
    other = RecipeQualificationEvidence(
        recipe_key=KEY, quick_probe=(probe(RAN, 1, QuickProbeGap.BUDGET, "long"),)
    )
    for merged in (merge_evidence(older, newer), merge_evidence(newer, older)):
        [kept] = merged.quick_probe
        assert kept.lanes[0].gap is QuickProbeGap.REFUSED
    # Another option choice set's figures sit next to them, never replace them.
    both = merge_evidence(merge_evidence(older, newer), other).quick_probe
    assert [p.option_choices["context"] for p in both] == ["default", "long"]
    # Without a record of its content, a probe is not kept.
    assert not retained(newer, documents.recipe(SINGLE), RAN).quick_probe


def test_the_catalog_shows_the_default_figures_first_and_labels_the_others() -> None:
    probes = [
        probe(RAN, 1, QuickProbeGap.BUSY, "long"),
        probe(RAN, 1, QuickProbeGap.BUDGET),
    ]
    published = published_quick_probe(probes, {"context": "default"})
    assert published is not None
    assert published.standard is not None
    assert published.standard.option_choices == {"context": "default"}
    [variant] = published.variants
    assert variant.non_default_choices == {"context": "long"}
    # Only a non-default choice set measured: no headline figures, the variant shown.
    only = published_quick_probe(probes[:1], {"context": "default"})
    assert only is not None
    assert only.standard is None
    assert published_quick_probe([], {}) is None


def measured_probe(content: str, day: int) -> QuickProbeResult:
    decode = DecodeMeasure(
        output_tokens=512, ttft_ms=80.0, tokens_per_second=50.0, last_token_ms=10300.0
    )
    return result(
        content,
        {"context": "default"},
        datetime(2026, 12, day, tzinfo=UTC),
        [QuickProbeLaneResult(lane=QuickProbeLane.DECODE_CODE, measure=decode)],
    )


def probe_row(quick_probe: QuickProbeResult) -> dict[str, Any]:
    return {
        "step": "quick-probe",
        "status": "measured" if quick_probe.measured else "unmeasured",
        "recipe": KEY,
        "quick_probe": quick_probe.model_dump(mode="json"),
    }


def test_a_probe_cut_short_never_replaces_a_complete_one() -> None:
    complete = measured_probe(RAN, 1)
    cut = result(
        RAN,
        {"context": "default"},
        datetime(2026, 12, 2, tzinfo=UTC),
        [
            *complete.lanes,
            QuickProbeLaneResult(
                lane=QuickProbeLane.TOOL_CALL, gap=QuickProbeGap.ENDED
            ),
        ],
    )
    for left, right in ((complete, cut), (cut, complete)):
        merged = merge_evidence(
            RecipeQualificationEvidence(recipe_key=KEY, quick_probe=(left,)),
            RecipeQualificationEvidence(recipe_key=KEY, quick_probe=(right,)),
        )
        assert merged.quick_probe == (complete,)


def test_a_probe_row_is_evidence_without_a_record_and_unmeasured_ones_are_not() -> None:
    earlier = history_evidence(probe_row(measured_probe(RAN, 1)))
    assert earlier is not None
    assert not earlier.records
    assert earlier.quick_probe[0].content_sha256 == RAN
    # A later probe that measured nothing stays in the results log only: the earlier
    # figures of its key are kept.
    assert history_evidence(probe_row(probe(RAN, 2, QuickProbeGap.BUSY))) is None


# ----------------------------------------------------------------------------- the hold


@pytest.fixture
def gateway():
    gateway = Gateway()
    yield gateway
    gateway.stop()


def rows(tmp_path: Path, step: str) -> list[dict[str, Any]]:
    return [
        row
        for line in (tmp_path / "results.jsonl").read_text().splitlines()
        if (row := json.loads(line)).get("step") == step
    ]


def probing_sweep(tmp_path: Path, gateway: Gateway) -> tuple[Any, Any, Any]:
    detail = documents.recipe(SINGLE).model_dump(mode="json", by_alias=True)
    fake = FakeRecipe("a", memory=10**11, content=RAN, detail=detail)
    sweep, fleet, clock = make_sweep(
        tmp_path, [fake], [FakeModel("m1")], gateway=gateway
    )
    sweep.defs._recipe_apis["a"] = recipe_api(SINGLE, ROOT)
    sweep.executor = ImmediateCatalogExecutor()
    return sweep, fleet, clock


def test_a_passed_lane_is_probed_through_the_gateway_and_keeps_its_pass(
    tmp_path: Path, gateway: Gateway, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(burst, "STAGGER_SECONDS", 0.0)
    sweep, _, _ = probing_sweep(tmp_path, gateway)
    sweep.run()

    [smoke] = rows(tmp_path, "smoke")
    [row] = rows(tmp_path, "quick-probe")
    assert smoke["status"] == "passed"
    assert sweep.state.recipes[KEY]["status"] == "passed"
    measured = QuickProbeResult.model_validate(row["quick_probe"])
    assert measured.content_sha256 == RAN
    # Every option the recipe declares, defaults included, as the launch ran it.
    assert measured.option_choices == documents.recipe(SINGLE).resolve_options()
    assert {item.lane for item in measured.lanes} == chat_plan().lanes
    decode = next(i for i in measured.lanes if i.lane is QuickProbeLane.DECODE_CODE)
    assert isinstance(decode.measure, DecodeMeasure)  # parsed off the real stream
    evidence = sweep.qualification_evidence[KEY]
    assert evidence.quick_probe == (measured,)


class Briefly:
    """Runs each task on its own thread and returns once it is done or has reached a
    lane that blocks (``blocking``): the blocked probe keeps running behind the sweep."""

    def __init__(self) -> None:
        self._waiting: threading.Event | None = None

    def reached(self) -> None:
        waiting = self._waiting
        if waiting is not None:
            waiting.set()

    def submit(self, fn: Any, *args: Any) -> Future[Any]:
        future: Future[Any] = Future()
        settled = self._waiting = threading.Event()
        future.add_done_callback(lambda _: settled.set())

        def work() -> None:
            try:
                future.set_result(fn(*args))
            except BaseException as error:  # noqa: BLE001 - delivered through the future
                future.set_exception(error)

        threading.Thread(target=work, daemon=True).start()
        assert settled.wait(30), "task never settled"
        self._waiting = None
        return future

    def shutdown(self, **_: Any) -> None:
        return


def blocking(executor: Briefly) -> Any:
    """A lane that tells ``executor`` it was reached and answers once the probe stops."""

    def run(plan: ProbePlan, client: Any, budget: Budget) -> list[QuickProbeLaneResult]:
        assert budget.stop is not None
        executor.reached()
        budget.stop.wait(30.0)
        raise ProbeGapError(QuickProbeGap.ENDED, "the lane ended")

    return run


@pytest.mark.parametrize(
    "blocked", [QuickProbeLane.DECODE_CODE, QuickProbeLane.BURST_C4]
)
def test_an_owner_load_ends_the_probe_with_what_it_measured_and_is_admitted(
    tmp_path: Path,
    gateway: Gateway,
    monkeypatch: pytest.MonkeyPatch,
    blocked: QuickProbeLane,
) -> None:
    executor = Briefly()  # the probe still runs when the owner loads
    steps = tuple(
        ProbeStep(step.lanes, blocking(executor)) if blocked in step.lanes else step
        for step in runner.STEPS
    )
    monkeypatch.setattr(runner, "STEPS", steps)
    sweep, fleet, clock = probing_sweep(tmp_path, gateway)
    sweep.executor = executor
    loaded: list[float] = []
    released: list[float] = []
    over_owner: list[Any] = []
    calls_before: list[int] = []

    def owner(at: float) -> None:
        slot = sweep.state.slots.get(KEY)
        phase = slot["phase"] if slot else None
        if phase == "probing" and not loaded:
            loaded.append(at)
            calls_before.append(len(fleet.calls))
            fleet.owner_load(2, 600)
        elif loaded and phase != "probing" and not released:
            released.append(at)
        if loaded and at < loaded[0] + 600:  # the owner's workload is running
            since = fleet.calls[calls_before[0] :]
            over_owner[:] = [c for c in since if c[1][:2] == ("profile", "load")]

    clock.hooks.append(owner)
    sweep.run()

    [row] = rows(tmp_path, "quick-probe")
    assert row["end"] == "preempted"
    lanes = lanes_of(list(QuickProbeResult.model_validate(row["quick_probe"]).lanes))
    if blocked is QuickProbeLane.BURST_C4:  # decode ran before the owner loaded
        assert isinstance(lanes[QuickProbeLane.DECODE_CODE], DecodeMeasure)
        assert row["status"] == "partial"
    else:  # nothing measured: the earlier figures of this key stay as they were
        assert row["status"] == "unmeasured"
        evidence = sweep.qualification_evidence.get(KEY)
        assert evidence is None or not evidence.quick_probe
    assert lanes[blocked] is QuickProbeGap.ENDED
    assert not rows(tmp_path, "requeue")
    assert sweep.state.recipes[KEY]["status"] == "passed"
    # The owner's load is admitted: the probe lets go of the lane at once, and the
    # sweep loads nothing over the owner's workload while it runs.
    assert released
    assert released[0] - loaded[0] < 60
    assert not over_owner


class Unfinished:
    """Takes every task and runs none: a submitted probe stays in flight."""

    def __init__(self) -> None:
        self.submitted: list[tuple[Any, ...]] = []

    def submit(self, fn: Any, *args: Any) -> Future[Any]:
        self.submitted.append(args)
        return Future()

    def shutdown(self, **_: Any) -> None:
        return


def test_a_restarted_sweep_runs_the_probe_again_in_its_time_and_ends_it_after(
    tmp_path: Path, gateway: Gateway, monkeypatch: pytest.MonkeyPatch
) -> None:
    executor = Briefly()
    steps = tuple(
        ProbeStep(step.lanes, blocking(executor))
        if QuickProbeLane.DECODE_CODE in step.lanes
        else step
        for step in runner.STEPS
    )
    monkeypatch.setattr(runner, "STEPS", steps)
    sweep, _, clock = probing_sweep(tmp_path, gateway)
    sweep.executor = executor
    again = Unfinished()
    checked: list[float] = []

    def restart(at: float) -> None:
        slot = sweep.state.slots.get(KEY)
        if not slot or slot["phase"] != "probing" or checked:
            return
        checked.append(at)
        # As a restarted sweep finds it: the lane probing, no worker in this process.
        sweep.probes.pop(KEY).stop.set()
        sweep.executor = again
        sweep._advance_probe(KEY, slot, at + 1)
        assert len(again.submitted) == 1  # planned again and resubmitted
        assert KEY in sweep.probes
        sweep.probes.pop(KEY)  # restarted again, now past the probe's time
        sweep._advance_probe(KEY, slot, at + PROBE_SECONDS + 1)
        assert len(again.submitted) == 1  # not resubmitted: the probe ended

    clock.hooks.append(restart)
    sweep.run()

    assert checked
    [row] = rows(tmp_path, "quick-probe")
    assert row["end"] == "done"
    assert sweep.state.recipes[KEY]["status"] == "passed"

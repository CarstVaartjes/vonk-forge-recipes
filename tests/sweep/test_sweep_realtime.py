"""The realtime smoke: a local socket fake replays the shared exchange vector."""

from __future__ import annotations

import base64
import copy
import json
import threading
from collections.abc import Callable, Generator
from contextlib import contextmanager
from typing import Any

import pytest
from repo_root import ROOT
from websockets.http11 import Response
from websockets.sync.server import ServerConnection, serve

from spark_sweep import smoke
from spark_sweep.smoke import AssertionFailed, HttpConfig

EXAMPLES = ROOT / "contracts/src/vonk_forge_contracts/examples"
VECTOR = json.loads((EXAMPLES / "api-vectors/realtime-exchange.json").read_text())
TEMPLATE = json.loads((ROOT / "qualification/shared.json").read_text())[
    "service_case_templates"
]["RT_VOICE_JFK"]
# Two 100 ms chunks: the vector's two appends.
PCM = bytes(2 * 4800)


def _drop_audio(steps: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [s for s in steps if s["event"]["type"] != "response.output_audio.delta"]


def _failed(steps: list[dict[str, Any]]) -> list[dict[str, Any]]:
    steps = copy.deepcopy(steps)
    for step in steps:
        if step["event"]["type"] == "response.done":
            step["event"]["response"]["status"] = "failed"
    return steps


def _replay(steps: list[dict[str, Any]]) -> Callable[[ServerConnection], None]:
    def handler(connection: ServerConnection) -> None:
        for step in steps:
            event = step["event"]
            if step["from"] == "server":
                connection.send(json.dumps(event))
            else:
                assert json.loads(connection.recv(timeout=5))["type"] == event["type"]

    return handler


@contextmanager
def _gateway(
    handler: Callable[[ServerConnection], None],
    process_request: Callable[[ServerConnection, Any], Response | None] | None = None,
) -> Generator[str]:
    with serve(handler, "127.0.0.1", 0, process_request=process_request) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.socket.getsockname()[1]}/v1"
        finally:
            server.shutdown()
            thread.join(5)


def _case() -> dict[str, Any]:
    return {
        **TEMPLATE,
        "id": "RT_VOICE_JFK",
        "model": "voice",
        "audio": base64.b64encode(PCM).decode("ascii"),
        "timeout_seconds": 5,
    }


def _run(handler: Callable[[ServerConnection], None]) -> dict[str, Any]:
    with _gateway(handler) as base:
        return smoke.run_case(base, _case(), HttpConfig())


def test_the_shared_exchange_passes_and_records_the_first_audio_time() -> None:
    record = _run(_replay(VECTOR["steps"]))
    assert record["audio_seconds"] == 0.5
    assert record["perf"]["ttft_ms"] >= 0
    # The synthetic transcript misses the JFK regexes: information, not a verdict.
    assert [note["ok"] for note in record["quality"]] == [False, False]


def test_a_reply_with_no_audio_fails_the_recipe() -> None:
    with pytest.raises(AssertionFailed) as failed:
        _run(_replay(_drop_audio(VECTOR["steps"])))
    assert failed.value.kind == "speech.audio"


def test_a_failed_response_fails_the_recipe() -> None:
    with pytest.raises(AssertionFailed) as failed:
        _run(_replay(_failed(VECTOR["steps"])))
    assert failed.value.kind == "path.equals"


def test_a_close_before_session_created_is_transport_not_a_verdict() -> None:
    with pytest.raises(smoke.TRANSPORT_ERRORS) as closed:
        _run(lambda connection: connection.close(1011))
    failure = smoke._transport_failure(closed.value, "RT_VOICE_JFK", HttpConfig())
    assert failure.klass == "smoke-timeout"
    assert failure.evidence["case"] == "RT_VOICE_JFK"


def test_a_close_after_session_created_is_transport_not_a_verdict() -> None:
    def drain(connection: ServerConnection) -> None:
        connection.send(json.dumps(VECTOR["steps"][0]["event"]))
        connection.recv(timeout=5)
        connection.close(1001)

    with pytest.raises(smoke.TRANSPORT_ERRORS) as closed:
        _run(drain)
    failure = smoke._transport_failure(closed.value, "RT_VOICE_JFK", HttpConfig())
    assert failure.klass == "smoke-timeout"


@pytest.mark.parametrize(
    ("status", "klass"),
    [(503, "smoke-busy"), (401, "client-authorization-refusal")],
)
def test_a_refused_upgrade_keeps_its_http_class(status: int, klass: str) -> None:
    def refuse(connection: ServerConnection, request: Any) -> Response:
        return connection.respond(status, "refused\n")

    with (
        _gateway(_replay([]), refuse) as base,
        pytest.raises(smoke.TRANSPORT_ERRORS) as refused,
    ):
        smoke.run_case(base, _case(), HttpConfig())
    failure = smoke._transport_failure(refused.value, "RT_VOICE_JFK", HttpConfig())
    assert failure.klass == klass

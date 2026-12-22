"""The Clef 2 tessera front relays tessera and completes its native decision answers.

One in-process relay against a loopback stub tessera: a 200 ``/v1/systemone``
answer in tessera v0.8.0's joint shape (``frontend/routes/src/decide.rs``: a bare
``noul``, four-place probabilities, ``output_tokens`` 0) comes back as a valid
platform decision, a refusal comes back byte for byte, no upstream is a 503, and
a body the relay refuses is never read as the next request.
"""

from __future__ import annotations

import http.client
import importlib.util
import json
import socket
import sys
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import ModuleType

import pytest
from repo_root import ROOT

from vonk_forge_contracts.systemone import (
    SystemOneRequest,
    SystemOneResponse,
    validate_decision_result,
)

FRONT = ROOT / "adapters/llm/kindlingai-tessera-clef2-single/systemone_front.py"

REQUEST = {
    "model": "clef-2",
    "state": "Write a Python function that merges two sorted lists.",
    "questions": {
        "kind": {
            "type": "choice",
            "criteria": {"code": "Code", "math": "Maths", "chat": "Else"},
        },
        "reasoning": {"type": "noul"},
        "difficulty": {"type": "score", "criteria": ["easy", "medium", "hard"]},
    },
}
# Rounded mass 0.9999 and 1.0001: the contract's 1e-5 sum check fails without renormalising.
NATIVE = {
    "model": "clef-2",
    "answers": {
        "kind": {
            "type": "choice",
            "choice": "code",
            "confidence": 0.9333,
            "probabilities": {"code": 0.9333, "math": 0.0333, "chat": 0.0333},
        },
        "reasoning": {"type": "noul", "noul": 0.6412},
        "difficulty": {
            "type": "score",
            "score": 0.8001,
            "confidence": 0.5667,
            "legend": {"0": "easy", "1": "medium", "2": "hard"},
            "probabilities": {"0": 0.3167, "1": 0.5667, "2": 0.1167},
        },
    },
    "usage": {"input_tokens": 212, "output_tokens": 0},
}
REFUSED = b'{"error":{"message":"images: this model reads text and its own questions"}}'


class Tessera(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def do_POST(self) -> None:
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        status, body = (
            (422, REFUSED)
            if "images" in request
            else (200, json.dumps(NATIVE).encode())
        )
        self.send_response(status)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: object) -> None:
        pass


def _free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


@pytest.fixture
def front(monkeypatch: pytest.MonkeyPatch) -> Iterator[tuple[ModuleType, int]]:
    # The front imports the shared completion by name, as it does in the image.
    monkeypatch.syspath_prepend(str(ROOT / "adapters/_shared"))
    spec = importlib.util.spec_from_file_location("clef2_systemone_front", FRONT)
    assert spec
    assert spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module.TesseraRelay, "upstream", ("127.0.0.1", _free_port()))
    server = sys.modules["systemone_relay"].Front(("127.0.0.1", 0), module.TesseraRelay)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield module, server.server_address[1]
    server.shutdown()
    server.server_close()


def _post(port: int, body: dict[str, object]) -> tuple[int, bytes]:
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    try:
        connection.request("POST", "/v1/systemone", body=json.dumps(body).encode())
        answer = connection.getresponse()
        return answer.status, answer.read()
    finally:
        connection.close()


def test_relay_completes_decisions_relays_refusals_and_waits_for_tessera(
    front: tuple[ModuleType, int],
) -> None:
    module, port = front
    assert _post(port, REQUEST)[0] == 503

    tessera = ThreadingHTTPServer(module.TesseraRelay.upstream, Tessera)
    threading.Thread(target=tessera.serve_forever, daemon=True).start()
    try:
        status, body = _post(port, REQUEST)
        assert status == 200
        validate_decision_result(
            SystemOneRequest.model_validate(REQUEST),
            SystemOneResponse.model_validate_json(body),
        )
        assert _post(port, {**REQUEST, "images": ["data:,"]}) == (422, REFUSED)
    finally:
        tessera.shutdown()
        tessera.server_close()


def test_a_refused_body_is_not_read_as_the_next_request(
    front: tuple[ModuleType, int],
) -> None:
    _, port = front
    with socket.create_connection(("127.0.0.1", port), timeout=10) as connection:
        connection.sendall(
            b"POST /v1/systemone HTTP/1.1\r\nHost: front\r\n"
            b"Transfer-Encoding: chunked\r\n\r\n"
            b"GET /health HTTP/1.1\r\nHost: front\r\n\r\n"
        )
        connection.shutdown(socket.SHUT_WR)
        received = b""
        while chunk := connection.recv(65536):
            received += chunk
    assert received.startswith(b"HTTP/1.1 411")
    assert received.count(b"HTTP/1.1 ") == 1

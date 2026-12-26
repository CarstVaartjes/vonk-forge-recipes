"""The SparkScore front takes the creator's launch and speaks the platform's decision API.

A stub serve.py ends in the creator's ``os.execvpe``, and a loopback stub engine answers in Glitter's
shapes (a bare ``noul``, ``models[].name``): the launch keeps the creator's flags, a decision and the model
list come back in the platform's shapes, a refusal comes back byte for byte, no engine is a 503, and a body
the relay refuses is never read as the next request.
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
from pathlib import Path
from types import ModuleType

import pytest
from repo_root import ROOT

from vonk_forge_contracts.systemone import (
    SystemOneRequest,
    SystemOneResponse,
    validate_decision_result,
)

FRONT = ROOT / "adapters/llm/enntity-glitter-sparkscore/sparkscore_front.py"

REQUEST = {
    "model": "sparkscore-d3",
    "state": "Write a Python function that merges two sorted lists.",
    "questions": {
        "kind": {"type": "choice", "criteria": {"code": "Code", "math": "Maths"}},
        "reasoning": {"type": "noul"},
        "difficulty": {"type": "score", "criteria": ["easy", "medium", "hard"]},
    },
}
# Glitter's own confidence formulas (server.cpp, sparkscore.cpp), not the largest probability.
NATIVE = {
    "model": "sparkscore-d3",
    "answers": {
        "kind": {
            "type": "choice",
            "choice": "code",
            "confidence": 0.86,
            "probabilities": {"code": 0.93, "math": 0.07},
        },
        "reasoning": {"type": "noul", "noul": 0.6412},
        "difficulty": {
            "type": "score",
            "score": 0.8,
            "confidence": 0.3501,
            "legend": {"0": "easy", "1": "medium", "2": "hard"},
            "probabilities": {"0": 0.3167, "1": 0.5666, "2": 0.1167},
        },
    },
    "usage": {"input_tokens": 212, "output_tokens": 0},
}
REFUSED = b'{"detail":[{"loc":["body","model"],"msg":"unknown model: x"}]}'

SERVE = """
import argparse, os, sys
def main():
    parser = argparse.ArgumentParser()
    for name in ("--checkpoint", "--model", "--pack-dir", "--port"):
        parser.add_argument(name)
    args = parser.parse_args()
    if not os.path.isdir(args.model):
        return 2
    pack = os.path.join(args.pack_dir, args.checkpoint + "-w4a4")
    command = ["glitter", "serve-sparkscore", "--model", pack, "--host", "0.0.0.0", "--port", args.port, "--packs", "8"]
    os.execvpe(command[0], command, {**os.environ, "CREATOR": "1"})
"""


class Engine(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def _send(self, status: int, body: bytes) -> None:
        self.send_response(status)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        self._send(200, b'{"models":[{"name":"sparkscore-d3"},{"name":"jev-latest"}]}')

    def do_POST(self) -> None:
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        known = request["model"] == "sparkscore-d3"
        self._send(*((200, json.dumps(NATIVE).encode()) if known else (422, REFUSED)))

    def log_message(self, format: str, *args: object) -> None:
        pass


@pytest.fixture
def front(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    # The front imports the shared completion by name, as it does in the image.
    monkeypatch.syspath_prepend(str(ROOT / "adapters/_shared"))
    spec = importlib.util.spec_from_file_location("sparkscore_front", FRONT)
    assert spec
    assert spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def served(front: ModuleType, monkeypatch: pytest.MonkeyPatch) -> Iterator[int]:
    # Nothing answers on a privileged port: the engine is not there yet.
    monkeypatch.setattr(front.SparkScoreRelay, "upstream", ("127.0.0.1", 1))
    server = sys.modules["systemone_relay"].Front(
        ("127.0.0.1", 0), front.SparkScoreRelay
    )
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server.server_address[1]
    server.shutdown()
    server.server_close()


def _ask(
    port: int, method: str, path: str, body: dict[str, object] | None = None
) -> tuple[int, bytes]:
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    try:
        connection.request(method, path, body=json.dumps(body) if body else None)
        answer = connection.getresponse()
        return answer.status, answer.read()
    finally:
        connection.close()


def _raw(port: int, request: bytes) -> bytes:
    """Everything the relay sends on one connection until it closes it."""
    with socket.create_connection(("127.0.0.1", port), timeout=10) as connection:
        connection.sendall(request)
        received = b""
        while chunk := connection.recv(65536):
            received += chunk
        return received


def test_the_engine_runs_the_creators_command_with_the_platforms_values_last(
    front: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    serve = tmp_path / "serve.py"
    serve.write_text(SERVE)
    monkeypatch.setattr(front, "SERVE", serve)

    command, environment = front.creator_launch(str(tmp_path), "/cache")
    placed = front.engine_command(command, 32768, 16)

    assert placed[:4] == [
        "glitter",
        "serve-sparkscore",
        "--model",
        "/cache/d3-ultra-nvfp4-w4a4",
    ]
    assert environment["CREATOR"] == "1"
    # The engine keeps the last value of a repeated flag.
    values = dict(zip(placed[2::2], placed[3::2], strict=True))
    assert values == {
        "--model": "/cache/d3-ultra-nvfp4-w4a4",
        "--host": "127.0.0.1",
        "--port": "8015",
        "--packs": "8",
        "--per-question-context": "32768",
        "--max-concurrent": "16",
        "--max-body-bytes": "33554432",
    }

    with pytest.raises(SystemExit) as refused:
        front.creator_launch(str(tmp_path / "missing"), "/cache")
    assert refused.value.code == 2


def test_the_relay_answers_in_the_platforms_shapes(
    front: ModuleType, served: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert _ask(served, "GET", "/health")[0] == 503

    engine = ThreadingHTTPServer(("127.0.0.1", 0), Engine)
    monkeypatch.setattr(front.SparkScoreRelay, "upstream", engine.server_address)
    threading.Thread(target=engine.serve_forever, daemon=True).start()
    try:
        status, body = _ask(served, "POST", "/v1/systemone", REQUEST)
        assert status == 200
        validate_decision_result(
            SystemOneRequest.model_validate(REQUEST),
            SystemOneResponse.model_validate_json(body),
        )
        status, body = _ask(served, "GET", "/v1/models")
        assert status == 200
        assert [model["id"] for model in json.loads(body)["data"]] == [
            "sparkscore-d3",
            "jev-latest",
        ]
        unknown = {**REQUEST, "model": "x"}
        assert _ask(served, "POST", "/v1/systemone", unknown) == (422, REFUSED)

        head = b"POST /v1/systemone HTTP/1.1\r\nHost: front\r\n"
        smuggled = b"GET /v1/models HTTP/1.1\r\nHost: front\r\n\r\n"
        length = b"Content-Length: %d\r\n\r\n"
        for refused, status in (
            (b"Transfer-Encoding: chunked\r\n\r\n" + smuggled, b"411"),
            (b"Content-Encoding: gzip\r\n" + length % len(smuggled) + smuggled, b"415"),
        ):
            answer = _raw(served, head + refused)
            assert answer.startswith(b"HTTP/1.1 " + status)
            assert answer.count(b"HTTP/1.1 ") == 1
        # The client sends the whole body before it reads, and still gets the answer.
        large = {"state": "x" * front.MAX_BODY_BYTES}
        assert _ask(served, "POST", "/v1/systemone", large)[0] == 413
    finally:
        engine.shutdown()
        engine.server_close()

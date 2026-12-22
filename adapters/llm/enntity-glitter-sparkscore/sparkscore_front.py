# SPDX-License-Identifier: Apache-2.0
"""Serve Enntity's SparkScore (d3-ultra on the Glitter engine) through the platform's decision API.

The image's own entrypoint, the creator's /opt/sparkscore/serve.py, packs the checkpoint once into a
Glitter bundle and execs ``glitter serve-sparkscore`` with the flags of its checkpoints.json. This front
runs that main() unchanged up to its exec, starts the engine it names on a loopback port and listens on
the served address itself, because two of the engine's answers have another shape than the platform's:

* ``POST /v1/systemone`` is Cloudflare's native shape (a ``noul`` answer holds only its probability; no
  ``id``, ``object`` or ``diagnostics``): a 200 answer is completed by decision_response.platform_response;
* ``GET /v1/models`` lists ``models[].name``: a 200 answer becomes OpenAI's ``data[].id``.

Every other request and answer is relayed as it is. The engine takes the last value of a repeated flag, so
the platform's values follow the creator's: ``--host`` (loopback), ``--per-question-context`` (the recipe's
``--max-model-len``) and ``--max-concurrent``. While the engine loads, the relay answers 503. The front exits
with the engine's exit status and passes SIGTERM and SIGINT on to it.

``--check`` (the image build) runs the creator's main() on an empty checkpoint whose bundle counts as packed,
so an image whose serve.py no longer ends in that exec fails to build.
"""

from __future__ import annotations

import argparse
import http.client
import importlib.util
import json
import os
import signal
import subprocess
import sys
import tempfile
import threading
import types
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from decision_response import platform_response

SERVE = Path("/opt/sparkscore/serve.py")
MODEL = "/models"
CHECKPOINT = "d3-ultra-nvfp4"
SYSTEMONE = "/v1/systemone"
MODELS = "/v1/models"
# The creator's port: the image's health check asks it.
UPSTREAM = ("127.0.0.1", 8015)
# A decision on the longest prompt takes seconds; this only bounds a hung engine.
UPSTREAM_TIMEOUT_SECONDS = 600
# Connection-scoped headers (RFC 9110 section 7.6.1) and those this hop rewrites.
NOT_RELAYED = frozenset(
    {
        "connection",
        "content-length",
        "date",
        "host",
        "keep-alive",
        "proxy-connection",
        "server",
        "te",
        "trailer",
        "transfer-encoding",
        "upgrade",
    }
)


def creator_launch(model: str, packs: str) -> tuple[list[str], dict[str, str]]:
    """The command and environment the creator's main() execs, after it packed the checkpoint."""
    spec = importlib.util.spec_from_file_location("serve", SERVE)
    assert spec is not None and spec.loader is not None
    creator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(creator)
    launch: list[tuple[list[str], dict[str, str]]] = []

    def execvpe(_file: str, command: list[str], environment: dict[str, str]) -> None:
        launch.append((list(command), dict(environment)))

    creator.os = types.SimpleNamespace(**{**vars(os), "execvpe": execvpe})
    # The creator's argparse reads the interpreter's own argv.
    argv = sys.argv
    sys.argv = [
        str(SERVE), "--checkpoint", CHECKPOINT, "--model", model,
        "--pack-dir", packs, "--port", str(UPSTREAM[1]),
    ]
    try:
        status = creator.main()
    finally:
        sys.argv = argv
    if not launch:
        raise SystemExit(status or "the creator's serve.py ended without starting the engine")
    return launch[0]


def complete(path: str, request: bytes, native: bytes) -> bytes:
    """The engine's 200 answer in the platform's shape, where the two differ."""
    answer = json.loads(native)
    if path == MODELS:
        completed = {
            "object": "list",
            "data": [
                {"id": model["name"], "object": "model", "created": 0, "owned_by": "sparkscore"}
                for model in answer["models"]
            ],
        }
    else:
        completed = platform_response(json.loads(request), answer)
    return json.dumps(completed).encode()


class Relay(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def _answer(self, status: int, body: bytes, headers: list[tuple[str, str]]) -> None:
        self.send_response(status)
        for name, value in headers:
            if name.lower() not in NOT_RELAYED:
                self.send_header(name, value)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _refuse(self, status: int, message: str) -> None:
        self.log_error("%s %s: %d %s", self.command, self.path, status, message)
        body = json.dumps({"error": {"message": message}}).encode()
        self._answer(status, body, [("Content-Type", "application/json")])

    def _relay(self) -> None:
        if "chunked" in self.headers.get("Transfer-Encoding", "").lower():
            self._refuse(411, "send the request body with a Content-Length")
            return
        if "Content-Encoding" in self.headers:
            self._refuse(415, "send the request body uncompressed")
            return
        body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        headers = {name: value for name, value in self.headers.items() if name.lower() not in NOT_RELAYED}
        engine = http.client.HTTPConnection(*UPSTREAM, timeout=UPSTREAM_TIMEOUT_SECONDS)
        try:
            engine.request(self.command, self.path, body=body or None, headers=headers)
            answer = engine.getresponse()
            status, payload, answer_headers = answer.status, answer.read(), answer.getheaders()
        except ConnectionRefusedError:
            self._refuse(503, "the engine is loading")
            return
        except TimeoutError:
            self._refuse(504, f"the engine gave no answer in {UPSTREAM_TIMEOUT_SECONDS} s")
            return
        except (OSError, http.client.HTTPException) as error:
            self._refuse(502, f"engine answer unreadable: {error}")
            return
        finally:
            engine.close()
        path = self.path.partition("?")[0]
        if status == 200 and (self.command, path) in {("POST", SYSTEMONE), ("GET", MODELS)}:
            try:
                payload = complete(path, body, payload)
            except (ValueError, KeyError, TypeError, AttributeError) as error:
                self._refuse(502, f"engine answer could not be completed: {error!r}")
                return
        self._answer(status, payload, answer_headers)

    do_GET = do_POST = do_PUT = do_DELETE = _relay

    def log_request(self, code: int | str = "-", size: int | str = "-") -> None:
        """The relay keeps no access log."""


class Front(ThreadingHTTPServer):
    # The default backlog of 5 is below the sixteen requests the engine takes at once.
    request_queue_size = 64


def engine_command(command: list[str], context: int, concurrency: int) -> list[str]:
    return [
        *command,
        "--host", UPSTREAM[0],
        "--per-question-context", str(context),
        "--max-concurrent", str(concurrency),
    ]


def check() -> int:
    with tempfile.TemporaryDirectory() as scratch:
        model, bundle = Path(scratch, "model"), Path(scratch, "packs", f"{CHECKPOINT}-w4a4")
        model.mkdir()
        bundle.mkdir(parents=True)
        (model / "config.json").write_text("{}")
        for name in ("sparkle.json", ".packed"):
            (bundle / name).write_text("{}")
        command, _ = creator_launch(str(model), str(bundle.parent))
    if command[:4] != ["glitter", "serve-sparkscore", "--model", str(bundle)]:
        raise SystemExit(f"the creator starts another engine command: {command}")
    print("engine:", *command)
    return 0


def main(arguments: list[str]) -> int:
    if arguments == ["--check"]:
        return check()
    parser = argparse.ArgumentParser(prog="pytorch-server")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--max-model-len", type=int, required=True)
    parser.add_argument("--max-concurrent", type=int, required=True)
    args = parser.parse_args(arguments)

    # A stop while packing ends the packer too (subprocess.call kills its child on an exception).
    signal.signal(signal.SIGTERM, lambda signum, _frame: sys.exit(128 + signum))
    packs = os.path.join(os.environ.get("XDG_CACHE_HOME", "/outputs/cache"), "sparkscore")
    command, environment = creator_launch(MODEL, packs)

    server = Front((args.host, args.port), Relay)
    engine = subprocess.Popen(
        engine_command(command, args.max_model_len, args.max_concurrent), env=environment
    )

    def stop(signum: int, _frame: object) -> None:
        engine.send_signal(signum)

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    status = engine.wait()
    return 128 - status if status < 0 else status


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

# SPDX-License-Identifier: Apache-2.0
"""Relay a decision engine on loopback and complete its answers into the platform's shape.

An adapter subclasses ``Relay`` with its engine's address, body limit and completions, and calls ``run`` with
the engine's command. Every request and answer is relayed as it is; only a 200 answer to a ``(method, path)``
of ``completions`` is rewritten. While the engine loads, the relay answers 503. Every refusal is logged and
closes the connection, because the refused request's body may still be on it and would be read as the next
request.
"""

from __future__ import annotations

import http.client
import json
import signal
import socket
import subprocess
import threading
import time
from collections.abc import Callable, Mapping
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from decision_response import platform_response

# A decision on the longest prompt takes seconds; this only bounds a hung engine.
UPSTREAM_TIMEOUT_SECONDS = 600
# How long a refused client may keep sending before its connection is closed on it (RFC 9112 section 9.6).
LINGER_SECONDS = 10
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


def complete_decision(request: bytes, native: bytes) -> bytes:
    """A native SystemOne 200 body, completed into the platform's decision response."""
    return json.dumps(platform_response(json.loads(request), json.loads(native))).encode()


class Relay(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    upstream: tuple[str, int]
    max_body_bytes: int
    # Request body and the engine's 200 body to the served body, by method and path.
    completions: Mapping[tuple[str, str], Callable[[bytes, bytes], bytes]]

    def _answer(self, status: int, body: bytes, headers: list[tuple[str, str]]) -> None:
        self.send_response(status)
        for name, value in headers:
            if name.lower() not in NOT_RELAYED:
                self.send_header(name, value)
        if self.close_connection:
            self.send_header("Connection", "close")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _refuse(self, status: int, message: str) -> None:
        self.log_error("%s %s: %d %s", self.command, self.path, status, message)
        self.close_connection = True
        body = json.dumps({"error": {"message": message}}).encode()
        self._answer(status, body, [("Content-Type", "application/json")])
        self._discard()

    def _discard(self) -> None:
        """Drop what the client still sends: closing on unread bytes resets it before it reads the answer."""
        deadline = time.monotonic() + LINGER_SECONDS
        try:
            self.connection.shutdown(socket.SHUT_WR)
            self.connection.settimeout(LINGER_SECONDS)
            while time.monotonic() < deadline and self.rfile.read1(65536):
                pass
        except OSError:
            pass  # The client is gone or silent; the connection closes either way.

    def _relay(self) -> None:
        length = self.headers.get("Content-Length") or "0"
        if "Transfer-Encoding" in self.headers:
            self._refuse(411, "send the request body with a Content-Length")
            return
        if "Content-Encoding" in self.headers:
            self._refuse(415, "send the request body uncompressed")
            return
        if not length.isdecimal():
            self._refuse(400, "Content-Length is not a number")
            return
        if int(length) > self.max_body_bytes:
            self._refuse(413, f"the request body exceeds {self.max_body_bytes} bytes")
            return
        body = self.rfile.read(int(length))
        headers = {name: value for name, value in self.headers.items() if name.lower() not in NOT_RELAYED}
        engine = http.client.HTTPConnection(*self.upstream, timeout=UPSTREAM_TIMEOUT_SECONDS)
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
        complete = self.completions.get((self.command, self.path.partition("?")[0]))
        if complete is not None and status == 200:
            try:
                payload = complete(body, payload)
            except (ValueError, KeyError, TypeError, AttributeError) as error:
                self._refuse(502, f"engine answer could not be completed: {error!r}")
                return
        self._answer(status, payload, answer_headers)

    do_GET = do_POST = do_PUT = do_DELETE = _relay

    def log_request(self, code: int | str = "-", size: int | str = "-") -> None:
        """The relay keeps no access log."""


class Front(ThreadingHTTPServer):
    # The default backlog of 5 is below the requests an engine takes at once.
    request_queue_size = 64


def run(
    command: list[str], environment: dict[str, str], address: tuple[str, int], relay: type[Relay]
) -> int:
    """Start the engine, relay it on ``address``, pass SIGTERM and SIGINT on, and return its exit status."""
    server = Front(address, relay)
    engine = subprocess.Popen(command, env=environment)

    def stop(signum: int, _frame: object) -> None:
        engine.send_signal(signum)

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    status = engine.wait()
    return 128 - status if status < 0 else status

# SPDX-License-Identifier: Apache-2.0
"""Serve tessera's Clef-2 decisions in the platform's decision response.

tessera v0.8.0 answers ``POST /v1/systemone`` for Clef-2 on its joint path
(``frontend/routes/src/decide.rs``, ``joint_decide``) with ``model``, ``answers``
and ``usage`` only: a ``noul`` answer is ``{"type": "noul", "noul": p}`` and
the choice and score answers carry probabilities rounded to four places. That is
Cloudflare's own SystemOne shape, the one clef-flash-fp8-transformers-single
completes with ``decision_response.platform_response``; this front applies the
same completion here.

The front listens on the served address and runs the creator's launch (the
unchanged ``tessera-serve`` wrapper, with every other argument) on a loopback
port. It relays every request and answer byte for byte; only a 200 answer to
``POST /v1/systemone`` is completed, and a chunked request body (the gateway
sends a Content-Length) is refused with 411. While tesserax loads, the relay
answers 503, so ``/health`` stays unhealthy until tessera is up; every refusal
(411, 502, 503, 504) is logged with its reason. The front exits with tesserax's
exit status, and passes SIGTERM and SIGINT on to it.
"""

from __future__ import annotations

import http.client
import json
import signal
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from decision_response import platform_response

# The creator's launch, the unchanged placement wrapper; this front owns /opt/vonk/bin/tessera-serve.
WRAPPER = "/opt/vonk/libexec/tessera-serve"
SYSTEMONE = "/v1/systemone"
UPSTREAM = ("127.0.0.1", 18080)
# A decision on the longest prompt takes seconds; this only bounds a hung upstream.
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


def complete(request: bytes, native: bytes) -> bytes:
    """tessera's 200 SystemOne body, completed into the platform's decision response."""
    return json.dumps(platform_response(json.loads(request), json.loads(native))).encode()


def served_address(arguments: list[str]) -> tuple[str, int, list[str]]:
    """The served ``--host`` and ``--port``, and every other argument, in order."""
    values = {"--host": "0.0.0.0", "--port": "8080"}
    rest: list[str] = []
    index = 0
    while index < len(arguments):
        name, equals, value = arguments[index].partition("=")
        if name in values and equals:
            values[name] = value
        elif name in values and index + 1 < len(arguments):
            index += 1
            values[name] = arguments[index]
        else:
            rest.append(arguments[index])
        index += 1
    return values["--host"], int(values["--port"]), rest


def _error(message: str) -> bytes:
    return json.dumps({"error": {"message": message}}).encode()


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
        self._answer(status, _error(message), [("Content-Type", "application/json")])

    def _relay(self) -> None:
        if "chunked" in self.headers.get("Transfer-Encoding", "").lower():
            self._refuse(411, "send the request body with a Content-Length")
            return
        body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        headers = {
            name: value
            for name, value in self.headers.items()
            if name.lower() not in NOT_RELAYED and name.lower() != "accept-encoding"
        }
        headers["Accept-Encoding"] = "identity"
        upstream = http.client.HTTPConnection(*UPSTREAM, timeout=UPSTREAM_TIMEOUT_SECONDS)
        try:
            upstream.request(self.command, self.path, body=body or None, headers=headers)
            answer = upstream.getresponse()
            status, payload, answer_headers = answer.status, answer.read(), answer.getheaders()
        except ConnectionRefusedError:
            self._refuse(503, "tessera is loading")
            return
        except TimeoutError:
            self._refuse(504, f"tessera gave no answer in {UPSTREAM_TIMEOUT_SECONDS} s")
            return
        except (OSError, http.client.HTTPException) as error:
            self._refuse(502, f"tessera answer unreadable: {error}")
            return
        finally:
            upstream.close()
        if self.command == "POST" and self.path.partition("?")[0] == SYSTEMONE and status == 200:
            try:
                payload = complete(body, payload)
            except (ValueError, KeyError, TypeError, AttributeError) as error:
                self._refuse(502, f"tessera decision answer could not be completed: {error!r}")
                return
        self._answer(status, payload, answer_headers)

    do_GET = do_POST = do_PUT = do_PATCH = do_DELETE = do_OPTIONS = _relay

    def log_request(self, code: int | str = "-", size: int | str = "-") -> None:
        """tesserax logs each request; the relay keeps no access log of its own."""


class Front(ThreadingHTTPServer):
    # The default backlog of 5 is below the eight slots a client may fill at once.
    request_queue_size = 64


def main(arguments: list[str]) -> int:
    host, port, rest = served_address(arguments)
    server = Front((host, port), Relay)
    child = subprocess.Popen(
        [WRAPPER, *rest, "--host", UPSTREAM[0], "--port", str(UPSTREAM[1])]
    )

    def stop(signum: int, _frame: object) -> None:
        child.send_signal(signum)

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    status = child.wait()
    return 128 - status if status < 0 else status


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

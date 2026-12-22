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
port. The relay itself is systemone_relay: only a 200 answer to ``POST
/v1/systemone`` is completed. The front exits with tesserax's exit status.
"""

from __future__ import annotations

import os
import sys

from systemone_relay import Relay, complete_decision, run

# The creator's launch, the unchanged placement wrapper; this front owns /opt/vonk/bin/tessera-serve.
WRAPPER = "/opt/vonk/libexec/tessera-serve"
UPSTREAM = ("127.0.0.1", 18080)
# tessera 0.8.18's request body limit (frontend/http/src/lib.rs, Limits::default); it has no flag for another.
MAX_BODY_BYTES = 32 * 1024 * 1024


class TesseraRelay(Relay):
    upstream = UPSTREAM
    max_body_bytes = MAX_BODY_BYTES
    completions = {("POST", "/v1/systemone"): complete_decision}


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


def main(arguments: list[str]) -> int:
    host, port, rest = served_address(arguments)
    command = [WRAPPER, *rest, "--host", UPSTREAM[0], "--port", str(UPSTREAM[1])]
    return run(command, dict(os.environ), (host, port), TesseraRelay)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

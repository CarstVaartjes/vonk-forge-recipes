# SPDX-License-Identifier: Apache-2.0
"""Serve tu95's OpenJev (Qwen4-35B-A3B) through the platform's decision API.

The creator's openjev_server.py runs unchanged on a loopback port with its own adapter; this front listens on the
served address (systemone_relay). A 200 answer of ``POST /v1/systemone`` is completed by decision_response, after two
fields the engine gives in another form are set: ``noul`` is the yes/no verdict and the platform wants its probability;
a score's ``legend`` names the prompt's option codes and the platform wants the levels asked for.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

from decision_response import platform_response
from systemone_relay import Relay, run

SERVER = "/opt/openjev/python/openjev_server.py"
ADAPTER = "/opt/openjev/qwen4_openjev_final.safetensors"
MODEL = "/models"
# The adapter was trained on the base with this delta added; without it the server loads the plain base and says nothing.
SWIFT_DELTA = "/models/swift-delta/swift-deltas-qwen4.npz"
# The creator's port.
UPSTREAM = ("127.0.0.1", 8091)
# The engine reads a body of any length; its prompt never holds more than --max-tokens of it.
MAX_BODY_BYTES = 32 * 1024 * 1024


def complete(body: bytes, native_body: bytes) -> bytes:
    request, native = json.loads(body), json.loads(native_body)
    for name, answer in native["answers"].items():
        if answer["type"] == "noul":
            answer["noul"] = answer["probabilities"]["yes"]
        elif answer["type"] == "score":
            answer["legend"] = {str(i): str(level) for i, level in enumerate(request["questions"][name]["criteria"])}
    return json.dumps(platform_response(request, native)).encode()


class OpenJevRelay(Relay):
    upstream = UPSTREAM
    max_body_bytes = MAX_BODY_BYTES
    completions = {("POST", "/v1/systemone"): complete}


def engine_command(max_tokens: int) -> list[str]:
    return [
        sys.executable, SERVER,
        "--model-dir", MODEL,
        "--adapter", ADAPTER,
        "--swift-delta", SWIFT_DELTA,
        "--max-tokens", str(max_tokens),
        "--host", UPSTREAM[0],
        "--port", str(UPSTREAM[1]),
    ]


def main(arguments: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="pytorch-server")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--max-model-len", type=int, required=True)
    args = parser.parse_args(arguments)
    return run(engine_command(args.max_model_len), dict(os.environ), (args.host, args.port), OpenJevRelay)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

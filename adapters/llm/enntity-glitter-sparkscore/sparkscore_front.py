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
``--max-model-len``), ``--max-concurrent`` and ``--max-body-bytes``. The relay itself is systemone_relay.

``--check`` (the image build) runs the creator's main() on an empty checkpoint whose bundle counts as packed,
so an image whose serve.py no longer ends in that exec fails to build.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import signal
import sys
import tempfile
import types
from pathlib import Path

from systemone_relay import Relay, complete_decision, run

SERVE = Path("/opt/sparkscore/serve.py")
MODEL = "/models"
CHECKPOINT = "d3-ultra-nvfp4"
# The creator's port: the image's health check asks it.
UPSTREAM = ("127.0.0.1", 8015)
# The creator's request body limit; the engine gets it and the relay refuses a larger body with 413.
MAX_BODY_BYTES = 32 * 1024 * 1024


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


def list_models(_request: bytes, native: bytes) -> bytes:
    """The engine's ``models[].name`` list as OpenAI's ``data[].id``."""
    data = [
        {"id": model["name"], "object": "model", "created": 0, "owned_by": "sparkscore"}
        for model in json.loads(native)["models"]
    ]
    return json.dumps({"object": "list", "data": data}).encode()


class SparkScoreRelay(Relay):
    upstream = UPSTREAM
    max_body_bytes = MAX_BODY_BYTES
    completions = {("POST", "/v1/systemone"): complete_decision, ("GET", "/v1/models"): list_models}


def engine_command(command: list[str], context: int, concurrency: int) -> list[str]:
    return [
        *command,
        "--host", UPSTREAM[0],
        "--per-question-context", str(context),
        "--max-concurrent", str(concurrency),
        "--max-body-bytes", str(MAX_BODY_BYTES),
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

    placed = engine_command(command, args.max_model_len, args.max_concurrent)
    return run(placed, environment, (args.host, args.port), SparkScoreRelay)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

#!/usr/bin/env python3
"""Fail closed if our packaging of the MiniCPM5 15B-A2.5B EXL3 image is incomplete.

Only files we ship, the engine's importability and one request through FastAPI
are checked; upstream behaviour is not. The fork checks mirror upstream's
verify_runtime (env.sh): a stock exllamav3 wheel left in the environment lacks
these symbols, the MiniCPM5MoEForCausalLM architecture, the DSpark drafter and
the MINICPM5_GRAPH module. The build runs without a GPU, so only the compiled
extension is imported and torch.cuda is not asked; the Python sources are read
as text.
"""

import asyncio
import importlib.metadata
import importlib.util
import os
import re
from pathlib import Path

from fastapi import FastAPI

required = (
    "/opt/tabbyAPI/main.py",
    "/opt/vonk/tabby-config.yml",
    "/opt/vonk/bin/exllamav3-serve",
)
missing = [path for path in required if not Path(path).is_file()]
if missing:
    raise SystemExit(f"incomplete EXL3 runtime: {missing}")
if not os.access("/opt/vonk/bin/exllamav3-serve", os.X_OK):
    raise SystemExit("/opt/vonk/bin/exllamav3-serve is not executable")

try:
    # torch first: the compiled extension needs libc10/libtorch already loaded.
    import torch  # noqa: F401, I001
    import exllamav3_ext as ext
    import uvloop  # noqa: F401
    from tokenizers import Tokenizer
except Exception as exc:  # pragma: no cover - exercised by image build
    raise SystemExit(f"incomplete EXL3 runtime: {exc}") from exc

absent = [name for name in ("CoopMK", "MoeRow") if not hasattr(ext, name)]
if absent:
    raise SystemExit(f"exllamav3 is not the vcruz305 MiniCPM5 fork build; missing symbols: {absent}")
# The engine calls both when it loads a tokenizer.json; tokenizers 1.0.0 has no no_truncation.
gone = [name for name in ("no_truncation", "no_padding") if not hasattr(Tokenizer, name)]
if gone:
    raise SystemExit(f"tokenizers {importlib.metadata.version('tokenizers')} lacks what the engine calls: {gone}")
spec = importlib.util.find_spec("exllamav3")
if spec is None or not spec.submodule_search_locations:
    raise SystemExit("incomplete EXL3 runtime: exllamav3 is not installed")
package = Path(next(iter(spec.submodule_search_locations)))
architecture = package / "architecture"
if '"MiniCPM5MoEForCausalLM"' not in (architecture / "minicpm5_moe.py").read_text():
    raise SystemExit("this exllamav3 has no MiniCPM5MoEForCausalLM architecture")
table = (architecture / "architectures.py").read_text()
unregistered = [name for name in ("MiniCPM5MoEModel", "Qwen3DSparkModel") if name not in table]
if unregistered:
    raise SystemExit(f"not registered in this exllamav3's architecture table: {unregistered}")
if not (architecture / "minicpm5_graph.py").is_file():
    raise SystemExit("this exllamav3 has no minicpm5_graph module (MINICPM5_GRAPH=1 path)")
if re.search(r"block_size\s*!=\s*15", (architecture / "qwen3_dspark.py").read_text()):
    raise SystemExit("qwen3_dspark.py still rejects block_size != 15; MiniCPM5 DSpark uses block_size 7")

# One request through FastAPI as installed: opentelemetry-api 1.46.0 broke
# FastAPI's telemetry middleware, so every request answered 500 (the vcruz305
# Qwen3.8 EXL3 image 5f88b2d1).
app = FastAPI()


@app.get("/v1/models")
def models() -> dict:
    return {"object": "list", "data": []}


async def request() -> int:
    sent: list[dict] = []

    async def receive() -> dict:
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(message: dict) -> None:
        sent.append(message)

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "GET",
        "scheme": "http",
        "path": "/v1/models",
        "raw_path": b"/v1/models",
        "root_path": "",
        "query_string": b"",
        "headers": [],
        "client": ("127.0.0.1", 1),
        "server": ("127.0.0.1", 80),
    }
    await app(scope, receive, send)
    return next(m["status"] for m in sent if m["type"] == "http.response.start")


try:
    status = asyncio.run(request())
except Exception as exc:  # pragma: no cover - exercised by image build
    raise SystemExit(f"FastAPI cannot answer a request: {exc!r}") from exc
if status != 200:
    raise SystemExit(f"FastAPI answered a request with HTTP {status}")

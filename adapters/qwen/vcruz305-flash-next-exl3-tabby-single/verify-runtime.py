#!/usr/bin/env python3
"""Fail closed if our packaging of the Qwen3.8-Flash-Next EXL3 image is incomplete.

Only files we ship, the engine's importability and one request through FastAPI
are checked; TabbyAPI's own behaviour is not. The fork-kernel check mirrors
upstream's verify_runtime: a stock exllamav3 wheel left in the environment lacks
these kernels.
"""

import asyncio
import importlib.metadata
import os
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
    import exllamav3_ext  # noqa: F401
    import triton  # noqa: F401
    import uvloop  # noqa: F401
    from tokenizers import Tokenizer
except Exception as exc:  # pragma: no cover - exercised by image build
    raise SystemExit(f"incomplete EXL3 runtime: {exc}") from exc

absent = [name for name in ("gr_mix_int8", "exl3_moe_mixedk") if not hasattr(exllamav3_ext, name)]
if absent:
    raise SystemExit(f"exllamav3 is not the vcruz305 fork runtime; missing kernels: {absent}")
# The engine calls both when it loads a tokenizer.json; tokenizers 1.0.0 has no no_truncation.
gone = [name for name in ("no_truncation", "no_padding") if not hasattr(Tokenizer, name)]
if gone:
    raise SystemExit(f"tokenizers {importlib.metadata.version('tokenizers')} lacks what the engine calls: {gone}")

# One request through FastAPI as installed: opentelemetry-api 1.46.0 broke
# FastAPI's telemetry middleware, so every request answered 500 (image 5f88b2d1).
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

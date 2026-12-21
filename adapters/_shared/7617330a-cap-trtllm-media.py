#!/usr/bin/env python3
"""Build step for TensorRT-LLM images: cap the size of web-link (http/https) media downloads.

Usage: cap-trtllm-media.py [UTILS_PY]
Default: tensorrt_llm/inputs/utils.py of the tensorrt_llm package this interpreter finds
(tensorrt_llm is not imported). Rules (docs/recipe-authoring.md, media downloads):
  * a TensorRT-LLM that fetches through its own capped _safe_aiohttp_get (1.3.0rc15 and
    later) is left alone;
  * the uncapped text (1.2.0 to 1.3.0rc14: one `await response.read()` and two
    `await response.content.read()` in async_load_image, async_load_video and
    async_load_audio, the loaders trtllm-serve uses) is patched to refuse a declared
    Content-Length over the cap, read at most the cap plus one byte and raise ValueError
    (HTTP 400) over the cap. The cap is VONK_MEDIA_URL_MAX_BYTES, read on every fetch:
    missing or not a positive whole number refuses the fetch;
  * any other text fails the build.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

UPSTREAM_CAP = "_safe_aiohttp_get"
MARKER = "def _vonk_capped_read_async("
READ = "await response.read()"
CONTENT_READ = "await response.content.read()"
CAPPED = "await _vonk_capped_read_async(response)"
HELPERS = '''

# Added at image build by the recipe library's cap-trtllm-media step.
import os as _vonk_os

_VONK_CAP_ENV = "VONK_MEDIA_URL_MAX_BYTES"
_VONK_CHUNK = 1 << 16


def _vonk_cap_bytes():
    try:
        cap = int(_vonk_os.environ[_VONK_CAP_ENV])
    except (KeyError, ValueError):
        cap = 0
    if cap <= 0:
        raise ValueError(
            f"Remote media download refused: {_VONK_CAP_ENV} is not a positive "
            "number of bytes"
        )
    return cap


def _vonk_too_large(cap, received):
    return ValueError(
        f"Remote media download exceeds {_VONK_CAP_ENV} ({cap} bytes; received at "
        f"least {received} bytes)"
    )


async def _vonk_capped_read_async(response):
    cap = _vonk_cap_bytes()
    try:
        declared = int(response.content_length)
    except (TypeError, ValueError):
        declared = 0
    if declared > cap:
        raise _vonk_too_large(cap, declared)
    data = bytearray()
    while len(data) <= cap:
        chunk = await response.content.read(min(_VONK_CHUNK, cap + 1 - len(data)))
        if not chunk:
            break
        data += chunk
    if len(data) > cap:
        raise _vonk_too_large(cap, len(data))
    return bytes(data)
'''


def patch(text: str) -> str | None:
    """The capped text: unchanged when already capped, None when the text is unknown."""
    if UPSTREAM_CAP in text or MARKER in text:
        return text
    if text.count(READ) != 1 or text.count(CONTENT_READ) != 2:
        return None
    return text.replace(READ, CAPPED).replace(CONTENT_READ, CAPPED) + HELPERS


def installed() -> Path:
    spec = importlib.util.find_spec("tensorrt_llm")
    if spec is None or not spec.submodule_search_locations:
        raise SystemExit("cap-trtllm-media: this interpreter has no tensorrt_llm package")
    return Path(next(iter(spec.submodule_search_locations))) / "inputs" / "utils.py"


def main(argv: list[str]) -> int:
    path = Path(argv[0]) if argv else installed()
    text = path.read_text(encoding="utf-8")
    capped = patch(text)
    if capped is None:
        raise SystemExit(
            f"cap-trtllm-media: {path} is neither capped nor the known uncapped text; "
            "this TensorRT-LLM needs a reviewed cap step"
        )
    if capped == text:
        print(f"cap-trtllm-media: {path} already caps media downloads")
        return 0
    path.write_text(capped, encoding="utf-8")
    for stale in path.parent.glob(f"__pycache__/{path.stem}.*.pyc"):
        stale.unlink()
    print(f"cap-trtllm-media: capped media downloads in {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

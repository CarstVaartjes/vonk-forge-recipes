#!/usr/bin/env python3
"""Build step for vLLM images: cap the size of web-link (http/https) media downloads.

Usage: cap-vllm-media.py [CONNECTIONS_PY]
Default: vllm/connections.py of the vllm package this interpreter finds (vllm is not
imported). Rules (docs/recipe-authoring.md, media downloads):
  * a vLLM with its own cap (MediaDownloadSizeExceededError) is left alone; the platform
    sets its VLLM_MAX_MEDIA_DOWNLOAD_SIZE_MB;
  * the uncapped get_bytes and async_get_bytes text (v0.19 to v0.28.0) is patched to
    refuse a declared Content-Length over the cap, read at most the cap plus one byte and
    raise ValueError (HTTP 400) over the cap. The cap is VLLM_MAX_MEDIA_DOWNLOAD_SIZE_MB
    (MiB), read on every fetch: missing or not a positive whole number refuses the fetch;
  * any other text fails the build.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

UPSTREAM_CAP = "class MediaDownloadSizeExceededError("
MARKER = "def _vonk_capped_read("

SYNC_OLD = """        with self.get_response(
            url, timeout=timeout, allow_redirects=allow_redirects
        ) as r:
            r.raise_for_status()

            return r.content
"""
SYNC_NEW = """        with self.get_response(
            url, stream=True, timeout=timeout, allow_redirects=allow_redirects
        ) as r:
            r.raise_for_status()

            return _vonk_capped_read(r)
"""
ASYNC_OLD = """        async with await self.get_async_response(
            url, timeout=timeout, allow_redirects=allow_redirects
        ) as r:
            r.raise_for_status()

            return await r.read()
"""
ASYNC_NEW = """        async with await self.get_async_response(
            url, timeout=timeout, allow_redirects=allow_redirects
        ) as r:
            r.raise_for_status()

            return await _vonk_capped_read_async(r)
"""
HELPERS = '''

# Added at image build by the recipe library's cap-vllm-media step.
import os as _vonk_os

_VONK_CAP_ENV = "VLLM_MAX_MEDIA_DOWNLOAD_SIZE_MB"
_VONK_CHUNK = 1 << 16


def _vonk_cap_bytes():
    try:
        mib = int(_vonk_os.environ[_VONK_CAP_ENV])
    except (KeyError, ValueError):
        mib = 0
    if mib <= 0:
        raise ValueError(
            f"Remote media download refused: {_VONK_CAP_ENV} is not a positive "
            "number of MiB"
        )
    return mib * 1024 * 1024


def _vonk_too_large(cap, received):
    return ValueError(
        f"Remote media download exceeds {_VONK_CAP_ENV} ({cap} bytes; received at "
        f"least {received} bytes)"
    )


def _vonk_check_declared(cap, length):
    try:
        declared = int(length)
    except (TypeError, ValueError):
        return
    if declared > cap:
        raise _vonk_too_large(cap, declared)


def _vonk_capped_read(response):
    cap = _vonk_cap_bytes()
    _vonk_check_declared(cap, response.headers.get("Content-Length"))
    data = bytearray()
    for chunk in response.iter_content(_VONK_CHUNK):
        data += chunk[: cap + 1 - len(data)]
        if len(data) > cap:
            raise _vonk_too_large(cap, len(data))
    return bytes(data)


async def _vonk_capped_read_async(response):
    cap = _vonk_cap_bytes()
    _vonk_check_declared(cap, response.content_length)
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
    if text.count(SYNC_OLD) != 1 or text.count(ASYNC_OLD) != 1:
        return None
    return text.replace(SYNC_OLD, SYNC_NEW).replace(ASYNC_OLD, ASYNC_NEW) + HELPERS


def installed() -> Path:
    spec = importlib.util.find_spec("vllm")
    if spec is None or not spec.submodule_search_locations:
        raise SystemExit("cap-vllm-media: this interpreter has no vllm package")
    return Path(next(iter(spec.submodule_search_locations))) / "connections.py"


def main(argv: list[str]) -> int:
    path = Path(argv[0]) if argv else installed()
    text = path.read_text(encoding="utf-8")
    capped = patch(text)
    if capped is None:
        raise SystemExit(
            f"cap-vllm-media: {path} is neither capped nor the known uncapped text; "
            "this vLLM needs a reviewed cap step"
        )
    if capped == text:
        print(f"cap-vllm-media: {path} already caps media downloads")
        return 0
    path.write_text(capped, encoding="utf-8")
    for stale in path.parent.glob(f"__pycache__/{path.stem}.*.pyc"):
        stale.unlink()
    print(f"cap-vllm-media: capped media downloads in {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

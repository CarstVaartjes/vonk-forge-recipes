"""The shared media-download cap steps patch the known uncapped engine text and leave any
other text as it is; the patched readers refuse more than the cap, and read whole while
the platform has not set it."""

from __future__ import annotations

import asyncio
import importlib.util
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType
from typing import Any, Self

import pytest
from repo_root import ROOT


def _versions(name: str) -> list[Path]:
    """Every committed version of a step (each is named by its content hash)."""
    found = sorted(ROOT.glob(f"adapters/_shared/*-{name}"))
    assert found, name
    return found


def _step(path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(path.stem.replace("-", "_"), path)
    assert spec
    assert spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


VLLM_STEPS = [_step(path) for path in _versions("cap-vllm-media.py")]
TRTLLM_STEPS = [_step(path) for path in _versions("cap-trtllm-media.py")]


def _name(step: ModuleType) -> str:
    return Path(step.__file__ or "").name


@pytest.fixture(params=VLLM_STEPS, ids=_name)
def vllm(request: pytest.FixtureRequest) -> ModuleType:
    return request.param


@pytest.fixture(params=TRTLLM_STEPS, ids=_name)
def trtllm(request: pytest.FixtureRequest) -> ModuleType:
    return request.param


MIB = 1024 * 1024

# vllm/connections.py at v0.19.0 to v0.28.0 (the two readers verbatim), behind fakes.
VLLM_UNCAPPED = """
def _sync_retry(fn):
    return fn


_async_retry = _sync_retry


class HTTPConnection:
    def __init__(self, response):
        self.response = response
        self.streamed = None

    def get_response(self, url, *, stream=False, timeout=None, allow_redirects=True):
        self.streamed = stream
        return self.response

    async def get_async_response(self, url, *, timeout=None, allow_redirects=True):
        return self.response

    @_sync_retry
    def get_bytes(
        self, url: str, *, timeout: float | None = None, allow_redirects: bool = True
    ) -> bytes:
        with self.get_response(
            url, timeout=timeout, allow_redirects=allow_redirects
        ) as r:
            r.raise_for_status()

            return r.content

    @_async_retry
    async def async_get_bytes(
        self,
        url: str,
        *,
        timeout: float | None = None,
        allow_redirects: bool = True,
    ) -> bytes:
        async with await self.get_async_response(
            url, timeout=timeout, allow_redirects=allow_redirects
        ) as r:
            r.raise_for_status()

            return await r.read()
"""

# tensorrt_llm/inputs/utils.py read sites: 1.3.0rc9-rc12 and rc12.post1-rc14 shapes.
TRTLLM_UNCAPPED = {
    "rc9": """
async def async_load_image(session, image):
    async with session.get(image) as response:
        content = await response.read()
        return content


async def async_load_video(session, video, tmp):
    async with session.get(video) as response:
        tmp.write(await response.content.read())


async def async_load_audio(session, audio):
    async with session.get(audio) as response:
        audio = BytesIO(await response.content.read())
    return audio.getvalue()
""",
    "rc13": """
async def async_load_image(session, image):
    async with session.get(image) as response:
        content = await response.read()
    return content


async def async_load_video(session, video, tmp):
    async with session.get(video) as response:
        content = await response.content.read()
    tmp.write(content)


async def async_load_audio(session, audio):
    async with session.get(audio) as response:
        content = await response.content.read()
    return content
""",
}


class _Stream:
    def __init__(self, body: bytes) -> None:
        self.body = body

    async def read(self, n: int = -1) -> bytes:
        size = len(self.body) if n < 0 else n
        chunk, self.body = self.body[:size], self.body[size:]
        return chunk


class SyncResponse:
    """A requests response; ``content`` reads the whole body."""

    def __init__(self, body: bytes, declared: int | None = None) -> None:
        self.payload = body
        self.whole = False
        self.headers = {} if declared is None else {"Content-Length": str(declared)}

    @property
    def content(self) -> bytes:
        self.whole = True
        return self.payload

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        return None

    def raise_for_status(self) -> None:
        return None

    def iter_content(self, size: int) -> Iterator[bytes]:
        for start in range(0, len(self.payload), size):
            yield self.payload[start : start + size]


class AsyncResponse:
    """An aiohttp response; ``read()`` reads the whole body."""

    def __init__(self, body: bytes, declared: int | None = None) -> None:
        self.payload = body
        self.whole = False
        self.content = _Stream(body)
        self.content_length = declared

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *_: object) -> None:
        return None

    def raise_for_status(self) -> None:
        return None

    async def read(self) -> bytes:
        self.whole = True
        return self.payload


class Session:
    def __init__(self, response: AsyncResponse) -> None:
        self.response = response

    def get(self, url: str) -> AsyncResponse:
        return self.response


class Sink:
    def __init__(self) -> None:
        self.written = b""

    def write(self, data: bytes) -> None:
        self.written += data


def _loaded(text: str | None) -> dict[str, Any]:
    assert text is not None
    namespace: dict[str, Any] = {"BytesIO": __import__("io").BytesIO}
    exec(compile(text, "<patched>", "exec"), namespace)  # noqa: S102 - the step's output
    return namespace


def _vllm_reads(
    step: ModuleType, body: bytes, declared: int | None = None
) -> list[tuple[bytes, bool]]:
    """What the patched readers return, and whether each read the body whole."""
    connection = _loaded(step.patch(VLLM_UNCAPPED))["HTTPConnection"]
    sync = connection(SyncResponse(body, declared))
    got = [(sync.get_bytes("https://x"), sync.response.whole)]
    assert sync.streamed is True  # requests must not buffer the body first
    asynchronous = connection(AsyncResponse(body, declared))
    got.append(
        (
            asyncio.run(asynchronous.async_get_bytes("https://x")),
            asynchronous.response.whole,
        )
    )
    return got


def _trtllm_reads(step: ModuleType, shape: str, body: bytes) -> list[bytes]:
    loaded = _loaded(step.patch(TRTLLM_UNCAPPED[shape]))

    async def every() -> list[bytes]:
        sink = Sink()
        image = await loaded["async_load_image"](
            Session(AsyncResponse(body)), "https://x"
        )
        await loaded["async_load_video"](
            Session(AsyncResponse(body)), "https://x", sink
        )
        audio = await loaded["async_load_audio"](
            Session(AsyncResponse(body)), "https://x"
        )
        return [image, sink.written, audio]

    return asyncio.run(every())


def test_vllm_reads_up_to_the_cap_and_refuses_one_byte_more(
    monkeypatch: pytest.MonkeyPatch, vllm: ModuleType
) -> None:
    monkeypatch.setenv("VLLM_MAX_MEDIA_DOWNLOAD_SIZE_MB", "1")
    assert _vllm_reads(vllm, b"x" * MIB) == [(b"x" * MIB, False)] * 2
    with pytest.raises(ValueError):
        _vllm_reads(vllm, b"x" * (MIB + 1))
    with pytest.raises(ValueError):
        _vllm_reads(vllm, b"", declared=MIB + 1)  # refused before reading


@pytest.mark.parametrize("shape", sorted(TRTLLM_UNCAPPED))
def test_trtllm_reads_up_to_the_cap_and_refuses_one_byte_more(
    monkeypatch: pytest.MonkeyPatch, trtllm: ModuleType, shape: str
) -> None:
    monkeypatch.setenv("VONK_MEDIA_URL_MAX_BYTES", "1000")
    assert _trtllm_reads(trtllm, shape, b"x" * 1000) == [b"x" * 1000] * 3
    with pytest.raises(ValueError):
        _trtllm_reads(trtllm, shape, b"x" * 1001)


def test_without_the_variable_the_body_is_read_whole(
    monkeypatch: pytest.MonkeyPatch, vllm: ModuleType, trtllm: ModuleType
) -> None:
    monkeypatch.delenv("VLLM_MAX_MEDIA_DOWNLOAD_SIZE_MB", raising=False)
    monkeypatch.delenv("VONK_MEDIA_URL_MAX_BYTES", raising=False)
    body = b"x" * (2 * MIB)
    assert _vllm_reads(vllm, body) == [(body, True)] * 2
    assert _trtllm_reads(trtllm, "rc13", body) == [body] * 3


@pytest.mark.parametrize(
    ("step", "text"),
    [
        (step, text)
        for step in [*VLLM_STEPS, *TRTLLM_STEPS]
        for text in (
            "class MediaDownloadSizeExceededError(ValueError):\n",
            "from tensorrt_llm.inputs.media_io import _safe_aiohttp_get\n",
            "async def load(response):\n    return await response.text()\n",
        )
    ],
)
def test_capped_and_unknown_text_is_left_as_is(
    tmp_path: Path, step: ModuleType, text: str
) -> None:
    target = tmp_path / "engine.py"
    target.write_text(text)
    assert step.main([str(target)]) == 0
    assert target.read_text() == text


def test_a_patched_file_is_written_once(tmp_path: Path, vllm: ModuleType) -> None:
    target = tmp_path / "connections.py"
    target.write_text(VLLM_UNCAPPED)
    assert vllm.main([str(target)]) == 0
    patched = target.read_text()
    assert patched == vllm.patch(VLLM_UNCAPPED) != VLLM_UNCAPPED
    assert vllm.main([str(target)]) == 0  # a capped file is left alone
    assert target.read_text() == patched

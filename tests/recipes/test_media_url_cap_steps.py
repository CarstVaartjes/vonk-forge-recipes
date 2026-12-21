"""The shared media-download cap steps patch the known uncapped engine text, keep capped
text, fail the build on anything else, and the patched readers refuse more than the cap."""

from __future__ import annotations

import asyncio
import importlib.util
import os
import subprocess
import sys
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
SGLANG_PROBES = _versions("cap-sglang-media.py")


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


class Response:
    """A requests- and aiohttp-shaped response; reading it whole is a failure."""

    def __init__(self, body: bytes, declared: int | None = None) -> None:
        self.payload = body
        self.content = _Stream(body)
        self.content_length = declared
        self.headers = {} if declared is None else {"Content-Length": str(declared)}

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        return None

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *_: object) -> None:
        return None

    def raise_for_status(self) -> None:
        return None

    def iter_content(self, size: int) -> Iterator[bytes]:
        for start in range(0, len(self.payload), size):
            yield self.payload[start : start + size]

    async def read(self) -> bytes:
        raise AssertionError("read the whole body")


class Session:
    def __init__(self, response: Response) -> None:
        self.response = response

    def get(self, url: str) -> Response:
        return self.response


class Sink:
    def __init__(self) -> None:
        self.written = b""

    def write(self, data: bytes) -> None:
        self.written += data


def _loaded(text: str) -> dict[str, Any]:
    namespace: dict[str, Any] = {"BytesIO": __import__("io").BytesIO}
    exec(compile(text, "<patched>", "exec"), namespace)  # noqa: S102 - the step's output
    return namespace


def _vllm_reads(
    step: ModuleType, body: bytes, declared: int | None = None
) -> list[bytes]:
    connection = _loaded(step.patch(VLLM_UNCAPPED))["HTTPConnection"]
    sync = connection(Response(body, declared))
    got = [sync.get_bytes("https://x")]
    assert sync.streamed is True  # requests must not buffer the body first
    asynchronous = connection(Response(body, declared))
    got.append(asyncio.run(asynchronous.async_get_bytes("https://x")))
    return got


def _trtllm_reads(step: ModuleType, shape: str, body: bytes) -> list[bytes]:
    loaded = _loaded(step.patch(TRTLLM_UNCAPPED[shape]))

    async def every() -> list[bytes]:
        sink = Sink()
        image = await loaded["async_load_image"](Session(Response(body)), "https://x")
        await loaded["async_load_video"](Session(Response(body)), "https://x", sink)
        audio = await loaded["async_load_audio"](Session(Response(body)), "https://x")
        return [image, sink.written, audio]

    return asyncio.run(every())


def test_vllm_reads_up_to_the_cap_and_refuses_one_byte_more(
    monkeypatch: pytest.MonkeyPatch, vllm: ModuleType
) -> None:
    monkeypatch.setenv("VLLM_MAX_MEDIA_DOWNLOAD_SIZE_MB", "1")
    assert _vllm_reads(vllm, b"x" * MIB) == [b"x" * MIB] * 2
    with pytest.raises(ValueError):
        _vllm_reads(vllm, b"x" * (MIB + 1))
    with pytest.raises(ValueError):
        _vllm_reads(vllm, b"", declared=MIB + 1)  # refused before reading


@pytest.mark.parametrize("value", [None, "", "0", "-1", "lots"])
def test_vllm_without_a_positive_cap_refuses(
    monkeypatch: pytest.MonkeyPatch, vllm: ModuleType, value: str | None
) -> None:
    if value is None:
        monkeypatch.delenv("VLLM_MAX_MEDIA_DOWNLOAD_SIZE_MB", raising=False)
    else:
        monkeypatch.setenv("VLLM_MAX_MEDIA_DOWNLOAD_SIZE_MB", value)
    with pytest.raises(ValueError):
        _vllm_reads(vllm, b"x")


@pytest.mark.parametrize("shape", sorted(TRTLLM_UNCAPPED))
def test_trtllm_reads_up_to_the_cap_and_refuses_one_byte_more(
    monkeypatch: pytest.MonkeyPatch, trtllm: ModuleType, shape: str
) -> None:
    monkeypatch.setenv("VONK_MEDIA_URL_MAX_BYTES", "1000")
    assert _trtllm_reads(trtllm, shape, b"x" * 1000) == [b"x" * 1000] * 3
    with pytest.raises(ValueError):
        _trtllm_reads(trtllm, shape, b"x" * 1001)
    monkeypatch.delenv("VONK_MEDIA_URL_MAX_BYTES")
    with pytest.raises(ValueError):
        _trtllm_reads(trtllm, shape, b"x")


@pytest.mark.parametrize(
    ("step", "capped"),
    [
        (step, "class MediaDownloadSizeExceededError(ValueError):\n")
        for step in VLLM_STEPS
    ]
    + [
        (step, "from tensorrt_llm.inputs.media_io import _safe_aiohttp_get\n")
        for step in TRTLLM_STEPS
    ],
)
def test_capped_text_is_kept_and_unknown_text_fails_the_build(
    tmp_path: Path, step: ModuleType, capped: str
) -> None:
    kept = tmp_path / "capped.py"
    kept.write_text(capped)
    assert step.main([str(kept)]) == 0
    assert kept.read_text() == capped
    unknown = tmp_path / "unknown.py"
    unknown.write_text("async def load(response):\n    return await response.text()\n")
    with pytest.raises(SystemExit) as stop:
        step.main([str(unknown)])
    assert stop.value.code not in (0, None)


def test_a_patched_file_is_written_once(tmp_path: Path, vllm: ModuleType) -> None:
    target = tmp_path / "connections.py"
    target.write_text(VLLM_UNCAPPED)
    assert vllm.main([str(target)]) == 0
    patched = target.read_text()
    assert patched == vllm.patch(VLLM_UNCAPPED) != VLLM_UNCAPPED
    assert vllm.main([str(target)]) == 0  # a capped file is left alone
    assert target.read_text() == patched


@pytest.mark.parametrize("probe", SGLANG_PROBES, ids=lambda path: path.name)
@pytest.mark.parametrize(
    ("declaration", "passes"),
    [
        (
            'parser.add_argument("--media-url-max-file-size-mb", type=int, default=64)',
            True,
        ),
        (
            'parser.add_argument("--media-url-max-file-size-mb", type=int, default=512)',
            False,
        ),
        (
            'parser.add_argument("--media-url-max-file-size-mb", type=int, default=0)',
            False,
        ),
        ("pass", False),
    ],
)
def test_the_sglang_probe_passes_only_a_cap_of_at_most_256_mib(
    tmp_path: Path, probe: Path, declaration: str, passes: bool
) -> None:
    package = tmp_path / "sglang" / "srt"
    package.mkdir(parents=True)
    (tmp_path / "sglang" / "__init__.py").write_text("")
    (package / "__init__.py").write_text("")
    (package / "server_args.py").write_text(
        "class ServerArgs:\n"
        "    @staticmethod\n"
        "    def add_cli_args(parser):\n"
        '        parser.add_argument("--model-path", required=True)\n'
        f"        {declaration}\n"
    )
    run = subprocess.run(
        [sys.executable, str(probe)],
        env={**os.environ, "PYTHONPATH": str(tmp_path)},
        capture_output=True,
        text=True,
        check=False,
    )
    assert (run.returncode == 0) is passes, run.stderr

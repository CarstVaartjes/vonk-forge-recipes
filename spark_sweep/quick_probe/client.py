"""The quick probe's one door to the served route: timed requests with typed outcomes.

Every lane talks to the route through :class:`ProbeClient` only, so lane tests swap in a
fake and never open a socket. A request that does not answer as asked raises
:class:`ProbeGapError` carrying the closed :class:`QuickProbeGap`; nothing else of the
answer leaves this module except the timings and counts a lane scores.
"""

from __future__ import annotations

import http.client
import json
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol

from vonk_forge_contracts import QuickProbeGap

from ..smoke import (
    AssertionFailed,
    HttpConfig,
    answered_error,
    open_sent,
    sse_chunks,
)
from ..verdict import http_wait

#: The most bytes a non-streamed answer may carry (an embedding batch, a short WAV).
RESPONSE_LIMIT_BYTES = 8 << 20


class ProbeGapError(Exception):
    """A request that yields no measure: why, in the contract's words."""

    def __init__(self, gap: QuickProbeGap, detail: str = "") -> None:
        super().__init__(f"{gap}: {detail}" if detail else str(gap))
        self.gap = gap


@dataclass(frozen=True)
class StreamTrace:
    """One streamed chat answer as the probe saw it (clock seconds)."""

    started: float
    first: float | None
    last: float | None
    pieces: int
    max_gap: float
    text: str
    completion_tokens: int | None = None
    prompt_tokens: int | None = None
    reasoning_tokens: int | None = None
    # The temperature the route accepted; None when it refused sampling fields.
    temperature: float | None = None
    finish_reason: str | None = None

    @property
    def output_tokens(self) -> int:
        return self.completion_tokens or self.pieces


@dataclass(frozen=True)
class Reply:
    """One whole answer: its timing, its parsed JSON (or None) and its bytes."""

    started: float
    ended: float
    document: Any
    raw: bytes
    content_type: str

    @property
    def seconds(self) -> float:
        return self.ended - self.started


class ProbeClient(Protocol):
    def stream_chat(
        self, body: dict[str, Any], timeout: float, *, first_only: bool = False
    ) -> StreamTrace: ...

    def post_json(self, path: str, body: dict[str, Any], timeout: float) -> Reply: ...

    def post_bytes(
        self, path: str, data: bytes, content_type: str, timeout: float
    ) -> Reply: ...


def _gap_of(error: BaseException) -> ProbeGapError:
    if isinstance(error, ProbeGapError):
        return error
    if isinstance(error, urllib.error.HTTPError):
        # The smoke's rule: a final error the route answered is a refusal; a wait is
        # busy; anything else (our key refused) is no answer from the route.
        if answered_error(error):
            gap = QuickProbeGap.REFUSED
        elif http_wait(error.code):
            gap = QuickProbeGap.BUSY
        else:
            gap = QuickProbeGap.NO_ANSWER
        return ProbeGapError(gap, f"HTTP {error.code}")
    if isinstance(error, ValueError | AssertionFailed):
        return ProbeGapError(QuickProbeGap.INVALID_REPLY, type(error).__name__)
    return ProbeGapError(QuickProbeGap.NO_ANSWER, type(error).__name__)


#: What a request can raise that is the route's answer or transport, never a probe fault.
_ROUTE_ERRORS = (
    OSError,
    http.client.HTTPException,
    ValueError,
    AssertionFailed,
    ProbeGapError,
)


class HttpProbeClient:
    """The real door: the gateway endpoint with the sweep's client key."""

    def __init__(
        self,
        base: str,
        config: HttpConfig,
        clock: Callable[[], float] = time.monotonic,
        stop: threading.Event | None = None,
    ) -> None:
        self.base = base.rstrip("/")
        self.config = config
        self.clock = clock
        self.stop = stop

    def _open(
        self, path: str, data: bytes, headers: dict[str, str], timeout: float
    ) -> Any:
        request = urllib.request.Request(self.base + path, data, headers, method="POST")
        context = self.config.context()
        return urllib.request.urlopen(request, timeout=timeout, context=context)  # noqa: TID251 - the served recipe's own endpoint

    def _open_json(
        self, path: str, body: dict[str, Any], timeout: float, accept: str
    ) -> tuple[Any, dict[str, Any]]:
        """The smoke's own POST: a route that refuses sampling fields gets it without them."""
        headers = {
            **self.config.headers(),
            "Content-Type": "application/json",
            "Accept": accept,
        }
        return open_sent(
            self.base + path, body, headers, timeout, self.config.context()
        )

    def stream_chat(
        self, body: dict[str, Any], timeout: float, *, first_only: bool = False
    ) -> StreamTrace:
        request = {
            **body,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        started = self.clock()
        try:
            response, sent = self._open_json(
                "/chat/completions", request, timeout, "text/event-stream"
            )
            with response:
                return self._read_stream(
                    response, started, timeout, sent, first_only=first_only
                )
        except _ROUTE_ERRORS as error:
            raise _gap_of(error) from error

    def _read_stream(
        self,
        response: Any,
        started: float,
        timeout: float,
        sent: dict[str, Any],
        *,
        first_only: bool,
    ) -> StreamTrace:
        first = last = None
        pieces = 0
        gap = 0.0
        texts: list[str] = []
        usage: dict[str, Any] = {}
        finish_reason: str | None = None

        def check() -> None:
            if self.stop is not None and self.stop.is_set():
                raise ProbeGapError(QuickProbeGap.ENDED, "the lane ended")
            if self.clock() - started >= timeout:
                raise ProbeGapError(
                    QuickProbeGap.NO_ANSWER, "the answer outran its time"
                )

        # The stall window runs on the wall clock from the request or its last token;
        # ``check`` bounds the whole answer by ``timeout`` on the probe's clock.
        progress = [time.monotonic()]
        for event in sse_chunks(response, lambda: progress[0], timeout, check):
            if event.error is not None:
                raise ProbeGapError(QuickProbeGap.REFUSED, "an engine error event")
            chunk = event.data
            if isinstance(chunk.get("usage"), dict):
                usage = chunk["usage"]
            for choice in chunk.get("choices") or []:
                finish_reason = choice.get("finish_reason") or finish_reason
                delta = choice.get("delta") or {}
                text = (
                    delta.get("content")
                    or delta.get("reasoning_content")
                    or delta.get("reasoning")
                )
                if not text and not delta.get("tool_calls"):
                    continue
                now = self.clock()
                progress[0] = time.monotonic()
                if last is not None:
                    gap = max(gap, now - last)
                first = now if first is None else first
                last = now
                pieces += 1
                if isinstance(delta.get("content"), str):
                    texts.append(delta["content"])
            if first_only and first is not None:
                break
        details = usage.get("completion_tokens_details") or {}
        temperature = sent.get("temperature")
        return StreamTrace(
            started=started,
            first=first,
            last=last,
            pieces=pieces,
            max_gap=gap,
            text="".join(texts),
            finish_reason=finish_reason,
            completion_tokens=_count(usage.get("completion_tokens")),
            prompt_tokens=_count(usage.get("prompt_tokens")),
            reasoning_tokens=_count(details.get("reasoning_tokens")),
            temperature=float(temperature)
            if isinstance(temperature, int | float)
            else None,
        )

    def post_json(self, path: str, body: dict[str, Any], timeout: float) -> Reply:
        started = self.clock()
        try:
            response, _ = self._open_json(path, body, timeout, "application/json")
            return self._reply(response, started)
        except _ROUTE_ERRORS as error:
            raise _gap_of(error) from error

    def post_bytes(
        self, path: str, data: bytes, content_type: str, timeout: float
    ) -> Reply:
        headers = {**self.config.headers(), "Content-Type": content_type}
        started = self.clock()
        try:
            return self._reply(self._open(path, data, headers, timeout), started)
        except _ROUTE_ERRORS as error:
            raise _gap_of(error) from error

    def _reply(self, response: Any, started: float) -> Reply:
        with response:
            kind = str(getattr(response, "headers", {}).get("Content-Type", ""))
            raw = response.read(RESPONSE_LIMIT_BYTES + 1)
        ended = self.clock()
        if len(raw) > RESPONSE_LIMIT_BYTES:
            raise ProbeGapError(QuickProbeGap.INVALID_REPLY, "answer over its bound")
        document = None
        if "json" in kind.lower():
            document = json.loads(raw)
        return Reply(started, ended, document, raw, kind)


def _count(value: object) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None

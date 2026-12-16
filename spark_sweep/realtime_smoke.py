"""One scripted realtime voice session, as a client of the gateway's ``/v1/realtime``.

The script is the shared exchange vector's client side
(``vonk_forge_contracts/examples/api-vectors/realtime-exchange.json``): ``session.update``
with ``turn_detection: null``, the audio as ``input_audio_buffer.append`` chunks, ``commit``,
and, once the input transcript has arrived, ``response.create``. The protocol is OpenAI's and
is not modelled here: the reader looks at ``type``, ``delta``, ``transcript`` and
``response.status`` only, and keeps every ``error`` event as it came.

The session is a small explicit state machine (``Phase``); ``RealtimeSession.take`` is its one
transition function. Before ``session.created`` the route has not answered yet: an ``error`` event
or a close there (the gateway's busy answer is an error event, then close 1011) is the route
being unavailable, never a verdict on the recipe, and raises ``RealtimeUnavailable``.
"""

from __future__ import annotations

import base64
import binascii
import json
import ssl
import time
import urllib.error
import urllib.parse
from dataclasses import dataclass, field
from email.message import Message
from enum import StrEnum
from io import BytesIO
from typing import Any

from websockets.exceptions import ConnectionClosed, InvalidStatus, WebSocketException
from websockets.sync.client import ClientConnection, connect

#: Realtime clients send 24 kHz mono PCM16LE (the vector's and the fixture's format).
SAMPLE_RATE = 24_000
BYTES_PER_SECOND = SAMPLE_RATE * 2
CHUNK_SECONDS = 0.1
#: A frame is never larger than this; the sweep's own ceiling for what it reads back.
MAX_FRAME_BYTES = 32 * 1024 * 1024


class RealtimeUnavailable(OSError):
    """The route closed, or answered an ``error``, before ``session.created``."""


class Phase(StrEnum):
    AWAITING_SESSION = "awaiting-session"
    TRANSCRIBING = "transcribing"
    RESPONDING = "responding"
    DONE = "done"


@dataclass
class RealtimeOutcome:
    """What the session produced: the document the case assertions read."""

    transcript: str = ""
    status: str | None = None
    audio_bytes: int = 0
    errors: list[Any] = field(default_factory=list)
    first_audio_ms: float | None = None

    @property
    def audio_seconds(self) -> float:
        return self.audio_bytes / BYTES_PER_SECOND

    def document(self) -> dict[str, Any]:
        """The shape ``speech.audio``, ``path.*`` and the quality regexes read."""
        return {
            "transcript": self.transcript,
            "status": self.status,
            "errors": self.errors,
            "content_type": "audio/l16",
            "audio": {"seconds": self.audio_seconds},
        }


class RealtimeSession:
    """The transition function of one session; it sends nothing itself."""

    def __init__(self, pcm: bytes) -> None:
        self.pcm = pcm
        self.phase = Phase.AWAITING_SESSION
        self.outcome = RealtimeOutcome()
        self.create_sent_at: float | None = None

    def take(self, event: dict[str, Any], now: float) -> None:
        """Move on one server event. An ``error`` ends the session; so does ``response.done``."""
        kind = event.get("type")
        if self.phase is Phase.AWAITING_SESSION:
            if kind == "error":
                raise RealtimeUnavailable("an error event before session.created")
            if kind == "session.created":
                self.phase = Phase.TRANSCRIBING
            return
        if kind == "error":
            self.outcome.errors.append(event)
            self.phase = Phase.DONE
        elif (
            self.phase is Phase.TRANSCRIBING
            and kind == "conversation.item.input_audio_transcription.completed"
        ):
            transcript = event.get("transcript")
            self.outcome.transcript = transcript if isinstance(transcript, str) else ""
            self.phase = Phase.RESPONDING
        elif self.phase is Phase.RESPONDING and kind == "response.output_audio.delta":
            self._audio(event, now)
        elif self.phase is Phase.RESPONDING and kind == "response.done":
            response = event.get("response")
            status = response.get("status") if isinstance(response, dict) else None
            self.outcome.status = status if isinstance(status, str) else None
            self.phase = Phase.DONE

    def _audio(self, event: dict[str, Any], now: float) -> None:
        delta = event.get("delta")
        try:
            decoded = base64.b64decode(delta, validate=True) if delta else b""
        except (binascii.Error, TypeError):
            decoded = b""
        if decoded and self.outcome.first_audio_ms is None and self.create_sent_at:
            self.outcome.first_audio_ms = round((now - self.create_sent_at) * 1000, 1)
        self.outcome.audio_bytes += len(decoded)


def audio_chunks(pcm: bytes) -> list[bytes]:
    """The audio as whole-sample chunks of about ``CHUNK_SECONDS``."""
    size = int(BYTES_PER_SECOND * CHUNK_SECONDS) // 2 * 2
    return [pcm[start : start + size] for start in range(0, len(pcm), size)]


def realtime_url(base: str, model: str) -> str:
    """``ws(s)://<gateway>/v1/realtime?model=<alias>`` from the gateway's ``http(s)://.../v1``."""
    scheme, _, rest = base.rstrip("/").partition("://")
    ws = {"http": "ws", "https": "wss"}.get(scheme, scheme)
    return f"{ws}://{rest}/realtime?model={urllib.parse.quote(model, safe='')}"


def _send(connection: ClientConnection, event: dict[str, Any]) -> None:
    connection.send(json.dumps(event))


def _handshake_refusal(url: str, error: InvalidStatus) -> urllib.error.HTTPError:
    """A refused upgrade is an HTTP answer: the sweep's HTTP failure classes read it as such."""
    response = error.response
    return urllib.error.HTTPError(
        url,
        response.status_code,
        response.reason_phrase,
        Message(),
        BytesIO(response.body or b""),
    )


def _step(connection: ClientConnection, session: RealtimeSession, wait: float) -> None:
    """Read one server event, move the session, and send what the new phase asks for."""
    message = connection.recv(timeout=wait)
    if isinstance(message, bytes):
        return
    event = json.loads(message)
    if not isinstance(event, dict):
        return
    before = session.phase
    session.take(event, time.monotonic())
    if before is Phase.AWAITING_SESSION and session.phase is Phase.TRANSCRIBING:
        _send(
            connection, {"type": "session.update", "session": {"turn_detection": None}}
        )
        for chunk in audio_chunks(session.pcm):
            _send(
                connection,
                {
                    "type": "input_audio_buffer.append",
                    "audio": base64.b64encode(chunk).decode("ascii"),
                },
            )
        _send(connection, {"type": "input_audio_buffer.commit"})
    elif before is Phase.TRANSCRIBING and session.phase is Phase.RESPONDING:
        session.create_sent_at = time.monotonic()
        _send(connection, {"type": "response.create"})


def run_session(
    url: str,
    headers: dict[str, str],
    context: ssl.SSLContext | None,
    pcm: bytes,
    timeout: float,
) -> RealtimeOutcome:
    """Play the script; ``timeout`` bounds the whole session, handshake included."""
    deadline = time.monotonic() + timeout

    def remaining() -> float:
        left = deadline - time.monotonic()
        if left <= 0:
            raise TimeoutError("the realtime session ran past its case timeout")
        return left

    session = RealtimeSession(pcm)
    try:
        with connect(
            url,
            additional_headers=headers,
            ssl=context if url.startswith("wss:") else None,
            open_timeout=timeout,
            max_size=MAX_FRAME_BYTES,
        ) as connection:
            while session.phase is not Phase.DONE:
                try:
                    _step(connection, session, remaining())
                except ConnectionClosed as closed:
                    if session.phase is Phase.AWAITING_SESSION:
                        raise RealtimeUnavailable(
                            "closed before session.created"
                        ) from closed
                    break  # the route's own answer: the outcome says what it gave
    except InvalidStatus as error:
        raise _handshake_refusal(url, error) from error
    except WebSocketException as error:
        raise RealtimeUnavailable(f"{type(error).__name__}") from error
    return session.outcome

"""One scripted realtime voice session, as a client of the gateway's ``/v1/realtime``.

The script is the shared exchange vector's client side
(``vonk_forge_contracts/examples/api-vectors/realtime-exchange.json``): ``session.update``
with ``turn_detection: null``, the audio as ``input_audio_buffer.append`` chunks, ``commit``,
and, once the input transcript has arrived, ``response.create``. The protocol is OpenAI's and
is not modelled here: the reader looks at ``type``, ``delta``, ``transcript`` and
``response.status`` only, and keeps every ``error`` event as it came.

The session is a small explicit state machine (``Phase``, ``EDGES``); ``RealtimeSession.take``
is its one transition function and returns the edge it took. An ``error`` event after
``session.created`` is the route's answer and is judged. A close before ``DONE`` (also a drain,
a gateway redeploy or a proxy drop after ``session.created``) and an ``error`` event before
``session.created`` (the gateway's busy answer, then close 1011) are the route being
unavailable, never a verdict on the recipe: ``RealtimeUnavailable``.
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
from typing import Any, NamedTuple

from websockets.exceptions import InvalidStatus, WebSocketException
from websockets.sync.client import ClientConnection, connect

#: Realtime clients send 24 kHz mono PCM16LE (the vector's and the fixture's format).
SAMPLE_RATE = 24_000
BYTES_PER_SECOND = SAMPLE_RATE * 2
CHUNK_SECONDS = 0.1
#: A frame is never larger than this; the sweep's own ceiling for what it reads back.
MAX_FRAME_BYTES = 32 * 1024 * 1024


class RealtimeUnavailable(OSError):
    """The route closed before the session was done, or answered an ``error`` before ``session.created``."""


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


class Edge(NamedTuple):
    """One taken transition: the phase it left and the server event that moved it."""

    source: Phase
    event: str


TRANSCRIBED = "conversation.item.input_audio_transcription.completed"
AUDIO_DELTA = "response.output_audio.delta"

#: The edges: ``{phase: {server event type: next phase}}``. An event with no edge from the
#: phase is ignored. ``DONE`` ends the session, so nothing leaves it.
EDGES: dict[Phase, dict[str, Phase]] = {
    Phase.AWAITING_SESSION: {"session.created": Phase.TRANSCRIBING},
    Phase.TRANSCRIBING: {TRANSCRIBED: Phase.RESPONDING, "error": Phase.DONE},
    Phase.RESPONDING: {
        AUDIO_DELTA: Phase.RESPONDING,
        "response.done": Phase.DONE,
        "error": Phase.DONE,
    },
    Phase.DONE: {},
}


class RealtimeSession:
    """The one transition function of a session; it sends nothing itself."""

    def __init__(self, pcm: bytes) -> None:
        self.pcm = pcm
        self.phase = Phase.AWAITING_SESSION
        self.outcome = RealtimeOutcome()
        self.create_sent_at: float | None = None

    def take(self, event: dict[str, Any], now: float) -> Edge | None:
        """Move on one server event; the edge taken, or ``None`` when the event has none."""
        kind = event.get("type")
        if self.phase is Phase.AWAITING_SESSION and kind == "error":
            raise RealtimeUnavailable("an error event before session.created")
        if not isinstance(kind, str) or kind not in EDGES[self.phase]:
            return None
        edge = Edge(self.phase, kind)
        target = EDGES[self.phase][kind]
        self.phase = target
        if kind == "error":
            self.outcome.errors.append(event)
        elif kind == TRANSCRIBED:
            transcript = event.get("transcript")
            self.outcome.transcript = transcript if isinstance(transcript, str) else ""
        elif kind == AUDIO_DELTA:
            self._audio(event, now)
        elif kind == "response.done":
            response = event.get("response")
            status = response.get("status") if isinstance(response, dict) else None
            self.outcome.status = status if isinstance(status, str) else None
        return edge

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


def _send_script(connection: ClientConnection, pcm: bytes) -> None:
    _send(connection, {"type": "session.update", "session": {"turn_detection": None}})
    for chunk in audio_chunks(pcm):
        _send(
            connection,
            {
                "type": "input_audio_buffer.append",
                "audio": base64.b64encode(chunk).decode("ascii"),
            },
        )
    _send(connection, {"type": "input_audio_buffer.commit"})


def _step(connection: ClientConnection, session: RealtimeSession, wait: float) -> None:
    """Read one server event, move the session, and send what the edge taken asks for."""
    message = connection.recv(timeout=wait)
    if isinstance(message, bytes):
        return
    event = json.loads(message)
    if not isinstance(event, dict):
        return
    edge = session.take(event, time.monotonic())
    if edge == Edge(Phase.AWAITING_SESSION, "session.created"):
        _send_script(connection, session.pcm)
    elif edge == Edge(Phase.TRANSCRIBING, TRANSCRIBED):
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

    session = RealtimeSession(pcm)
    try:
        with connect(
            url,
            additional_headers=headers,
            ssl=context if url.startswith("wss:") else None,
            open_timeout=timeout,
            max_size=MAX_FRAME_BYTES,
        ) as connection:
            left = deadline - time.monotonic()
            while session.phase is not Phase.DONE and left > 0:
                _step(connection, session, left)
                left = deadline - time.monotonic()
            if session.phase is not Phase.DONE:
                raise TimeoutError("the realtime session ran past its case timeout")
    except InvalidStatus as error:
        raise _handshake_refusal(url, error) from error
    except WebSocketException as error:
        raise RealtimeUnavailable(f"{type(error).__name__}") from error
    return session.outcome

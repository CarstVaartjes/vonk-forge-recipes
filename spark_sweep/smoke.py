"""Smoke tests that match what a recipe serves.

* chat, code, reasoning, vision: a streamed completion measures time to first
  token and tokens per second, then the recipe's reviewed qualification cases
  run with their assertions (image cases carry their small PNG fixture);
* generation and other non-OpenAI recipes: readiness only (the run is healthy
  and its route published), recorded as such;
* job recipes (``*-job``): one artifact job against the held run (``smoke_job``).

Requests go to the gateway endpoint ``vonkctl profile endpoint`` reports,
with the operator's client key.
"""

from __future__ import annotations

import base64
import functools
import http.client
import itertools
import json
import re
import secrets
import ssl
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Iterator
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from vonk_forge_contracts import AudioSpeechApi, RecipeApi
from vonk_forge_contracts.recipe import MIN_SPEECH_SECONDS, wav_facts

from .auth_contract import GatewayAuthReply, SmokeAuthClass
from .catalog import Recipe
from .chat_probe import ChatFacts, bounded_chat_body
from .definitions import CaseRenderError, Definitions
from .policy import CLIENT_CREDENTIAL, Failure, classify, excerpt
from .realtime_smoke import realtime_url, run_session
from .verdict import ENGINE_ERROR, SMOKE_BUSY, SMOKE_REFUSED, http_wait

PERF_PROMPT = "Count from one to twenty in words, separated by commas."
PERF_TOKENS = 64


@dataclass(frozen=True)
class HttpConfig:
    key_file: Path | None = None
    ca_file: Path | None = None
    insecure_tls: bool = False
    case_timeout: float = 180.0
    cancelled: threading.Event | None = None
    on_progress: Callable[[], None] | None = field(
        default=None, repr=False, compare=False
    )

    def headers(self) -> dict[str, str]:
        headers = {"Accept": "application/json"}
        if self.key_file is not None:
            headers["Authorization"] = (
                f"Bearer {self.key_file.read_text(encoding='utf-8').strip()}"
            )
        return headers

    def context(self) -> ssl.SSLContext | None:
        if self.insecure_tls:
            context = ssl.create_default_context()
            context.check_hostname = False
            context.verify_mode = ssl.CERT_NONE
            return context
        if self.ca_file is not None:
            return ssl.create_default_context(cafile=str(self.ca_file))
        return None


@dataclass
class SmokeResult:
    ok: bool
    kind: str  # service | readiness-only | job
    cases: list[dict[str, Any]] = field(default_factory=list)
    perf: dict[str, Any] | None = None
    failure: Failure | None = None
    seconds: float = 0.0
    # Every quality check that ran: {case, expected, got, ok}. Information only.
    quality: list[dict[str, Any]] = field(default_factory=list)

    @property
    def quality_notes(self) -> list[dict[str, Any]]:
        """The quality checks the model missed: reported, never a failure."""
        return [item for item in self.quality if not item["ok"]]

    @property
    def kept_quality(self) -> list[dict[str, Any]]:
        """The checks a pass keeps: every miss, and the structured-output check either
        way (its pass closes the recipe's capability issue)."""
        return [
            item
            for item in self.quality
            if not item["ok"] or item["case"] == STRUCTURED_OUTPUT_CASE
        ]

    def record(self) -> dict[str, Any]:
        value: dict[str, Any] = {"kind": self.kind, "cases": self.cases}
        if self.perf:
            value["perf"] = self.perf
        if self.quality:
            value["quality"] = self.quality
        return value


# -- assertions (the kinds `qualification/shared.json` uses) ----------------


def strict_json(content: bytes | str) -> Any:
    def unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        value: dict[str, Any] = {}
        for key, item in pairs:
            if key in value:
                raise ValueError(f"duplicate JSON key: {key}")
            value[key] = item
        return value

    def constant(value: str) -> Any:
        raise ValueError(f"non-finite JSON number: {value}")

    return json.loads(content, object_pairs_hook=unique, parse_constant=constant)


class AssertionFailed(Exception):
    """A case that did not hold; ``value`` is what it looked at."""

    def __init__(self, message: str, value: Any = None, kind: str | None = None):
        super().__init__(message)
        self.value = value
        self.kind = kind


def _path(value: Any, path: str) -> Any:
    current = value
    for part in path.split("."):
        if isinstance(current, dict) and part in current:
            current = current[part]
        elif isinstance(current, list) and part.isdigit() and int(part) < len(current):
            current = current[int(part)]
        else:
            raise AssertionFailed(f"path {path} is missing")
    return current


def _empty_or_path(value: Any, path: str) -> Any:
    """``path.empty`` reads an absent key as empty: an engine that omits the field
    (``reasoning_content`` with thinking off, say) emitted nothing there. Only the
    last key may be absent; a missing parent is still a missing path."""
    parent, _, leaf = path.rpartition(".")
    holder = _path(value, parent) if parent else value
    if isinstance(holder, dict) and leaf not in holder:
        return None
    return _path(value, path)


_VISIBLE_FIELDS = ("content", "reasoning_content", "reasoning")


def _texts(value: Any) -> list[str]:
    """A text field as strings: plain, or the ``text`` of each content part."""
    if isinstance(value, str):
        return [value]
    if isinstance(value, list):
        return [
            part["text"]
            for part in value
            if isinstance(part, dict) and isinstance(part.get("text"), str)
        ]
    return []


def visible_text(response: Any, raw: str) -> list[str]:
    """What the user receives: the generated text of every choice.

    ``raw.not-contains`` guards against template and reasoning tokens leaking into
    the answer. Server metadata (``matched_stop`` naming the stop token, say) is
    not the answer, so a parsed body is read field by field; a body that is not a
    JSON object has no fields, and then the raw text is all there is.
    """
    if not isinstance(response, dict):
        return [raw]
    texts: list[str] = []
    choices = response.get("choices")
    for choice in choices if isinstance(choices, list) else []:
        if not isinstance(choice, dict):
            continue
        texts += _texts(choice.get("text"))
        for part in ("message", "delta"):
            message = choice.get(part)
            if not isinstance(message, dict):
                continue
            for name in _VISIBLE_FIELDS:
                texts += _texts(message.get(name))
            calls = message.get("tool_calls")
            for call in calls if isinstance(calls, list) else []:
                function = call.get("function") if isinstance(call, dict) else None
                if isinstance(function, dict):
                    texts += _texts(function.get("arguments"))
    return texts


def _evaluate(response: Any, raw: str, assertion: dict[str, Any]) -> tuple[bool, Any]:
    """Whether one assertion holds, and the value it looked at."""
    kind = assertion.get("kind")
    if kind == "raw.not-contains":
        texts = visible_text(response, raw)
        hit = next(
            (
                v
                for v in assertion.get("values", [])
                if isinstance(v, str) and any(v in text for text in texts)
            ),
            None,
        )
        return hit is None, hit
    if kind == "transcription.nonempty":
        # The Controller's own meaning: the JSON `text` is a non-empty string.
        text = _path(response, "text")
        return isinstance(text, str) and bool(text.strip()), text
    if kind == "speech.audio":
        # An audio/* reply that decodes as a WAV of at least `min_seconds`, by default
        # the contract's MIN_SPEECH_SECONDS (a case may ask for more as a quality note).
        audio = _path(response, "audio")
        content_type = str(_path(response, "content_type"))
        seconds = audio.get("seconds") if isinstance(audio, dict) else None
        floor = assertion.get("min_seconds", MIN_SPEECH_SECONDS)
        holds = (
            content_type.lower().startswith("audio/")
            and isinstance(seconds, (int, float))
            and seconds >= floor
        )
        return holds, {"content_type": content_type, "audio": audio}
    if kind == "chat.nonempty":
        # The Controller's own meaning: the first choice answers with text or tool calls.
        message = _path(response, "choices.0.message")
        text = message.get("content") if isinstance(message, dict) else None
        calls = message.get("tool_calls") if isinstance(message, dict) else None
        holds = (isinstance(text, str) and bool(text.strip())) or (
            isinstance(calls, list) and bool(calls)
        )
        return holds, text
    path = str(assertion.get("path", ""))
    value = (
        _empty_or_path(response, path)
        if kind == "path.empty"
        else _path(response, path)
    )
    expected = assertion.get("value")
    bad = False
    if kind == "path.equals":
        bad = value != expected
    elif kind == "path.regex":
        bad = not isinstance(value, str) or re.fullmatch(str(expected), value) is None
    elif kind == "path.nonempty":
        bad = not isinstance(value, (str, list, dict)) or len(value) == 0
    elif kind == "path.empty":
        bad = value not in (None, "", [], {})
    elif kind == "path.count":
        bad = not isinstance(value, (str, list, dict)) or len(value) != expected
    elif kind == "path.lte":
        bad = (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not isinstance(expected, (int, float))
            or value > expected
        )
    elif kind == "path.json-equals":
        try:
            bad = (strict_json(value) if isinstance(value, str) else None) != expected
        except ValueError:
            bad = True
    elif kind == "array.path-count-equals":
        item_path = str(assertion.get("item_path", ""))
        count = 0
        for item in value if isinstance(value, list) else []:
            try:
                count += _path(item, item_path) == expected
            except AssertionFailed:
                continue
        bad = count != assertion.get("count")
    else:
        raise AssertionFailed(f"unsupported assertion kind {kind!r}")
    return not bad, value


def check_assertions(response: Any, raw: str, assertions: list[dict[str, Any]]) -> None:
    """The functional assertions: the first one that does not hold fails the case."""
    for assertion in assertions:
        holds, value = _evaluate(response, raw, assertion)
        if holds:
            continue
        if assertion.get("kind") == "raw.not-contains":
            raise AssertionFailed(
                f"raw.not-contains: response text contains {value!r}",
                value,
                "raw.not-contains",
            )
        raise AssertionFailed(
            f"{assertion.get('kind')} failed at {assertion.get('path', '')}: "
            f"got {str(value)[:80]!r}",
            value,
            str(assertion.get("kind")),
        )


def check_quality(
    case_id: str, response: Any, raw: str, assertions: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """The quality assertions as ``{case, expected, got, ok}``; a miss is information."""
    notes: list[dict[str, Any]] = []
    for assertion in assertions:
        expected = assertion.get("expected")
        if not isinstance(expected, str):
            expected = str(assertion.get("value", assertion.get("values", "")))
        try:
            holds, value = _evaluate(response, raw, assertion)
        except AssertionFailed as error:
            holds, value = False, str(error)
        notes.append(
            {
                "case": case_id,
                "expected": expected[:120],
                "got": str(value)[:120],
                "ok": holds,
            }
        )
    return notes


# -- requests ---------------------------------------------------------------


def encode_multipart(spec: dict[str, Any]) -> tuple[bytes, str]:
    """The body and Content-Type of an OpenAI-style multipart upload (RFC 7578).

    Form fields come first, then the one file part, as the OpenAI client sends
    them. ``spec`` is a case's ``multipart``: string ``fields`` and a ``file``
    with ``field``, ``name``, ``media_type`` and base64 ``data``.
    """
    boundary = secrets.token_hex(16)
    parts: list[bytes] = []
    for name, value in spec["fields"].items():
        parts.append(
            f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n'
            f"{value}\r\n".encode()
        )
    upload = spec["file"]
    parts.append(
        (
            f"--{boundary}\r\nContent-Disposition: form-data; "
            f'name="{upload["field"]}"; filename="{upload["name"]}"\r\n'
            f"Content-Type: {upload['media_type']}\r\n\r\n"
        ).encode()
        + base64.b64decode(upload["data"])
        + b"\r\n"
    )
    parts.append(f"--{boundary}--\r\n".encode())
    return b"".join(parts), f"multipart/form-data; boundary={boundary}"


def _open(
    request: urllib.request.Request, timeout: float, context: ssl.SSLContext | None
) -> Any:
    return urllib.request.urlopen(request, timeout=timeout, context=context)  # noqa: TID251 - the served recipe's own endpoint, not a provider


# Request fields that steer sampling. A model family may not accept them (diffusion models
# reject temperature, seed, ...); sampling is per-request and never the recipe's business, so
# the harness retries without them rather than failing the recipe.
SAMPLING_PARAMS = frozenset(
    {
        "temperature",
        "top_p",
        "top_k",
        "min_p",
        "seed",
        "min_tokens",
        "logit_bias",
        "bad_words",
        "allowed_token_ids",
        "frequency_penalty",
        "presence_penalty",
        "repetition_penalty",
    }
)


def unsupported_sampling(text: str) -> bool:
    """Does an error body say a sampling parameter is not supported?"""
    lowered = text.lower()
    named = any(name in lowered for name in SAMPLING_PARAMS) or "sampling" in lowered
    return named and any(
        word in lowered
        for word in ("not supported", "unsupported", "not yet supported")
    )


def open_sent(
    url: str,
    body: dict[str, Any],
    headers: dict[str, str],
    timeout: float,
    context: ssl.SSLContext | None,
) -> tuple[Any, dict[str, Any]]:
    """POST a JSON body; when the server refuses a sampling parameter, send it without them.

    Returns the response and the body that was actually sent (with or without them).
    """
    for attempt in (0, 1):
        request = urllib.request.Request(
            url, json.dumps(body).encode(), headers, method="POST"
        )
        try:
            return _open(request, timeout, context), body
        except urllib.error.HTTPError as error:
            text = _http_body(error)
            error.body = text  # type: ignore[attr-defined]  # the body is read once
            stripped = {k: v for k, v in body.items() if k not in SAMPLING_PARAMS}
            if attempt or stripped == body or not unsupported_sampling(text):
                raise
            body = stripped
    raise AssertionError("unreachable")


def open_with_body(
    url: str,
    body: dict[str, Any],
    headers: dict[str, str],
    timeout: float,
    context: ssl.SSLContext | None,
) -> Any:
    """``open_sent``'s response, for a caller that does not need the body sent."""
    return open_sent(url, body, headers, timeout, context)[0]


def _secrets(config: HttpConfig | None) -> list[str]:
    try:
        if config is not None and config.key_file is not None:
            return [config.key_file.read_text(encoding="utf-8").strip()]
    except OSError:
        pass
    return []


#: What a response read can raise that is the recipe's transport, never a sweep fault.
TRANSPORT_ERRORS = (OSError, http.client.HTTPException, ValueError)


def _http_body(error: urllib.error.HTTPError, limit: int = 4096) -> str:
    try:
        return error.read(limit).decode("utf-8", "replace")
    except TRANSPORT_ERRORS:
        return ""
    finally:
        error.close()


def _transport_failure(
    error: BaseException,
    case: str,
    config: HttpConfig | None = None,
    *,
    refused: bool = False,
) -> Failure:
    """A request that failed: the case, the status and the response body travel with it.

    ``refused``: an HTTP error answer while the route demonstrably serves (``smoke_service``),
    so the answer is the recipe's (``SMOKE_REFUSED``).
    """
    secrets = _secrets(config)
    evidence: dict[str, Any] = {"case": case, "error": type(error).__name__}
    body = getattr(error, "body", None)
    if isinstance(error, urllib.error.HTTPError):
        evidence["http_status"] = error.code
        response_body = body or _http_body(error)
        evidence["body"] = excerpt(response_body, secrets=secrets)
        # A temporary answer (busy, overloaded, a gateway in between) is a wait, never a verdict.
        klass = (
            SMOKE_REFUSED
            if refused
            else SMOKE_BUSY
            if http_wait(error.code)
            else "smoke-request"
        )
        if error.code in (401, 403):
            klass = SmokeAuthClass.REFUSAL
            try:
                reply = GatewayAuthReply.model_validate_json(response_body)
            except ValueError:
                pass  # An untyped denial cannot authorize renewal retries.
            else:
                if reply.renewable:
                    klass = CLIENT_CREDENTIAL
        return classify("smoke", f"case.{case}", f"HTTP {error.code}", klass, evidence)
    if body is not None:  # a 200 whose body was not the JSON we expected
        evidence["http_status"] = getattr(error, "http_status", None)
        evidence["body"] = excerpt(body, secrets=secrets)
    return classify(
        "smoke",
        f"case.{case}",
        f"{type(error).__name__}: {error}",
        "smoke-timeout",
        {**evidence, "message": excerpt(error, 500, secrets)},
    )


def answered_error(error: BaseException) -> bool:
    """Did the route answer with a final error: an HTTP error that is no wait and no key refusal?"""
    return (
        isinstance(error, urllib.error.HTTPError)
        and not http_wait(error.code)
        and error.code not in (401, 403)
    )


def _serves(ask: Callable[[], object] | None) -> bool:
    """Asked again, does a request the engine answered in this run still get a 2xx that
    passes the case's checks?"""
    if ask is None:
        return False
    try:
        ask()
    except (AssertionFailed, *TRANSPORT_ERRORS):
        return False
    return True


def case_render_failure(
    error: CaseRenderError, config: HttpConfig | None = None
) -> Failure:
    """A case the recipe's own documents cannot render: its typed failure, never a retry."""
    return _assertion_failure(AssertionFailed(str(error)), "cases", config)


def _assertion_failure(
    error: AssertionFailed, case: str, config: HttpConfig | None = None
) -> Failure:
    secrets = _secrets(config)
    return classify(
        "smoke",
        f"case.{case}",
        str(error),
        "smoke-assertion",
        {
            "case": case,
            "assertion": error.kind,
            "value": excerpt(error.value, 500, secrets)
            if error.value is not None
            else None,
            "http_status": getattr(error, "http_status", None),
            "body": excerpt(getattr(error, "body", ""), secrets=secrets),
        },
    )


def stream_lines(
    response: Any, last_progress: Callable[[], float], window: float
) -> Iterator[bytes]:
    """Read available bytes, not a blocking line iterator.

    read1 returns partial lines too: heartbeat and unterminated trickles cannot
    keep an iterator blocked forever. Each socket read also has the window as
    its timeout. Only the caller's semantic output advances last_progress.
    """
    pending = b""
    for _ in itertools.count():
        if time.monotonic() - last_progress() >= window:
            raise TimeoutError("stream stalled without semantic output")
        chunk = response.read1(65536)
        if time.monotonic() - last_progress() >= window:
            raise TimeoutError("stream stalled without semantic output")
        if not chunk:
            if pending:
                yield pending
            return
        pending += chunk
        lines = pending.split(b"\n")
        pending = lines.pop()
        yield from lines
        if len(pending) > 65536:
            raise AssertionFailed("stream event exceeds its bound")


@dataclass(frozen=True)
class SseChunk:
    """One parsed ``data:`` event of a chat stream; ``error`` holds an engine error event."""

    data: dict[str, Any]
    error: Any = None


def sse_chunks(
    response: Any,
    last_progress: Callable[[], float],
    window: float,
    check: Callable[[], None] | None = None,
) -> Iterator[SseChunk]:
    """The JSON events of a server-sent chat stream, up to ``[DONE]``.

    ``check`` runs before each line (a caller's stop or deadline raises there). An
    ``event: error`` frame or a chunk with an ``error`` field comes with ``error`` set.
    """
    event_name = ""
    for raw in stream_lines(response, last_progress, window):
        if check is not None:
            check()
        line = raw.decode("utf-8", "replace").strip()
        if not line:
            event_name = ""
        elif line.startswith("event:"):
            event_name = line[6:].strip()
        if not line.startswith("data:"):
            continue
        payload = line[5:].strip()
        if payload == "[DONE]":
            return
        chunk = json.loads(payload)
        if not isinstance(chunk, dict):
            continue
        failed = chunk.get("error") is not None or event_name == "error"
        yield SseChunk(chunk, chunk.get("error", chunk) if failed else None)


def stream_probe(
    base: str, alias: str, config: HttpConfig, facts: ChatFacts | None = None
) -> dict[str, Any]:
    """One short streamed completion: time to first token and tokens per second.

    The request follows the route's declared reasoning facts like the fallback serving checks
    (``bounded_chat_body``): thinking off where a switch exists, the route's own output
    allowance where it is always on. An empty stream keeps the error event, last
    finish_reason and usage in its failure value.
    """
    body = {
        "model": alias,
        "messages": [{"role": "user", "content": PERF_PROMPT}],
        "max_tokens": PERF_TOKENS,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    body = bounded_chat_body(body, facts)
    headers = {
        **config.headers(),
        "Content-Type": "application/json",
        "Accept": "text/event-stream",
    }
    started = time.monotonic()
    first = last = None
    pieces = 0
    usage_tokens: int | None = None
    usage_seen: dict[str, Any] = {}
    finish_reason: str | None = None
    error_event: Any = None

    def last_output() -> float:
        return last if last is not None else started

    def cancelled() -> None:
        if config.cancelled is not None and config.cancelled.is_set():
            raise TimeoutError("smoke lane observation budget exhausted")

    with open_with_body(
        base.rstrip("/") + "/chat/completions",
        body,
        headers,
        config.case_timeout,
        config.context(),
    ) as response:
        for event in sse_chunks(response, last_output, config.case_timeout, cancelled):
            chunk = event.data
            if event.error is not None:
                error_event = event.error
            usage = chunk.get("usage")
            if isinstance(usage, dict) and isinstance(
                usage.get("completion_tokens"), int
            ):
                usage_tokens = usage["completion_tokens"]
                details = usage.get("completion_tokens_details") or {}
                usage_seen = {
                    "completion_tokens": usage_tokens,
                    "reasoning_tokens": details.get("reasoning_tokens"),
                }
            for choice in chunk.get("choices") or []:
                finish_reason = choice.get("finish_reason") or finish_reason
                delta = choice.get("delta") or {}
                text = (
                    delta.get("content")
                    or delta.get("reasoning_content")
                    or delta.get("reasoning")
                )
                if text:
                    now = time.monotonic()
                    first = first if first is not None else now
                    last = now
                    pieces += 1
                    if config.on_progress is not None:
                        config.on_progress()
            if pieces >= PERF_TOKENS:
                break
    if first is None or last is None:
        seen = {
            "error": error_event,
            "finish_reason": finish_reason,
            "usage": usage_seen or None,
        }
        if error_event is not None:
            raise AssertionFailed(
                "the stream ended with an engine error event", seen, ENGINE_ERROR
            )
        if finish_reason == "length":
            raise AssertionFailed(
                "the token budget ended before any visible content",
                seen,
                "token-budget",
            )
        raise AssertionFailed("the stream produced no tokens", seen, "no-tokens")
    tokens = usage_tokens or pieces
    span = last - first
    return {
        "ttft_ms": round((first - started) * 1000, 1),
        "tokens": tokens,
        "tokens_per_second": round((tokens - 1) / span, 2)
        if tokens > 1 and span > 0
        else None,
        "total_ms": round((last - started) * 1000, 1),
    }


def _fallback_cases(
    recipe: Recipe, alias: str, facts: ChatFacts | None = None
) -> list[dict[str, Any]]:
    """Cases from the recipe's own declared serving checks when no reviewed smoke exists."""
    cases: list[dict[str, Any]] = [
        {
            "id": "models",
            "method": "GET",
            "path": "/models",
            "body": None,
            "timeout_seconds": 60,
            "max_response_bytes": 262144,
            "assertions": [{"kind": "path.nonempty", "path": "data"}],
        }
    ]
    for check in recipe.checks:
        request = check.get("request") or {}
        if check.get("kind") == "openai.chat" and isinstance(request.get("body"), dict):
            body = bounded_chat_body(
                {**request["body"], "model": alias, "stream": False}, facts
            )
            # Answerable only when the recipe's facts shaped the request: without them the
            # declared check is sent as written and holds to what it always held to.
            assertions: list[dict[str, Any]] = [
                {"kind": "path.nonempty", "path": "choices"}
            ]
            if facts is not None:
                assertions.append({"kind": "chat.nonempty"})
            cases.append(
                {
                    "id": str(check.get("name", "chat")),
                    "method": "POST",
                    "path": "/chat/completions",
                    "body": body,
                    "timeout_seconds": 180,
                    "max_response_bytes": 262144,
                    "assertions": assertions,
                }
            )
    return cases


def run_realtime_case(
    base: str, case: dict[str, Any], config: HttpConfig
) -> dict[str, Any]:
    """A ``transport: websocket`` case: one scripted realtime session, judged like any other.

    The session's outcome is a small document the case's assertions read; the time from
    ``response.create`` to the first audio delta is the run's ``perf.ttft_ms``.
    """
    timeout = min(float(case.get("timeout_seconds", 180)), config.case_timeout)
    headers = {
        name: value
        for name, value in config.headers().items()
        if name == "Authorization"
    }
    started = time.monotonic()
    outcome = run_session(
        realtime_url(base, str(case["model"])),
        headers,
        config.context(),
        base64.b64decode(case["audio"]),
        timeout,
    )
    document = outcome.document()
    text = json.dumps(document)
    try:
        check_assertions(document, text, list(case.get("assertions", [])))
    except AssertionFailed as error:
        error.body = text  # type: ignore[attr-defined]  # evidence for the result row
        raise
    record: dict[str, Any] = {
        "case_id": case.get("id"),
        "method": "GET",
        "path": case["path"],
        "latency_ms": round((time.monotonic() - started) * 1000, 1),
        "audio_seconds": round(outcome.audio_seconds, 2),
    }
    if outcome.first_audio_ms is not None:
        record["perf"] = {"ttft_ms": outcome.first_audio_ms}
    quality = check_quality(
        str(case.get("id")), document, text, list(case.get("quality_assertions", []))
    )
    if quality:
        record["quality"] = quality
    return record


def run_case(base: str, case: dict[str, Any], config: HttpConfig) -> dict[str, Any]:
    if case.get("transport") == "websocket":
        return run_realtime_case(base, case, config)
    body = case.get("body")
    method = str(case.get("method", "GET"))
    headers = dict(config.headers())
    data = None
    if method == "POST":
        data = json.dumps(body).encode()
        headers["Content-Type"] = "application/json"
    if case.get("response") == "audio":
        headers["Accept"] = "application/octet-stream"  # as the OpenAI SDK asks
    multipart = case.get("multipart")
    if isinstance(multipart, dict):
        data, headers["Content-Type"] = encode_multipart(multipart)
    url = base.rstrip("/") + str(case["path"])
    limit = int(case.get("max_response_bytes", 262144))
    timeout = min(float(case.get("timeout_seconds", 180)), config.case_timeout)
    started = time.monotonic()
    if method == "POST" and isinstance(body, dict) and multipart is None:
        opened = open_with_body(url, body, headers, timeout, config.context())
    else:
        request = urllib.request.Request(url, data, headers, method=method)
        opened = _open(request, timeout, config.context())
    with opened as response:
        status = int(getattr(response, "status", 200))
        content_type = str(getattr(response, "headers", {}).get("Content-Type", ""))
        raw = response.read(limit + 1)
    if len(raw) > limit:
        raise AssertionFailed("response exceeds its bound")
    text = raw.decode("utf-8", "replace")

    try:
        if case.get("response") == "audio":
            # A binary reply is judged by its type and what decodes from it. A body
            # that is not audio (an error page, JSON) stays in the failure row.
            text = text[:4096] if not content_type.lower().startswith("audio/") else ""
            facts = wav_facts(raw)
            document: Any = {
                "content_type": content_type,
                "audio": None if facts is None else asdict(facts),
            }
        else:
            document = strict_json(text)
        check_assertions(document, text, list(case.get("assertions", [])))
    except (AssertionFailed, ValueError) as error:
        error.body = text  # type: ignore[attr-defined]  # evidence for the result row
        error.http_status = status  # type: ignore[attr-defined]
        raise
    record: dict[str, Any] = {
        "case_id": case.get("id"),
        "method": method,
        "path": case["path"],
        "http_status": status,
        "latency_ms": round((time.monotonic() - started) * 1000, 1),
        "response_bytes": len(raw),
    }
    quality = check_quality(
        str(case.get("id")), document, text, list(case.get("quality_assertions", []))
    )
    if quality:
        record["quality"] = quality
    return record


#: The case name of the structured-output probe in a smoke's quality checks.
STRUCTURED_OUTPUT_CASE = "structured-output"
STRUCTURED_OUTPUT_SECONDS = 60.0
# One valid document only, so the reply is judged with ``path.json-equals``.
_STRUCTURED_ANSWER = {"status": "ok"}
_STRUCTURED_SCHEMA = {
    "type": "object",
    "properties": {"status": {"type": "string", "enum": ["ok"]}},
    "required": ["status"],
    "additionalProperties": False,
}


def quality_case(
    base: str,
    case: dict[str, Any],
    config: HttpConfig,
    served: Callable[[], object] | None,
) -> tuple[dict[str, Any] | None, str | None]:
    """Run a case whose outcome is information, never the recipe's verdict.

    ``(record, None)``: the route answered 2xx JSON; the ``run_case`` record keeps its
    ``http_status``, ``latency_ms`` and ``quality``. ``(None, answer)``: the answer is the
    route's own: a 2xx that is no JSON reply, or a final HTTP error while the request the
    engine last answered in this run (``served``) still passes when asked again.
    ``(None, None)``: nothing is known: a wait, a key refusal, no answer, or an error the
    engine may have died with (the next smoke and the exit reports own that).
    """
    try:
        return run_case(base, case, config), None
    except urllib.error.HTTPError as error:
        if not (answered_error(error) and _serves(served)):
            return None, None
        answer = f"HTTP {error.code}: {getattr(error, 'body', '')}"
    except (AssertionFailed, ValueError) as error:  # a 2xx that is no chat reply
        answer = str(error)
    except TRANSPORT_ERRORS:
        return None, None
    return None, excerpt(answer, 120, _secrets(config))


def structured_output_probe(
    base: str,
    alias: str,
    config: HttpConfig,
    facts: ChatFacts,
    served: Callable[[], object] | None,
) -> list[dict[str, Any]]:
    """One ``json_schema`` request to a route whose facts claim structured output.

    A quality check, never a failure: the sweep proves the recipe runs, and a route that
    refuses the schema or answers outside it gets a note that its ``structured_output``
    fact needs a look (``quality_case`` decides what is the route's answer).
    """
    if config.cancelled is not None and config.cancelled.is_set():
        return []
    body = bounded_chat_body(
        {
            "model": alias,
            "messages": [{"role": "user", "content": "Reply with the status ok."}],
            "max_tokens": PERF_TOKENS,
            "stream": False,
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "status", "schema": _STRUCTURED_SCHEMA},
            },
        },
        facts,
    )
    expected = f"content {json.dumps(_STRUCTURED_ANSWER)} under response_format"
    case = {
        "id": STRUCTURED_OUTPUT_CASE,
        "method": "POST",
        "path": "/chat/completions",
        "body": body,
        "timeout_seconds": STRUCTURED_OUTPUT_SECONDS,
        "assertions": [],
        "quality_assertions": [
            {
                "kind": "path.json-equals",
                "path": "choices.0.message.content",
                "value": _STRUCTURED_ANSWER,
                "expected": expected,
            }
        ],
    }
    record, answer = quality_case(base, case, config, served)
    if record is not None:
        return record.get("quality", [])
    if answer is None:
        return []
    return [
        {
            "case": STRUCTURED_OUTPUT_CASE,
            "expected": expected,
            "got": answer,
            "ok": False,
        }
    ]


def speech_voice(api: RecipeApi | None) -> str | None:
    """The first voice of an ``audio_speech`` api document: the sweep's TTS voice."""
    return api.api.voices[0] if api and isinstance(api.api, AudioSpeechApi) else None


def has_chat(recipe: Recipe, cases: list[dict[str, Any]]) -> bool:
    return any(
        str(c.get("path", "")).endswith("/chat/completions") for c in cases
    ) or any(c.get("kind") == "openai.chat" for c in recipe.checks)


def smoke_service(
    recipe: Recipe,
    definitions: Definitions,
    base: str,
    alias: str,
    config: HttpConfig,
    facts: ChatFacts | None = None,
) -> SmokeResult:
    started = time.monotonic()
    result = SmokeResult(ok=False, kind="service")
    cases: list[dict[str, Any]] = []
    try:
        cases = definitions.service_cases(
            recipe.key, alias, speech_voice(definitions.recipe_api(recipe.slug))
        ) or _fallback_cases(recipe, alias, facts)
    except CaseRenderError as error:  # only the recipe's own gap; sweep faults crash
        result.failure = case_render_failure(error, config)
    # The last request the engine answered with 2xx in this run: asked again when a later one
    # gets an error answer. Still 2xx: the route serves, so that answer is the recipe's. Only a
    # POST counts: the gateway answers GET /models from its own config, engine or not.
    served: Callable[[], object] | None = None
    try:
        if result.failure is None and has_chat(recipe, cases):
            result.perf = stream_probe(base, alias, config, facts)
            served = functools.partial(stream_probe, base, alias, config, facts)
    except AssertionFailed as error:
        result.failure = _assertion_failure(error, "stream", config)
    except TRANSPORT_ERRORS as error:
        result.failure = _transport_failure(error, "stream", config)
    if result.failure is None:
        for case in cases:
            try:
                record = run_case(base, case, config)
                result.quality.extend(record.pop("quality", []))
                if "perf" in record:
                    result.perf = {**(result.perf or {}), **record.pop("perf")}
                result.cases.append(record)
                if case.get("method") == "POST":
                    served = functools.partial(run_case, base, case, config)
                if config.on_progress is not None:
                    config.on_progress()
            except AssertionFailed as error:
                result.failure = _assertion_failure(error, str(case.get("id")), config)
            except TRANSPORT_ERRORS as error:
                # Only a POST error is the engine's: the gateway answers GET /models itself.
                refused = (
                    case.get("method") == "POST"
                    and answered_error(error)
                    and _serves(served)
                )
                result.failure = _transport_failure(
                    error, str(case.get("id")), config, refused=refused
                )
            if result.failure is not None:
                break
    # After the functional cases: one engine per lane, so a probe that upsets the engine
    # never costs the verdict those cases already gave.
    if result.failure is None and facts is not None and facts.api.structured_output:
        result.quality.extend(
            structured_output_probe(base, alias, config, facts, served)
        )
    result.ok = result.failure is None
    result.seconds = round(time.monotonic() - started, 2)
    return result


def smoke_readiness(run_id: str) -> SmokeResult:
    """Non-OpenAI recipes: the run is healthy and routed (the caller verified); nothing more is claimed."""
    return SmokeResult(
        ok=True,
        kind="readiness-only",
        cases=[{"case_id": "readiness", "run_id": run_id}],
    )

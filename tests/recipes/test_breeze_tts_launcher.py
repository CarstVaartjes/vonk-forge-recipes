"""The Breeze TTS launcher turns OpenAI's JSON speech request into the creator's form."""

from __future__ import annotations

import asyncio
import importlib.util
import json
import re
from typing import Any
from urllib.parse import parse_qsl

from repo_root import ROOT

ADAPTER = ROOT / "adapters/audio/castlenthesky-breeze-tts-server"
SPEECH = "/v1/audio/speech"


def _launcher() -> Any:
    spec = importlib.util.spec_from_file_location("breeze_serve", ADAPTER / "serve.py")
    assert spec
    assert spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _call(
    path: str, content_type: bytes, body: bytes
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Send one POST through the middleware; return what the app saw and what the client got."""
    seen: dict[str, Any] = {}
    sent: list[dict[str, Any]] = []

    async def app(scope: Any, receive: Any, send: Any) -> None:
        message = await receive()
        seen.update(headers=dict(scope["headers"]), body=message["body"])

    async def receive() -> dict[str, Any]:
        return {"type": "http.request", "body": body, "more_body": False}

    async def send(message: dict[str, Any]) -> None:
        sent.append(message)

    scope = {
        "type": "http",
        "method": "POST",
        "path": path,
        "headers": [
            (b"content-type", content_type),
            (b"content-length", str(len(body)).encode()),
        ],
    }
    asyncio.run(_launcher().OpenAISpeech(app)(scope, receive, send))
    return seen, sent


def test_openai_json_reaches_the_app_as_the_creators_form() -> None:
    request = {
        "model": "breeze-tts-2",
        "input": "Hello (laugh)",
        "voice": "default",
        "instructions": "A warm narrator.",
        "speed": 1.25,
    }
    seen, _ = _call(SPEECH, b"application/json", json.dumps(request).encode())
    assert seen["headers"][b"content-type"] == b"application/x-www-form-urlencoded"
    assert int(seen["headers"][b"content-length"]) == len(seen["body"])
    assert dict(parse_qsl(seen["body"].decode())) == {
        "text": "Hello (laugh)",
        "instruction": "A warm narrator.",
        "speed": "1.25",
        "response_format": "wav",
    }


def test_a_saved_voice_and_the_creators_own_fields_pass_on() -> None:
    request = {
        "input": "Hi",
        "voice": "narrator_m",
        "response_format": "pcm",
        "cfg_scale": 3,
        "stream": False,
    }
    seen, _ = _call(
        SPEECH, b"application/json; charset=utf-8", json.dumps(request).encode()
    )
    assert dict(parse_qsl(seen["body"].decode())) == {
        "text": "Hi",
        "voice": "narrator_m",
        "response_format": "pcm",
        "cfg_scale": "3",
        "stream": "false",
    }


def test_a_multipart_request_and_other_routes_pass_through_untouched() -> None:
    body = b"--x\r\n--x--\r\n"
    for path, content_type in (
        (SPEECH, b"multipart/form-data; boundary=x"),
        ("/v1/voices", b"application/json"),
    ):
        seen, sent = _call(path, content_type, body)
        assert seen["body"] == body
        assert seen["headers"][b"content-type"] == content_type
        assert not sent


def test_a_body_that_is_not_a_json_object_is_a_400_the_app_never_sees() -> None:
    for body in (b"not json", b'["a"]'):
        seen, sent = _call(SPEECH, b"application/json", body)
        assert not seen
        assert sent[0]["status"] == 400
        assert "detail" in json.loads(sent[1]["body"])


def test_the_form_fields_it_writes_are_fields_of_the_creators_speech_route() -> None:
    source = (ADAPTER / "yggdrasil_breeze_api.py").read_text()
    route = source[source.index('@app.post("/v1/audio/speech")') :]
    route = route[: route.index(") -> Response:")]
    fields = set(
        re.findall(r"^\s+(\w+): [^=\n]+= (?:Form|File)\(", route, re.MULTILINE)
    )
    written = {_launcher().OPENAI_TO_FORM[name] for name in _launcher().OPENAI_TO_FORM}
    assert written | {"voice", "speed", "response_format"} <= fields

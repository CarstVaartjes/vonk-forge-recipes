# SPDX-License-Identifier: Apache-2.0
"""Run the creator's Breeze TTS 2 server (yggdrasil_breeze_api.py, unchanged) behind the platform's flags.

The platform's ``pytorch-server`` harness launches ``pytorch-server --served-model-name N --host H --port P``.
The creator's server takes the model directory and ``--host``/``--port``, and reads its fast mode and the rest
of its settings from the environment (the recipe sets what compose.gb10.yml sets). The model is the pinned
Model mounted at ``/models``.

The creator's speech route is multipart form (``text``, ``instruction``, ``voice``, ``speed``,
``response_format``); the platform's gateway sends OpenAI's JSON (``input``, ``instructions``, ``voice``,
``speed``, ``response_format``). A JSON request to the speech route is turned into the form the creator's
route reads before it reaches the app; a multipart request, and every other route, pass through untouched.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Awaitable, Callable, MutableMapping
from typing import Any
from urllib.parse import urlencode

Scope = MutableMapping[str, Any]
Message = MutableMapping[str, Any]
Receive = Callable[[], Awaitable[Message]]
Send = Callable[[Message], Awaitable[None]]
ASGIApp = Callable[[Scope, Receive, Send], Awaitable[None]]

MODEL_DIR = "/models"
SPEECH_PATH = "/v1/audio/speech"
# OpenAI's field names to the creator's form fields. A field named in neither is passed on as it is, so the
# creator's own extensions (cfg_scale, seed, ...) still work and a misspelling is still the creator's 400.
OPENAI_TO_FORM = {"input": "text", "instructions": "instruction"}
# OpenAI sends a voice name on every request; the creator's `voice` is a saved voice's id, absent to design one.
NO_SAVED_VOICE = "default"
# OpenAI's default is mp3, which the creator's route does not produce; headerless pcm is not playable.
DEFAULT_RESPONSE_FORMAT = "wav"
FORM_CONTENT_TYPE = b"application/x-www-form-urlencoded"


def form_from_openai_json(body: bytes) -> bytes:
    """The creator's form for an OpenAI JSON speech request; ValueError names a body that is not one."""
    try:
        request = json.loads(body)
    except ValueError as error:
        raise ValueError(f"request body is not JSON: {error}") from error
    if not isinstance(request, dict):
        raise ValueError("request body must be a JSON object")
    request.pop("model", None)  # one model is served; the route has no model field
    request.setdefault("response_format", DEFAULT_RESPONSE_FORMAT)
    fields: list[tuple[str, str]] = []
    for name, value in request.items():
        if value is None or (name == "voice" and value == NO_SAVED_VOICE):
            continue
        text = json.dumps(value) if isinstance(value, bool) else str(value)
        fields.append((OPENAI_TO_FORM.get(name, name), text))
    return urlencode(fields).encode()


async def _bad_request(detail: str, send: Send) -> None:
    """The 400 the creator's routes answer with: a JSON body with a `detail`."""
    body = json.dumps({"detail": detail}).encode()
    headers = [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode())]
    await send({"type": "http.response.start", "status": 400, "headers": headers})
    await send({"type": "http.response.body", "body": body})


class OpenAISpeech:
    """Pure ASGI middleware: OpenAI JSON on the speech route becomes the creator's form."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if not self._is_openai_speech(scope):
            await self.app(scope, receive, send)
            return
        body = b""
        more = True
        while more:
            message = await receive()
            body += message.get("body", b"")
            more = message.get("more_body", False)
        try:
            form = form_from_openai_json(body)
        except ValueError as error:
            await _bad_request(str(error), send)
            return
        headers = [
            (name, value)
            for name, value in scope["headers"]
            if name not in (b"content-type", b"content-length")
        ]
        headers += [(b"content-type", FORM_CONTENT_TYPE), (b"content-length", str(len(form)).encode())]
        delivered = False

        async def replay() -> Message:
            nonlocal delivered
            if not delivered:
                delivered = True
                return {"type": "http.request", "body": form, "more_body": False}
            return await receive()

        await self.app({**scope, "headers": headers}, replay, send)

    @staticmethod
    def _is_openai_speech(scope: Scope) -> bool:
        if scope["type"] != "http" or scope["method"] != "POST" or scope["path"] != SPEECH_PATH:
            return False
        content_type = dict(scope["headers"]).get(b"content-type", b"")
        return content_type.split(b";")[0].strip().lower() == b"application/json"


def main() -> None:
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--served-model-name", default="breeze-tts-2")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    flags, _ = parser.parse_known_args()

    sys.argv = [sys.argv[0], MODEL_DIR, "--host", flags.host, "--port", str(flags.port)]
    import yggdrasil_breeze_api as breeze

    breeze.app.add_middleware(OpenAISpeech)
    breeze.main()


if __name__ == "__main__":
    main()

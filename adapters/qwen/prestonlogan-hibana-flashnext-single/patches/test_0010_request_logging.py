"""Regression test for 0010-request-logging.patch, run in the image build.

One JSON line per HTTP request must reach stdout after the response (including an SSE body) is sent, with the HTTP
method/path/status alongside the generation counters the handlers attach to scope["state"]["log"]. The healthcheck
and scraper paths stay out of the log.
"""
import asyncio
import contextlib
import io
import json
import os

from hibana.api.server import RequestLogMiddleware


async def receive():
    return {"type": "http.request", "body": b"", "more_body": False}


async def send(message):
    return None


def make_app(stats=True, error=False):
    async def app(scope, receive, send):
        if error:
            raise RuntimeError("boom")
        if stats:
            scope.setdefault("state", {})["log"] = {
                "prompt_tokens": 12, "completion_tokens": 7,
                "cached_tokens": 3, "finish_reason": "stop",
            }
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"ok"})
    return app


def run(app, path="/v1/chat/completions", **env):
    keys = ("HIBANA_LOG_REQUESTS", "HIBANA_LOG_IGNORE")
    old = {k: os.environ.get(k) for k in keys}
    os.environ.update(env)
    try:
        scope = {"type": "http", "method": "POST", "path": path, "query_string": b""}
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            try:
                asyncio.run(RequestLogMiddleware(app, ignore=os.environ.get("HIBANA_LOG_IGNORE", ""))(
                    scope, receive, send))
            except RuntimeError as exc:
                assert str(exc) == "boom", exc
        return [json.loads(line) for line in out.getvalue().splitlines()]
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


lines = run(make_app())
assert len(lines) == 1, lines
line = lines[0]
assert line["method"] == "POST" and line["path"] == "/v1/chat/completions", line
assert line["status"] == 200 and line["ts"].endswith("Z"), line
assert line["rid"] and line["ms"] >= 0, line
assert line["prompt_tokens"] == 12 and line["completion_tokens"] == 7, line
assert line["cached_tokens"] == 3 and line["finish_reason"] == "stop", line

# The Docker healthcheck must not bury real traffic, and both knobs must work.
assert run(make_app(), path="/health") == []
assert run(make_app(), path="/ready") == []
assert run(make_app(), path="/metrics") == []
assert run(make_app(), HIBANA_LOG_REQUESTS="0") == []
assert run(make_app(), HIBANA_LOG_IGNORE="/v1/chat/completions") == []

# A failing request still gets exactly one line, with the exception and a 500.
lines = run(make_app(stats=False, error=True))
assert len(lines) == 1 and lines[0]["status"] == 500 and "boom" in lines[0]["error"], lines

# Non-HTTP scopes (lifespan/shutdown) pass through without a line.
out = io.StringIO()
with contextlib.redirect_stdout(out):
    asyncio.run(RequestLogMiddleware(make_app())({"type": "lifespan"}, receive, send))
assert out.getvalue() == "", out.getvalue()

print("0010-request-logging: ok")

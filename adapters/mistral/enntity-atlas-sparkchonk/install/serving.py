# SPDX-License-Identifier: AGPL-3.0-only
"""A single Atlas owner multiplexes committed pieces onto loopback SSE connections."""

import codecs
import json
import queue
import signal
import sys
import threading
import time
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import completions
import sessions
import tool_calls


@dataclass
class Job:
    body: dict
    events: queue.SimpleQueue = field(default_factory=queue.SimpleQueue)
    tokens: list = field(default_factory=list)


class Dispatch:
    def __init__(self, runner, window=0.006):
        self.runner = runner
        self.window = window
        self.jobs = queue.Queue(maxsize=128)
        self.worker = threading.Thread(target=self.work, daemon=True)
        self.worker.start()

    def close(self):
        self.jobs.put(None)
        self.worker.join()

    def work(self):
        if getattr(self.runner.args, "sessions", False):
            return sessions.run(self)
        while (first := self.jobs.get()) is not None:
            group = [first]
            deadline = time.monotonic() + self.window
            closing = False
            while len(group) < self.runner.args.lanes:
                try:
                    job = self.jobs.get(timeout=max(0, deadline - time.monotonic()))
                except queue.Empty:
                    break
                if job is None:
                    closing = True
                    break
                group.append(job)
            try:
                # The raw completion and scoring paths have no draft state.
                if len(group) > 1 and any(
                    item.body.get("cache") or item.body.get("logprobs")
                    for item in group
                ):
                    for item in group:
                        self.execute([item])
                else:
                    self.execute(group)
            except Exception as exc:  # noqa: BLE001 - every waiter must be unblocked
                for job in group:
                    job.events.put(exc)
            if closing:
                return

    def execute(self, group):
        r = self.runner
        bodies = [j.body for j in group]
        r.child.stdin.write(json.dumps(bodies if len(group) > 1 else bodies[0]) + "\n")
        r.child.stdin.flush()
        while True:
            event = r.read()
            if "chunk" not in event:
                break
            job = group[event["lane"]]
            piece = event["chunk"]
            job.tokens.extend(piece)
            job.events.put(piece)
        rows = event["batch"] if len(group) > 1 else [event]
        if len(rows) != len(group):
            raise RuntimeError("Atlas returned the wrong number of requests")
        for j, row in zip(group, rows):
            if j.body["stream"] and j.tokens != row["ids"]:
                raise RuntimeError("Stream and final tokens differ")
            j.events.put(row)


def pieces(tokenizer, eos, events, limit, raw=False, tools=None):
    """Emit complete Unicode from Tekken byte tokens. Never mix thought and answer."""
    decoder = codecs.getincrementaldecoder("utf8")("replace")
    field_name = "content"
    seen = 0
    tool_ids = []
    tool_index = 0
    while True:
        part = events.get()
        if isinstance(part, Exception):
            raise part
        if isinstance(part, dict):
            raise RuntimeError("Truncated Atlas stream")  # noqa: TRY004 - final result arrived early
        if not isinstance(part, list):
            raise TypeError("Unexpected Atlas event")
        for token in part:
            seen += 1
            final = token == eos or seen == limit
            if tools is not None and (
                tool_ids or (field_name == "content" and token == 9)
            ):
                # Never emit executable fragments of incomplete calls. Stream each
                # validated call as soon as the next tool delimiter or EOS arrives,
                # and never leak truncated Tekken tool markup into visible content.
                if not tool_ids:
                    tail = decoder.decode(b"", final=True)
                    if tail:
                        yield {"content": tail}, seen, None
                    tool_ids.append(token)
                    if not final:
                        continue
                elif token == 9:
                    completed = tool_calls.parse_one(tools, tool_ids)
                    if completed is not None:
                        yield (
                            {"tool_calls": [{"index": tool_index, **completed}]},
                            seen,
                            None,
                        )
                        tool_index += 1
                        tool_ids = [token]
                        if not final:
                            continue
                    else:
                        tool_ids.append(token)
                        if not final:
                            continue
                else:
                    tool_ids.append(token)
                    if not final:
                        continue
                if token != eos:
                    yield {}, seen, "length"
                    return
                text, calls = tool_calls.parse(tools, tool_ids)
                if calls:
                    yield (
                        {
                            "tool_calls": [
                                {"index": tool_index + i, **c}
                                for i, c in enumerate(calls)
                            ]
                        },
                        seen,
                        None,
                    )
                    tool_index += len(calls)
                if tool_index > 0:
                    yield {}, seen, "tool_calls"
                else:
                    if text:
                        yield {"content": text}, seen, None
                    yield {}, seen, "stop"
                return
            control = not raw and token in (34, 35)
            data = (
                b""
                if control or token in (eos, 2)
                else tokenizer.id_to_byte_piece(token)
            )
            text = decoder.decode(data, final=control or final)
            if text:
                yield {field_name: text}, seen, None
            if control:
                decoder.reset()
                field_name = "reasoning" if token == 34 else "content"
            if final:
                yield {}, seen, "stop" if token == eos else "length"
                return


class Handler(BaseHTTPRequestHandler):
    def send(self, status, obj):
        data = json.dumps(obj).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        r = self.server.runner
        if r.child.poll() is not None:
            self.send(503, {"error": "Atlas exited"})
        elif self.path == "/health":
            self.send(200, r.info)
        elif self.path == "/v1/models":
            self.send(
                200, {"object": "list", "data": [{"id": r.model, "object": "model"}]}
            )
        else:
            self.send(404, {})

    def do_POST(self):
        if not self.server.slots.acquire(blocking=False):
            return self.send(503, {"error": "Server busy"})
        try:
            return self.handle_request()
        finally:
            self.server.slots.release()

    def handle_request(self):
        if self.path not in ("/v1/chat/completions", "/v1/completions", "/tokenize"):
            return self.send(404, {})
        r = self.server.runner
        image_slot = False
        try:
            try:
                size = int(self.headers.get("Content-Length", 0))
                if not 0 < size <= 16777216:
                    raise ValueError("Expected a JSON request up to 16 MiB")
                req = json.loads(self.rfile.read(size))
                raw = self.path == "/v1/completions"
                if (
                    not raw
                    and isinstance(req, dict)
                    and any(
                        isinstance(m, dict) and isinstance(m.get("content"), list)
                        for m in (req.get("messages") or [])
                    )
                ):
                    # Bound memory before decoding images. Each slot can hold four full
                    # grids while the single Atlas process is busy with another request.
                    if not self.server.image_slots.acquire(blocking=False):
                        return self.send(503, {"error": "Server busy"})
                    image_slot = True
                if (
                    not raw
                    and self.path == "/v1/chat/completions"
                    and "X-Session-Id" in self.headers
                ):
                    if (
                        not isinstance(req, dict)
                        or "session_id" in req
                        or "cache_salt" in req
                    ):
                        raise ValueError("Use one session identifier")
                    req["session_id"] = self.headers["X-Session-Id"]
                body = r.prepare(req, tokenize=self.path == "/tokenize", raw=raw)
                if self.path == "/tokenize":
                    return self.send(
                        200, {"count": len(body["ids"]), "tokens": body["ids"]}
                    )
                job = Job(body)
                self.server.dispatch.jobs.put_nowait(job)
            except queue.Full:
                return self.send(503, {"error": "Queue full"})
            except (ValueError, TypeError) as exc:
                return self.send(400, {"error": str(exc)})
            if not body["stream"]:
                obj = job.events.get()
                if isinstance(obj, Exception):
                    return self.send(500, {"error": str(obj)})
                if raw:
                    return self.send(200, completions.response(r, req, body, obj))
                return self.send(200, r.response(obj, req.get("model", r.model), req))
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True
            try:
                self.stream(job, req)
            except (BrokenPipeError, ConnectionResetError):
                pass  # The owner still drains all lanes, including disconnected ones.
            except (RuntimeError, TypeError, ValueError, OSError) as exc:
                self.event({"error": str(exc)})
        finally:
            if image_slot:
                self.server.image_slots.release()

    def event(self, obj):
        self.wfile.write(b"data: " + json.dumps(obj).encode() + b"\n\n")
        self.wfile.flush()

    def stream(self, job, req):
        r = self.server.runner
        raw = getattr(self, "path", "") == "/v1/completions"
        header = {
            "id": ("cmpl-" if raw else "chatcmpl-") + str(time.time_ns()),
            "object": "text_completion" if raw else "chat.completion.chunk",
            "created": int(time.time()),
            "model": req.get("model", r.model),
        }

        def send(delta, finish=None):
            payload = {"text": delta.get("content", "")} if raw else {"delta": delta}
            self.event(
                dict(header, choices=[{"index": 0, **payload, "finish_reason": finish}])
            )

        if not raw:
            send({"role": "assistant"})
        t = r.tok.instruct_tokenizer.tokenizer
        for delta, count, finish in pieces(
            t,
            job.body.get("eos", r.eos),
            job.events,
            job.body["max_tokens"],
            raw,
            r.tok if req.get("tools") else None,
        ):
            send(delta, finish)
        if req.get("stream_options", {}).get("include_usage"):
            n = len(job.body["ids"])
            if raw:
                receipt = job.events.get()
                if isinstance(receipt, Exception):
                    raise receipt
                self.event(
                    dict(
                        header,
                        choices=[],
                        usage=completions.usage(n, count, receipt["cached"]),
                    )
                )
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
                return
            extra = {}
            if getattr(getattr(r, "args", None), "sessions", False):
                receipt = job.events.get()
                if isinstance(receipt, Exception):
                    raise receipt
                extra["prompt_tokens_details"] = {"cached_tokens": receipt["cached"]}
            self.event(
                dict(
                    header,
                    choices=[],
                    usage={
                        **extra,
                        "prompt_tokens": n,
                        "completion_tokens": count,
                        "total_tokens": n + count,
                    },
                )
            )
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()


class HTTPServer(ThreadingHTTPServer):
    request_queue_size = 128


def serve(runner):
    with HTTPServer(("127.0.0.1", runner.args.port), Handler) as server:
        server.runner = runner
        server.slots = threading.BoundedSemaphore(128)
        server.image_slots = threading.BoundedSemaphore(8)
        server.dispatch = Dispatch(runner)
        if threading.current_thread() is threading.main_thread():
            signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
        try:
            server.serve_forever()
        finally:
            server.dispatch.close()

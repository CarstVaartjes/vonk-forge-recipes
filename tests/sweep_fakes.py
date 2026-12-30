"""A fake ``vonkctl`` and a fake gateway for the sweep tests.

``FakeFleet.runner`` has the ``Runner`` signature of ``spark_sweep.vonkctl``:
it takes the argv the sweep would run, simulates the Controller with a fake
clock, and returns the exit code and JSON document the real vonkctl prints.
It models what the sweep depends on: paginated libraries, download operations
(models shared between recipes), whole-fleet profiles (a load stops every run
that is not in the profile), review verdicts with memory fit, applications
with success and failure, and the fleet's loaded runs.
"""

from __future__ import annotations

import base64
import hashlib
import json
import re
import sys
import threading
from collections.abc import Callable, Sequence
from concurrent.futures import Future
from dataclasses import dataclass, field
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from uuid import NAMESPACE_URL, uuid5

from repo_root import FIXTURES, ROOT

from recipe_tooling.qualification.memory_need.constants import SPARK_MEMORY_BYTES
from spark_sweep.definitions import Definitions
from spark_sweep.fanout import DaemonExecutor
from spark_sweep.lifecycle import LifecycleState
from spark_sweep.prefetch import PrefetchConfig
from spark_sweep.run import Sweep
from spark_sweep.smoke import speech_voice
from spark_sweep.state import ResultsLog, State
from spark_sweep.sweep_support import SweepConfig
from spark_sweep.vonkctl import Vonkctl
from vonk_forge_contracts import ENDPOINT_ALIAS_PATTERN

_ALIAS = re.compile(ENDPOINT_ALIAS_PATTERN)
SPARK_MEMORY = SPARK_MEMORY_BYTES
GB = 10**9


CONTRACT_MISMATCH_FIXTURE = FIXTURES / "sweep-verdicts/cli-contract-mismatch.json"

#: ``note_infra`` sources of the catch-all handlers: ``Sweep.tick`` and the ``run`` loop.
SWALLOWING_SOURCES = frozenset({"tick", "loop"})


def record_swallowed_pass_errors(monkeypatch: Any) -> list[BaseException]:
    """The exceptions the sweep's catch-all handlers swallow, recorded when they swallow them.

    ``tick()`` and the run loop keep an unattended sweep alive through any exception;
    in a test that hides the bug (a fake identity failing validation "passes"). Read at
    swallow time: the next clean pass clears the infra entry.
    """
    swallowed: list[BaseException] = []
    original = Sweep.note_infra

    def note_infra(self: Sweep, source: str, message: str, **kwargs: Any) -> None:
        error = sys.exc_info()[1]
        if source in SWALLOWING_SOURCES and error is not None:
            swallowed.append(error)
        original(self, source, message, **kwargs)

    monkeypatch.setattr(Sweep, "note_infra", note_infra)
    return swallowed


class FakeClock:
    def __init__(self) -> None:
        self.t = 1_000_000.0
        self.hooks: list[Callable[[float], None]] = []
        self.sleeps = 0

    def now(self) -> float:
        return self.t

    def sleep(self, seconds: float) -> None:
        self.sleeps += 1
        self.t += seconds
        for hook in list(self.hooks):
            hook(self.t)


@dataclass
class FakeModel:
    digest: str
    bytes: int = 20 * GB
    local: str = "not_cached"

    @property
    def selector(self) -> str:
        return f"hf/{self.digest}"


@dataclass
class FakeRecipe:
    slug: str
    digests: tuple[str, ...] = ("m1",)
    node_count: int = 1
    memory: int = 40 * GB
    engine: str = "vllm"
    adapter: str = "openai"
    port: int = 8000
    local: str = "not_cached"
    content: str = "c1"
    updated: str = "2026-10-01T00:00:00Z"
    load_seconds: float = 120.0
    copy_seconds: float = (
        0.0  # NAS to Spark distribution, before the install and start phases
    )
    copy_stalls: bool = False  # the copy stops making progress part-way
    # Each copy attempt fails at 20 % and its retry restarts from 0: the per-attempt
    # operation snapshot resets while the max-merged child bytes stay at 20 %.
    copy_retries: bool = False
    # Half-way the agent re-executes the copy (an agent restart): a new checkpoint
    # key under the same child attempt, its operation counters from 0 again.
    copy_reexecutes: bool = False
    # The child flaps between two phases without moving a byte (recorded 2026-10-23).
    phase_flap: bool = False
    start_progress: bool = False  # the start keeps reporting progress (it is just slow)
    orphan_seconds: float = (
        0.0  # after a cancel its run keeps showing on the Spark this long
    )
    # The Controller holds the application back before admission: it stays queued with
    # ``admission_pending`` and owns no run or effect. A newer admission on its Sparks
    # supersedes it naming itself; a newer save, at its next re-plan, with no successor.
    blocked: bool = False
    # How long the Controller keeps preparing/holding it, from the first load that asks
    # (None: for ever). It keeps going across later loads, as a real preparation does.
    blocked_for: float | None = None
    # After the hold, the Controller ends the load failed with this reason (its own verdict).
    blocked_then: str | None = None
    blocker_code: str = "run-switch.resource.resident_usage_unknown"
    blocker_unnamed: bool = (
        False  # the blocker does not say which assignment it is about
    )
    fail_load: str | None = None  # status reason of a failed load
    load_peak: int | None = None  # the role's declared load peak
    # The canonical document ``vonkctl recipe detail --technical`` reports for this
    # content (None: the Controller cannot show it).
    detail: dict[str, Any] | None = None
    minimum_swap: int = 0  # the role's declared minimum swap
    fail_phase: str = "runtime-install"
    fail_download: str | None = None
    # Its download fetches a few files of its model: the recipe is cached, the model never is.
    partial_files: bool = False
    fail_download_code: str = "model.download_failed"
    # The Controller holds the model download back for NAS space (a ``download_blocked``
    # backoff) until eviction can free this model digest's files: once its pin, seen in
    # the pin profile, is gone (its recipes tested), the download runs.
    download_blocked_behind: str = ""
    # The gated source denies the token (a recorded ``access_denied`` model-cache child) until
    # the owner accepts the terms, this many seconds after the download was requested.
    download_access_denied_for: float = 0.0
    # Its download stays in plain ``backoff`` forever: no child, no code, no bytes.
    download_stuck_backoff: bool = False
    # Same, but its bytes keep dropping to zero and re-rising to the same maximum.
    download_bytes_loop: bool = False
    alias: str | None = None
    # What its run really holds on a Spark once serving (the node telemetry shows it).
    observed_memory: int = 0
    image_build_key: str = "a" * 64
    image_digest: str = "sha256:" + "b" * 64

    @property
    def key(self) -> str:
        return f"vonk-forge/{self.slug}"


#: progress_stall.PROGRESS_STALL_WINDOW (settings.PROFILE_STALL_WINDOW_SECONDS).
PROGRESS_STALL_WINDOW = 1800.0
#: ProgressAlarmCode.STALLED.
STALLED = "progress.stalled"
#: progress_stall.WAITING_STATES.
_STALL_STATES = ("queued", "running", "backoff")


class StallAlarm:
    """The Controller's stall alarm on a waiting application (vonk-forge #1899, 8ea8073a).

    Only the stall is stored (``progress_stall.next_stall``). Its signature is where
    the load waits: state, step, child operation, completed steps, admission; a new
    place starts a new stall. At one place only forward movement restarts the window:
    a wait (code and Sparks) not seen before at this place, a counter past its
    per-child-phase mark (child bytes; operation bytes, items, activity), an
    operation phase not seen before, or later preparation progress. The operation's
    counters count within one checkpoint key: a new key under the child retry attempt
    that first showed the old key is a re-execution and starts them over; a new key
    under a later attempt is a retry and must pass the old marks; an unkeyed sample
    merges by max. A first observation of an old row begins at the later of its
    ``updated_at`` and its wait's ``first_blocked_at``.

    At read time (application_projection.py) a stall older than
    ``PROGRESS_STALL_WINDOW`` appends one ``progress.stalled`` blocker last, after the
    waits the load shows now, to the view's ``blockers``, ``progress.blockers`` and
    ``wait.blockers`` alike; the application keeps its state. Install it after any
    wait overlay: it observes what the Controller would show.
    """

    def __init__(self, fleet: Any) -> None:
        self.fleet = fleet
        self.stalls: dict[str, dict[str, Any]] = {}
        self.alarmed: list[tuple[float, str]] = []

    def install(self, monkeypatch: Any) -> StallAlarm:
        shown = self.fleet._app_doc
        monkeypatch.setattr(
            self.fleet, "_app_doc", lambda app: self.view(shown(app), app)
        )
        return self

    @staticmethod
    def _advance(
        previous: dict[Any, dict[str, Any]], child: dict[str, Any]
    ) -> tuple[dict[Any, dict[str, Any]], bool]:
        """progress_stall._advance: the marks the child raised, and whether it moved."""
        if not child:
            return dict(previous), False
        operation = child.get("operation")
        old = previous.get(child.get("phase"))
        base: dict[str, Any] = dict(
            old
            or {
                "child_bytes": 0,
                "checkpoint_key": None,
                "key_attempt": None,
                "operation_bytes": 0,
                "operation_items": 0,
                "activity": 0,
                "operation_phases": [],
            }
        )
        key = ((operation or {}).get("checkpoint") or {}).get("key")
        if key is not None and key != base["checkpoint_key"]:
            if base["checkpoint_key"] is not None and base["key_attempt"] == child.get(
                "retry_attempt"
            ):
                base.update(operation_bytes=0, operation_items=0, activity=0)
            base.update(checkpoint_key=key, key_attempt=child.get("retry_attempt"))
        operation = operation or {}
        reached = {
            "child_bytes": child.get("bytes") or 0,
            "operation_bytes": operation.get("completed_bytes") or 0,
            "operation_items": operation.get("completed_items") or 0,
            "activity": operation.get("activity_sequence") or 0,
        }
        raised = {name: value for name, value in reached.items() if value > base[name]}
        phases = list(base["operation_phases"])
        if child.get("operation") is not None and operation.get("phase") not in phases:
            phases.append(operation.get("phase"))
        moved = (
            old is None or bool(raised) or len(phases) > len(base["operation_phases"])
        )
        marks = {
            **previous,
            child.get("phase"): {**base, **raised, "operation_phases": phases},
        }
        return marks, moved

    def view(self, document: dict[str, Any], app: dict[str, Any]) -> dict[str, Any]:
        now = self.fleet.clock.now()
        progress = document.setdefault("progress", {})
        wait = document.get("wait")
        causes = [b for b in progress.get("blockers") or [] if b.get("code") != STALLED]
        keys = {(b.get("code"), tuple(sorted(b.get("node_ids") or []))) for b in causes}
        waits = [
            *causes,
            *(
                b
                for b in (wait or {}).get("blockers") or []
                if b.get("code") != STALLED
                and (b.get("code"), tuple(sorted(b.get("node_ids") or []))) not in keys
            ),
        ]
        if document.get("state") not in _STALL_STATES or not waits:
            self.stalls.pop(document["id"], None)
            return document
        signature = [
            document.get("state"),
            document.get("current_step"),
            document.get("current_operation_id"),
            progress.get("completed_steps"),
            progress.get("admission_pending"),
        ]
        seen_now = {
            (b.get("code"), tuple(sorted(b.get("node_ids") or []))) for b in waits
        }
        detail = f"{waits[0].get('code')}: {waits[0].get('detail')}"[:512]
        prepared = progress.get("preparation_progressed_at")
        child = progress.get("child_progress") or {}
        previous = self.stalls.get(document["id"])
        if previous is None or previous["signature"] != signature:
            observed = now
            blocked = (wait or {}).get("first_blocked_at")
            if previous is None and app.get("updated_at") is not None:
                # An old row first seen: its last write, or its wait's start if later.
                observed = max(
                    float(app["updated_at"]),
                    datetime.fromisoformat(blocked).timestamp() if blocked else 0.0,
                )
            stall = {
                "signature": signature,
                "first_seen_at": observed,
                "detail": detail,
                "marks": self._advance({}, child)[0],
                "waits": seen_now,
                "prepared": prepared,
            }
        else:
            stall = previous
            marks, advanced = self._advance(previous["marks"], child)
            new_wait = not seen_now <= previous["waits"]
            later = prepared is not None and (
                previous["prepared"] is None or prepared > previous["prepared"]
            )
            stall.update(marks=marks, waits=previous["waits"] | seen_now)
            if later:
                stall["prepared"] = prepared
            if advanced or new_wait or later:
                stall.update(first_seen_at=now, detail=detail)
        self.stalls[document["id"]] = stall
        if now - stall["first_seen_at"] <= PROGRESS_STALL_WINDOW:
            return document
        first = datetime.fromtimestamp(stall["first_seen_at"], UTC).isoformat()
        alarm = {
            "code": STALLED,
            "severity": "error",
            "detail": f"No progress since {first}: {stall['detail']}",
        }
        self.alarmed.append((now, document["id"]))
        shown = (
            [b for b in wait.get("blockers") or [] if b.get("code") != STALLED]
            if wait is not None
            else causes
        )
        progress["blockers"] = [*shown, alarm]
        document["blockers"] = [*shown, alarm]
        if wait is not None:
            wait["blockers"] = [*shown, alarm]
        return document


@dataclass
class Gateway:
    """An OpenAI-compatible endpoint on loopback; aliases in ``broken`` answer 500."""

    broken: set[str] = field(default_factory=set)
    # Aliases whose stream ends with an SSE error event (the engine died mid-stream).
    stream_errors: set[str] = field(default_factory=set)
    requests: list[tuple[str, str]] = field(default_factory=list)
    # Per alias, the assistant message to answer a chat completion with.
    messages: dict[str, dict[str, Any]] = field(default_factory=dict)
    # When set, only this bearer key is served; any other gets LiteLLM's expired-key 401.
    key: str | None = None
    refused: int = 0
    # The next this many requests get a temporary 503 (an overloaded engine or gateway).
    busy: int = 0
    # Per alias, the tokens its engine spends thinking unless the request turns thinking off
    # (a switch key, in ``chat_template_kwargs`` or at the top level); a reply whose
    # ``max_tokens`` ends inside them has no content.
    thinking: dict[str, int] = field(default_factory=dict)
    bodies: list[dict[str, Any]] = field(default_factory=list)
    # A ``json_schema`` request is answered with the first ``enum`` value of each property,
    # except for these aliases: they answer it with this HTTP status, or (None) ignore the
    # schema and answer their usual message.
    no_schema: dict[str, int | None] = field(default_factory=dict)
    # Aliases whose engine dies on a ``json_schema`` request: from then on every request
    # to them answers 500.
    dies_on_schema: set[str] = field(default_factory=set)
    _server: ThreadingHTTPServer | None = None

    def start(self) -> str:
        gateway = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                return

            def _send(
                self, status: int, body: bytes, kind: str = "application/json"
            ) -> None:
                self.send_response(status)
                self.send_header("Content-Type", kind)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def _refuses(self) -> bool:
                if gateway.busy > 0:
                    gateway.busy -= 1
                    self._send(503, b'{"error":"engine overloaded, retry later"}')
                    return True
                if gateway.key is None:
                    return False
                if self.headers.get("Authorization") == f"Bearer {gateway.key}":
                    return False
                gateway.refused += 1
                self._send(
                    401,
                    b'{"error":{"message":"Authentication Error - Expired Key.",'
                    b'"type":"expired_key","param":"sk-...c215","code":"401"}}',
                )
                return True

            def do_GET(self) -> None:
                alias = self.path.split("/")[1]
                gateway.requests.append(("GET", self.path))
                if self._refuses():
                    return
                if alias in gateway.broken:
                    self._send(500, b'{"error":"boom"}')
                    return
                self._send(200, json.dumps({"data": [{"id": alias}]}).encode())

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length) or b"{}")
                alias = self.path.split("/")[1]
                gateway.requests.append(("POST", self.path))
                gateway.bodies.append(body)
                if self._refuses():
                    return
                if alias in gateway.broken:
                    self._send(500, b'{"error":"boom"}')
                    return
                if body.get("stream"):
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.end_headers()
                    if alias in gateway.stream_errors:
                        error = {"error": {"message": "engine died", "code": "500"}}
                        self.wfile.write(f"data: {json.dumps(error)}\n\n".encode())
                        return
                    for i in range(8):
                        chunk = {"choices": [{"delta": {"content": f"w{i} "}}]}
                        self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
                        self.wfile.flush()
                    usage = {"choices": [], "usage": {"completion_tokens": 8}}
                    self.wfile.write(
                        f"data: {json.dumps(usage)}\n\ndata: [DONE]\n\n".encode()
                    )
                    return
                message = gateway.messages.get(alias, {"content": "391"})
                form = body.get("response_format")
                spec = form.get("json_schema") if isinstance(form, dict) else None
                schema = spec.get("schema") if isinstance(spec, dict) else None
                refusal = gateway.no_schema.get(alias)
                if isinstance(schema, dict) and alias in gateway.dies_on_schema:
                    gateway.broken.add(alias)
                    self._send(500, b'{"error":"engine exited"}')
                    return
                if isinstance(schema, dict) and refusal is not None:
                    self._send(refusal, b'{"error":"response_format is not supported"}')
                    return
                if isinstance(schema, dict) and alias not in gateway.no_schema:
                    answer = {
                        name: spec["enum"][0]
                        for name, spec in schema["properties"].items()
                    }
                    message = {"content": json.dumps(answer)}
                finish = "stop"
                spent = gateway.thinking.get(alias, 0)
                off = {
                    **(body.get("chat_template_kwargs") or {}),
                    **body,
                }
                switched_off = any(
                    off.get(key) is False
                    for key in ("enable_thinking", "thinking", "think")
                )
                # No max_tokens: the engine answers with the context that remains, however
                # long it thinks first. A cap at or under the thinking cuts the reply.
                cap = body.get("max_tokens")
                if spent and not switched_off and cap is not None and cap <= spent:
                    message = {"content": "", "reasoning_content": "hmm"}
                    finish = "length"
                reply = {
                    "model": alias,
                    "choices": [{"message": message, "finish_reason": finish}],
                }
                self._send(200, json.dumps(reply).encode())

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._server = server
        threading.Thread(target=lambda: server.serve_forever(0.01), daemon=True).start()
        return f"http://127.0.0.1:{server.server_address[1]}"

    def stop(self) -> None:
        if self._server:
            self._server.shutdown()
            self._server.server_close()


class FakeFleet:
    def __init__(
        self,
        clock: FakeClock,
        recipes: list[FakeRecipe],
        models: list[FakeModel],
        api_root: str = "http://127.0.0.1:1",
    ) -> None:
        self.clock = clock
        self.recipes = {r.key: r for r in recipes}
        self.models = {m.digest: m for m in models}
        self.api_root = api_root
        self.sparks = [("spk_a", "spark-a"), ("spk_b", "spark-b")]
        # the owner has profiles 1-3 on the Controller; the sweep only ever reads them
        self.profiles: dict[int, dict[str, Any]] = {n: self._empty() for n in (1, 2, 3)}
        self.apps: dict[str, dict[str, Any]] = {}
        self.orphans: dict[
            str, float
        ] = {}  # alias -> when the cancelled run finally goes
        self.ops: dict[str, dict[str, Any]] = {}
        self.by_request: dict[str, str] = {}
        self.runs: list[dict[str, Any]] = []
        # Review revisions that differ from the listed recipe's, by recipe key; None omits it.
        self.review_revisions: dict[str, str | None] = {}
        self.calls: list[tuple[int | None, tuple[str, ...]]] = []
        self.call_times: list[float] = []
        self.download_seconds = 60.0
        self.page_size = 2
        self.next_id = 1
        self.reject_pins = False
        self.max_assignments: int | None = None  # the contract's $.assignments maxItems
        self.flaky_fleet_reads = 0  # fleet reads that show the second Spark not online
        self.fleet_reads = 0
        # node id -> (swap total, swap free) bytes in the fleet document; absent: unreported
        self.swap: dict[str, tuple[int, int]] = {}
        self.stale_loads = 0  # loads answered with the profile's previous application
        self.supersede: list[
            str
        ] = []  # modes: the next loads are replaced by the Controller
        self.ignore_clearing = (
            0  # empty-profile loads that succeed without stopping anything
        )
        # One-shot injected errors: (command prefix, error code, detail), consumed on first match.
        self.faults: list[tuple[tuple[str, ...], str, str]] = []
        # Typed lifecycle/HTTP table tests inject exact wire observations.
        self.observations: list[tuple[tuple[str, ...], int, dict[str, Any]]] = []
        self.client_build: dict[str, Any] = {
            "version": "1.0",
            "source_sha": "a" * 40,
            "control_contract_sha256": "c" * 64,
        }
        # Actual process observations are independent of accepted publication.
        self.api_source_sha: str | None = "a" * 40
        self.api_contract_sha256: str | None = "c" * 64
        self.worker_source_sha: str | None = "a" * 40
        self.worker_contract_sha256: str | None = "d" * 64
        self.worker_instance = "e" * 64
        self.stalled_applications: list[dict[str, Any]] | None = None
        self.platform_observation_age = 0.0
        self.worker_observation_age = 0.0
        self.worker_issue: str | None = None
        self.offline_nodes: set[str] = set()
        # node id -> the rank exits the Controller reports for it (``nodes[].run_exits``).
        self.run_exits: dict[str, list[dict[str, Any]]] = {}
        # node id -> the Controller's warnings for it (``nodes[].warnings``).
        self.warnings: dict[str, list[dict[str, Any]]] = {}
        # The Controller's connection facts of an offline node (offline_reason, last_seen_at).
        self.offline_facts: dict[str, dict[str, Any]] = {}
        self.cleanup_stop_seconds: dict[str, float] = {}
        self.cleanup_projection = True
        self.cleanup_adoption = True
        self.reviewed_cleanup_effects: list[list[dict[str, Any]]] = []
        self.accepted_version = "1.0"
        self.release_sha = "a" * 40  # the accepted Controller release
        # Scripted library trouble, consumed one library call at a time: "timeout", "cursor" or None.
        self.library_faults: list[str | None] = []
        # The library's local cache state lags what the NAS holds (it keeps saying not_cached).
        self.library_lag = False
        self.library_commit = "lib-commit-1"  # the library the catalog serves
        # ``vonkctl auth status``: the stored login's expiry (None: no login) and check.
        self.login_expires_at: float | None = clock.now() + 30 * 86400
        self.login_check = "ok"
        # Rows carry the library's assessment, as the real Controller's do when it has time.
        self.assessments = False
        # recipe key -> when the Controller stops holding it (see FakeRecipe.blocked_for)
        self.held_until: dict[str, float] = {}
        # (when, application id) of each pending admission a newer request retired.
        self.superseded_pending: list[tuple[float, str]] = []
        # The admission observer re-plans a waiting row at its next_action_at: the
        # Controller's admission backoff (RECOVERY, fleet_profile.py next_retry) caps
        # at 60 s.
        self.admission_retry_seconds = 60.0
        # Artifact jobs by create request key, and every ``job`` step seen.
        self.jobs: dict[str, dict[str, Any]] = {}
        self.job_calls: list[tuple[str, str]] = []
        self.job_output = b""

    # -- helpers -------------------------------------------------------------

    def _id(self, prefix: str) -> str:
        self.next_id += 1
        if prefix in ("app", "assignment", "operation"):
            return str(uuid5(NAMESPACE_URL, f"vonk-sweep-fake/{prefix}/{self.next_id}"))
        return f"{prefix}-{self.next_id:04d}"

    def writes(self, number: int) -> list[tuple[str, ...]]:
        return [
            c
            for p, c in self.calls
            if p == number
            and c[0] == "profile"
            and c[1] in ("add", "remove", "load", "cancel")
        ]

    def owner_load(self, number: int, duration: float) -> None:
        """The owner loads one of their profiles: it stops every run and takes ``duration`` seconds."""
        app_id = self._id("owner")
        self.apps[app_id] = {
            "id": app_id,
            "profile": number,
            "created": self.clock.now(),
            "duration": duration,
            "owner": True,
            "assign": [],
            "state": "running",
        }
        self.profiles.setdefault(number, self._empty())["latest"] = app_id
        self.runs.clear()

    @staticmethod
    def _empty() -> dict[str, Any]:
        return {"revision": 0, "assignments": [], "latest": None}

    # -- world -----------------------------------------------------------------

    def _tick(self) -> None:
        now = self.clock.now()
        for alias, until in list(self.orphans.items()):
            if now >= until:
                del self.orphans[alias]
                self.runs = [r for r in self.runs if r["alias"] != alias]
        for op in self.ops.values():
            denied_for = self.recipes[op["recipe"]].download_access_denied_for
            if op["state"] == "backoff" and denied_for:
                if now >= op["started"] + denied_for:
                    # The owner accepted the terms: the model child runs while the parent
                    # stays in backoff, as the Controller's ``_park_for_model`` does.
                    op.update(state="running", started=now, parked=True)
            elif op["state"] == "backoff":
                behind = self.recipes[op["recipe"]].download_blocked_behind
                if any(
                    behind in self.recipes[a["recipe_selector"]].digests
                    for a in self.profiles.get(91, {}).get("assignments", [])
                    if a.get("recipe_selector") in self.recipes
                ):
                    op["behind_pinned"] = True
                elif op.get("behind_pinned"):
                    # Eviction freed the space: the child runs, the parent stays parked.
                    op.update(state="running", started=now, parked=True)
            if (
                op["state"] in ("queued", "running")
                and now >= op["started"] + op["duration"]
            ):
                recipe = self.recipes[op["recipe"]]
                if recipe.fail_download:
                    op["state"] = "failed"
                    continue
                op["state"] = "succeeded"
                recipe.local = "cached"
                if recipe.partial_files:
                    continue  # it fetched some files of the model; the model row stays not cached
                for digest in recipe.digests:
                    self.models[digest].local = "cached"
        for app in list(self.apps.values()):
            if app["state"] not in ("queued", "running"):
                continue
            if app.get("admission_pending"):
                if now >= app.get("held_until", float("inf")):
                    app["blocked"] = False
                released = not app.get("blocked")
                if not released and now < app["replan_at"]:
                    continue  # no effect or child exists before admission
                # pending_admission.py: every admission attempt or re-plan first
                # ends a row whose profile was saved since it was accepted, with
                # no successor (_superseded_by_saved_profile).
                if (
                    self.profiles[app["profile"]].get("revision")
                    != app["accepted_revision"]
                ):
                    self._end_pending(app, None)
                    continue
                if not released:
                    app["replan_at"] = now + self.admission_retry_seconds
                    continue
                self._admit(app)
            if app.get("owner"):
                if now >= app["created"] + app["duration"]:
                    app["state"] = "succeeded"
                continue
            for effect in app.get("effects", []):
                if (
                    effect["state"] != "pending"
                    or now < effect["finish_at"]
                    or set(effect["node_ids"]) & self.offline_nodes
                ):
                    continue
                effect["state"] = "succeeded"
                effect["result"] = {
                    "run_switch_operation_id": effect["operation_id"],
                    "run_switch": {
                        "phase_results": [
                            {"phase": "stop", "run_id": effect["target_id"]}
                        ]
                    },
                }
                self.runs = [
                    run for run in self.runs if run["run_id"] != effect["target_id"]
                ]
            pending = [a for a in app["assign"] if not a["resolved"]]
            if app.get("blocked"):
                continue  # the Controller holds the bound application's child
            if pending and self.supersede and not app.get("successor_of"):
                self._supersede(app, self.supersede.pop(0))
                continue
            for item in pending:
                if now >= item["at"]:
                    item["resolved"] = True
                    if item["fail"]:
                        self.runs = [
                            r for r in self.runs if r["alias"] != item["alias"]
                        ]
                        # Only the application that started the child records the
                        # failure; an adopter sees it as a failed run effect carrying
                        # that application's id (failed-adopted-lane.json).
                        app["reason"] = item["fail"]
                        # FleetProfileAssignmentFailure: ids and a reason, no alias or node.
                        app.setdefault("failures", []).append(
                            {
                                "queue_index": item["ordinal"] - 1,
                                "assignment_id": item["assignment_ids"][0],
                                "operation_id": self._id("operation"),
                                "reason": item["fail"],
                                "terminal": True,
                            }
                        )
                        app["phase"] = item["phase"]
                    else:
                        for run in self.runs:
                            if run["alias"] == item["alias"]:
                                run["ready"] = True
            if all(a["resolved"] for a in app["assign"]) and all(
                effect["state"] == "succeeded" for effect in app.get("effects", [])
            ):
                failed = any(a["fail"] for a in app["assign"])
                app["state"] = "failed" if failed else "succeeded"

    def _effect_rows(self, app: dict[str, Any]) -> list[dict[str, Any]]:
        own = (
            [
                {key: value for key, value in row.items() if key != "finish_at"}
                for row in app.get("effects", [])
            ]
            if self.cleanup_projection
            else []
        )
        return [*own, *self._adopted_failure_effects(app)]

    def _selected_adopter(self, app: dict[str, Any]) -> dict[str, Any] | None:
        """The profile's selected (newest) live application when it adopted ``app``'s child.

        continuing_effects.py ``_adopted_application_scope``: the selected application
        keeps the original executor through an exact link (same child, same plan).
        """
        selected = list(self.apps.values())[-1]
        if (
            selected is app
            or selected["profile"] != app["profile"]
            or selected["state"] not in ("queued", "running")
            or selected.get("admission_pending")  # not selected yet
            or selected.get("cancel")
            or app.get("cancel")
        ):
            return None
        shared = [x for x in selected["assign"] if any(x is y for y in app["assign"])]
        return selected if shared else None

    def _adopted_failure_effects(self, app: dict[str, Any]) -> list[dict[str, Any]]:
        """Failed run effects of children this application adopted from an older one."""
        rows = []
        for original in self.apps.values():
            if original is app:
                continue
            for failure in original.get("failures", []):
                item = next(
                    (
                        x
                        for x in app["assign"]
                        if x["assignment_ids"][0] == failure["assignment_id"]
                    ),
                    None,
                )
                if item is None:
                    continue
                rows.append(
                    {
                        "application_id": original["id"],
                        "kind": "run",
                        "state": "failed",
                        "target_id": failure["assignment_id"],
                        "node_ids": item["node_ids"],
                        "queue_index": failure["queue_index"],
                        "operation_id": failure["operation_id"],
                        "progress": {
                            "members": [
                                {
                                    "node_id": node,
                                    "state": "failed",
                                    "error": failure["reason"],
                                }
                                for node in item["node_ids"]
                            ]
                        },
                        "result": {
                            "run_switch": {
                                "failed_phase": item["phase"],
                                "failure_code": "recipe_start_failed",
                            }
                        },
                    }
                )
        return rows

    def _admit(self, app: dict[str, Any]) -> None:
        """Admission binds the queued application: its runs and effects start now.

        It retires every older unbound admission of the profile, naming this
        application the successor (queue_application.py and apply.py
        ``supersede(prior, ..., by=application_id)``): an older pending row's intent
        scope is the whole accepted profile (persistence.py ``_intent_scope``), so any
        load that fences a Spark overlaps it. A newer one still waiting stays parked.
        """
        for other in list(self.apps.values()):
            if other is app:
                break
            if (
                other.get("admission_pending")
                and other["state"] == LifecycleState.QUEUED
                and other["profile"] == app["profile"]
                and app["nodes"]
            ):
                self._end_pending(other, app["id"])
        replaced = {run["alias"] for run in app.pop("parked_runs")}
        self.runs = [run for run in self.runs if run["alias"] not in replaced]
        self.runs.extend(app["parked_runs_new"])
        del app["parked_runs_new"]
        app["effects"] = app.pop("parked_effects")
        app.update(state=LifecycleState.RUNNING, admission_pending=False)

    def _end_pending(self, app: dict[str, Any], successor: str | None) -> None:
        """A newer request retired an unbound admission (superseded_by: the newer load)."""
        self.superseded_pending.append((self.clock.now(), app["id"]))
        app.update(
            state=LifecycleState.SUPERSEDED,
            superseded_by=successor,
            reason_code="superseded-by-intent",
            reason="Profile order was replaced before admission",
        )

    def _supersede(self, app: dict[str, Any], mode: str) -> None:
        """The Controller replaces a running application, as an automatic retry or a later intent."""
        successor: dict[str, Any] = {}
        if mode in ("retry", "failed-repeated"):
            successor = dict(
                app, id=self._id("app"), state="running", successor_of=app["id"]
            )
            successor["assign"] = [dict(a) for a in app["assign"]]
            self.apps[successor["id"]] = successor
            self.by_request[app["request_key"]] = successor["id"]
            if mode == "failed-repeated":
                # The Controller gave up: no successor continues this failure.
                del self.apps[successor["id"]]
                self.by_request[app["request_key"]] = app["id"]
            for profile in self.profiles.values():
                if profile.get("latest") == app["id"] and mode != "failed-repeated":
                    profile["latest"] = successor["id"]
        if mode == "retry":
            app.update(
                state="superseded",
                superseded_by=successor["id"],
                reason_code="superseded-by-retry",
                reason="Superseded by profile retry",
            )
        elif mode == "failed-repeated":
            app.update(
                state="failed",
                reason="Failed the same way 5 times in a row; not retrying",
                blockers=[
                    {
                        "code": "profile.failure_repeated",
                        "detail": "Failed the same way 5 times in a row",
                        "severity": "error",
                    }
                ],
            )
        else:
            stopped = {a["alias"] for a in app["assign"]}
            self.runs = [r for r in self.runs if r["alias"] not in stopped]
            app.update(
                state="superseded",
                reason_code="effects-changed-during-admission",
                reason="Profile workload effects changed during admission; review again",
            )

    # -- the runner ----------------------------------------------------------------

    def runner(self, argv: Sequence[str], timeout: float) -> tuple[int, str, str]:
        args = list(argv[1:])
        profile: int | None = None
        clean: list[str] = []
        i = 0
        while i < len(args):
            if args[i] in ("--json", "--no-input"):
                i += 1
            elif args[i] == "--profile":
                profile = int(args[i + 1])
                i += 2
            else:
                clean.append(args[i])
                i += 1
        self.calls.append((profile, tuple(clean)))
        self.call_times.append(self.clock.now())
        self._tick()
        for index, (prefix, status, document) in enumerate(self.observations):
            if profile != 91 and tuple(clean[: len(prefix)]) == prefix:
                del self.observations[index]
                return status, json.dumps(document), ""
        for index, (prefix, code, detail) in enumerate(self.faults):
            # Pin-profile edits are best effort and have their own tests: faults aim at the sweep.
            if profile != 91 and tuple(clean[: len(prefix)]) == prefix:
                del self.faults[index]
                _, document = self._error(code, detail)
                return 2, json.dumps(document), ""
        if clean[:1] == ["--version"]:
            return 0, json.dumps(self.client_build), ""
        if clean[:1] == ["update"]:
            if "--apply" in clean:
                self.client_build = {
                    **self.client_build,
                    "version": self.accepted_version,
                }
            drift = self.accepted_version != self.client_build["version"]
            return (
                0,
                json.dumps(
                    {
                        "current": self.client_build,
                        "accepted_version": self.accepted_version,
                        "accepted_source_sha": self.release_sha,
                        "update_available": drift,
                        "updated": "--apply" in clean,
                    }
                ),
                "",
            )
        code, document = self._dispatch(profile, clean)
        return code, json.dumps(document), ""

    def _error(self, code: str, detail: str) -> tuple[int, dict[str, Any]]:
        if code == "client.contract_mismatch":
            # The recorded vonkctl document (see tests/sweep/test_sweep_infra.py).
            return 2, json.loads(CONTRACT_MISMATCH_FIXTURE.read_text())
        return 2, {
            "error": detail,
            "error_type": "control_api",
            "code": code,
            "detail": detail,
        }

    def _dispatch(self, profile: int | None, a: list[str]) -> tuple[int, Any]:
        noun, verb = a[0], a[1] if len(a) > 1 else ""
        if noun == "platform":
            return 0, self._platform()
        if noun == "fleet" and not verb:
            return 0, self._fleet()
        if noun == "fleet" and verb == "evidence":
            Path(a[a.index("--output") + 1]).write_text(
                json.dumps({"operation": a[2]}), encoding="utf-8"
            )
            return 0, {"output": a[a.index("--output") + 1]}
        if noun in ("recipe", "model") and verb == "library" and self.library_faults:
            fault = self.library_faults.pop(0)
            if fault == "timeout":
                return self._error(
                    "controller.transport_timeout",
                    "GET /api/recipe/library control API request failed [retry]",
                )
            if fault == "cursor":
                return self._error(
                    "controller.invalid_request",
                    "library cursor is invalid or the selection changed; restart without a cursor",
                )
        if noun == "recipe" and verb == "library":
            return 0, self._library(
                a, "recipes", self._recipe_row, list(self.recipes.values())
            )
        if noun == "model" and verb == "library":
            return 0, self._library(
                a, "models", self._model_row, list(self.models.values())
            )
        if noun == "recipe" and verb == "download":
            return self._download(a)
        if noun == "recipe" and verb == "retry":
            return self._retry_download(a)
        if noun == "recipe" and verb == "progress":
            return self._op_progress(a)
        if noun == "job":
            return self._recipe_job(a[1:])
        if noun == "auth" and verb == "status":
            if self.login_expires_at is None:
                return self._error("client.not_configured", "no stored login")
            expires = datetime.fromtimestamp(self.login_expires_at, UTC)
            return 0 if self.login_check == "ok" else 2, {
                "controller_url": "https://controller.test",
                "credential_source": "vonkctl login",
                "check": self.login_check,
                "token_expires_at": expires.isoformat().replace("+00:00", "Z"),
            }
        if noun == "recipe" and verb == "detail":
            shown = self.recipes.get(a[2])
            if shown is None or shown.detail is None:
                return self._error("recipe.not_found", a[2])
            return 0, {
                "identity": {"content_sha256": shown.content},
                "document": shown.detail,
            }
        if noun == "profile":
            return self._profile(profile, verb, a[2:])
        return self._error("unsupported", " ".join(a))

    # -- artifact jobs -----------------------------------------------------------

    def _recipe_job(self, a: list[str]) -> tuple[int, Any]:
        """``vonkctl job``: a job succeeds on submit with the fixture PNG as its output."""
        action = a[0]
        if action == "create":
            run_id = a[a.index("--run") + 1]
            key = a[a.index("--request-key") + 1]
            job = self.jobs.setdefault(
                key,
                {
                    "id": self._id("job"),
                    "run_id": run_id,
                    "state": None,
                    "preparation": "ready",
                },
            )
            self.job_calls.append(("create", job["id"]))
            return 0, job
        if action == "list":
            run_id = a[a.index("--run") + 1]
            return 0, {"jobs": [j for j in self.jobs.values() if j["run_id"] == run_id]}
        job = next(j for j in self.jobs.values() if j["id"] == a[1])
        self.job_calls.append((action, job["id"]))
        if action == "submit":
            content = (ROOT / "qualification/fixtures/digit7.png.b64").read_bytes()
            self.job_output = base64.b64decode(content)
            job.update(
                state="succeeded",
                preparation=None,
                output_files=[
                    {
                        "name": "out.png",
                        "media_type": "image/png",
                        "size_bytes": len(self.job_output),
                        "sha256": hashlib.sha256(self.job_output).hexdigest(),
                    }
                ],
            )
        if action == "download":
            path = Path(a[a.index("--output") + 1]) / "out.png"
            path.write_bytes(self.job_output)
            return 0, {
                "job_id": job["id"],
                "files": [{"name": "out.png", "path": str(path)}],
            }
        return 0, job

    # -- libraries -------------------------------------------------------------

    def _library(
        self,
        a: list[str],
        name: str,
        row: Callable[[Any], dict[str, Any]],
        items: list[Any],
    ) -> dict[str, Any]:
        start = int(a[a.index("--cursor") + 1][1:]) if "--cursor" in a else 0
        # The Controller honours --limit and may trim a page further (its byte cap).
        size = min(int(a[a.index("--limit") + 1]), self.page_size)
        page = items[start : start + size]
        more = start + size < len(items)
        return {
            name: [row(i) for i in page],
            "next_cursor": f"c{start + size}" if more else None,
            "library": {"commit": self.library_commit, "version": "2.1.0"},
        }

    def _recipe_row(self, r: FakeRecipe) -> dict[str, Any]:
        local = (
            "preparing"
            if any(
                o["recipe"] == r.key and o["state"] in ("queued", "running")
                for o in self.ops.values()
            )
            else ("not_cached" if self.library_lag else r.local)
        )
        return {
            **self._assessment(r),
            "selector": r.key,
            "prebuilt_image": {
                "build_key": r.image_build_key,
                "reference": f"ghcr.io/test/runtime@{r.image_digest}",
            },
            "identity": {
                "content_sha256": r.content,
                "recipe_revision_id": f"rev-{r.content}",
                "title": r.slug,
            },
            "node_count": r.node_count,
            "usage": ["chat"],
            "engine": r.engine,
            "creator": "test",
            "model_selectors": [self.models[d].selector for d in r.digests],
            "resources": {
                "memory_bytes": r.memory,
                "image_bytes": 10 * GB,
                "disk_bytes": 80 * GB,
            },
            "local": {"controller": local, "running_on": []},
            "updated_at": r.updated,
            "projected": {
                "models": [
                    {"publisher": "hf", "slug": d, "content_sha256": d}
                    for d in r.digests
                ],
                "interfaces": [
                    {
                        "adapter": r.adapter,
                        "port": r.port,
                        "model_aliases": [r.alias or r.slug],
                    }
                ],
                "topology": {
                    "node_count": r.node_count,
                    "roles": [
                        {
                            "resources": {
                                "disk": {"artifact_bytes": 20 * GB},
                                "memory": {
                                    "peak_bytes": r.memory,
                                    "load_peak_bytes": r.load_peak,
                                    "minimum_swap_bytes": r.minimum_swap,
                                },
                            }
                        }
                    ],
                },
                "base_image_digest": f"base-{r.engine}",
                "source_bundle_sha256": None,
                "validation": {"serving": {"checks": []}},
                "runtime_engine": r.engine,
            },
        }

    def _assessment(self, r: FakeRecipe) -> dict[str, Any]:
        if not self.assessments:
            return {}
        foreign = any(run["alias"] not in self._ours() for run in self.runs)
        cache = "ready" if r.local == "cached" else "blocked"
        return {
            "assessment": {
                "cache": {"state": cache},
                # The advisory fit and readiness cannot hold while someone else's workload fills the Sparks.
                "fit": {"allowed": not foreign},
                "readiness": {
                    "state": "blocked" if foreign or cache != "ready" else "ready"
                },
            }
        }

    def _ours(self) -> set[str]:
        return {
            x["assignment_name"]
            for n in (10,)
            for x in self.profiles.get(n, {}).get("assignments", [])
        }

    def _model_row(self, m: FakeModel) -> dict[str, Any]:
        local = (
            "preparing"
            if any(
                m.digest in self.recipes[o["recipe"]].digests
                and o["state"] in ("queued", "running")
                for o in self.ops.values()
            )
            else m.local
        )
        return {
            "selector": m.selector,
            "identity": {"content_sha256": m.digest},
            "resources": {"disk_bytes": m.bytes},
            "local": {"controller": local},
        }

    # -- downloads -------------------------------------------------------------

    def _download(self, a: list[str]) -> tuple[int, Any]:
        key = a[2]
        request = a[a.index("--request-key") + 1]
        if request in self.by_request:
            return 0, self._op_doc(self.ops[self.by_request[request]])
        recipe = self.recipes[key]
        model_missing = any(self.models[d].local != "cached" for d in recipe.digests)
        blocked = model_missing and bool(
            recipe.download_blocked_behind
            or recipe.download_access_denied_for
            or recipe.download_stuck_backoff
            or recipe.download_bytes_loop
        )
        op_id = self._id("op")
        self.ops[op_id] = {
            "id": op_id,
            "recipe": key,
            "state": "backoff" if blocked else "running",
            "started": self.clock.now(),
            "duration": self.download_seconds if model_missing else 5.0,
            "request": request,
            "intent": {"kind": "selector", "selector": key, "force": False},
            "recipe_revision_id": f"rev-{recipe.content}",
            "recipe_content_sha256": recipe.content,
            "bytes": sum(self.models[d].bytes for d in recipe.digests),
        }
        self.by_request[request] = op_id
        return 0, self._op_doc(self.ops[op_id])

    def _retry_download(self, a: list[str]) -> tuple[int, Any]:
        original = self.ops.get(a[2])
        if original is None or original["state"] != "failed":
            return self._error(
                "recipe_image.retry_not_supported",
                "original parent is not terminal failed",
            )
        recipe = self.recipes[original["recipe"]]
        if (
            original.get("recipe_revision_id") != f"rev-{recipe.content}"
            or original.get("recipe_content_sha256") != recipe.content
        ):
            return self._error(
                "recipe_image.retry_identity_changed", "frozen recipe identity changed"
            )
        request = a[a.index("--request-key") + 1]
        if request in self.by_request:
            return 0, self._op_doc(self.ops[self.by_request[request]])
        code, document = self._download(
            ["recipe", "download", original["recipe"], *a[3:]]
        )
        if code == 0:
            created = self.ops[document["id"]]
            created["intent"] = {"kind": "retry", "operation_id": original["id"]}
            document = self._op_doc(created)
        return code, document

    def _op_doc(self, op: dict[str, Any]) -> dict[str, Any]:
        recipe = self.recipes[op["recipe"]]
        elapsed = max(0.0, self.clock.now() - op["started"])
        done = (
            op["bytes"]
            if op["state"] == "succeeded"
            else op["bytes"] // 2
            if op["state"] == "backoff"
            and recipe.download_bytes_loop
            and int(elapsed // 600) % 2
            else 0
            if op["state"] == "backoff"
            else int(op["bytes"] * min(elapsed / op["duration"], 0.99))
        )
        doc: dict[str, Any] = {
            "id": op["id"],
            "request_id": op.get("request"),
            "request": op.get("intent"),
            "recipe_revision_id": op.get("recipe_revision_id"),
            "recipe_content_sha256": op.get("recipe_content_sha256"),
            "state": "backoff"
            if op.get("parked") and op["state"] == "running"
            else op["state"],
            "progress": {
                "completed_bytes": done,
                "total_bytes": op["bytes"],
                "smoothed_bytes_per_second": op["bytes"] / op["duration"]
                if op["state"] == "running"
                else 0,
            },
            "children": [],
        }
        if op["state"] == "succeeded":
            # The typed result (RecipeImageAvailabilityResult): fixed by the recipe's
            # content, so a genuine refetch returns the same identity.
            def digest(label: str) -> str:
                return hashlib.sha256(f"{label}:{recipe.content}".encode()).hexdigest()

            doc["result"] = {
                "schema_version": 2,
                "recipe_content_sha256": op.get("recipe_content_sha256"),
                "artifact_set_sha256": digest("set"),
                "model_content_digests": [],
                "image_digest": f"sha256:{digest('image')}",
                "oci_archive_sha256": digest("oci"),
                "image_bytes": 1,
                "build_id": f"build-{recipe.content}",
            }
        if op["state"] == "backoff" and recipe.download_access_denied_for:
            recorded = json.loads(
                (
                    ROOT
                    / "tests/fixtures/sweep-verdicts/recipe-operation-access-denied.json"
                ).read_text()
            )
            doc["children"] = [
                c for c in recorded["children"] if c["kind"] == "model-cache"
            ]
        elif op["state"] == "backoff" and not (
            recipe.download_stuck_backoff or recipe.download_bytes_loop
        ):
            # vonk-forge model_cache/repair.py ``_capacity_holds``: a retryable wait.
            doc["children"] = [
                {
                    "kind": "model-cache",
                    "state": "backoff",
                    "failure": {
                        "code": "model_cache.download_blocked",
                        "detail": "insufficient-reserved-storage",
                        "retryable": True,
                        "recovery_actions": ["free_space", "resume"],
                    },
                }
            ]
        if op.get("parked") and op["state"] == "running":
            doc["children"] = [{"kind": "model-cache", "state": "running"}]
        if op["state"] == "failed":
            doc["failure"] = {
                "code": (
                    "dockerfile.heredoc_forbidden"
                    if recipe.fail_download == "policy"
                    else recipe.fail_download_code
                ),
                "detail": recipe.fail_download,
                "recovery_actions": [],
            }
            doc["children"] = [{"kind": "model-cache", "state": "failed"}]
        return doc

    def _op_progress(self, a: list[str]) -> tuple[int, Any]:
        if "--request-key" in a:
            op_id = self.by_request.get(a[a.index("--request-key") + 1])
        else:
            op_id = a[2]
        if op_id not in self.ops:
            return self._error("controller.not_found", "unknown operation")
        return 0, self._op_doc(self.ops[op_id])

    # -- fleet ---------------------------------------------------------------------

    def _platform(self) -> dict[str, Any]:
        observed = self.clock.now() - self.platform_observation_age

        def timestamp(value):
            return datetime.fromtimestamp(value, UTC).isoformat()

        return {
            "observed_at": timestamp(observed),
            "api": {
                "source_sha": self.api_source_sha,
                "control_contract_sha256": self.api_contract_sha256,
            },
            "workers": [
                {
                    "source_sha": self.worker_source_sha,
                    "worker_contract_sha256": self.worker_contract_sha256,
                    "process_instance_id": self.worker_instance,
                    "loop_sequence": 1,
                    "completed_at": timestamp(observed - self.worker_observation_age),
                }
            ],
            "worker_issue": self.worker_issue,
            # Additive (vonk-forge #1495): omitted unless a test sets it, like an older Controller.
            **(
                {"stalled_applications": self.stalled_applications}
                if self.stalled_applications is not None
                else {}
            ),
        }

    def _fleet(self) -> dict[str, Any]:
        nodes = []
        self.fleet_reads += 1
        flaky = self.fleet_reads <= self.flaky_fleet_reads
        for node_id, name in self.sparks:
            loaded = []
            for run in self.runs:
                if node_id not in run["node_ids"]:
                    continue
                entry: dict[str, Any] = {
                    "alias": run["alias"],
                    "run_id": run["run_id"],
                    "healthy": run["ready"],
                    # A held job run serves with its route withdrawn (vonk-forge #1494).
                    "route_state": ("withdrawn" if _is_job(self, run) else "published")
                    if run["ready"]
                    else "pending",
                    "run_state": "running" if run["ready"] else "starting",
                }
                revision = (
                    run["recipe_revision_id"]
                    if "recipe_revision_id" in run
                    else (
                        f"rev-{self.recipes[run['recipe']].content}"
                        if run.get("recipe") in self.recipes
                        else None
                    )
                )
                if revision is not None:
                    entry["recipe_revision_id"] = revision
                if isinstance(run.get("option_choices"), dict):
                    entry["option_choices"] = dict(run["option_choices"])
                loaded.append(entry)
            nodes.append(
                {
                    "id": node_id,
                    "display_name": name,
                    "connection": {
                        "online_state": "reconnecting"
                        if node_id in self.offline_nodes
                        or (flaky and node_id == self.sparks[-1][0])
                        else "online",
                        **(
                            self.offline_facts.get(node_id, {})
                            if node_id in self.offline_nodes
                            else {}
                        ),
                    },
                    "inventory": {
                        "host_memory_total_bytes": SPARK_MEMORY,
                        "disk_free_bytes": 10**12,
                        **(
                            {
                                "host_settings": {
                                    "swap": {
                                        "total_bytes": self.swap[node_id][0],
                                        "free_bytes": self.swap[node_id][1],
                                    }
                                }
                            }
                            if node_id in self.swap
                            else {}
                        ),
                    },
                    "loaded": loaded,
                    "run_exits": self.run_exits.get(node_id, []),
                    "warnings": self.warnings.get(node_id, []),
                    "telemetry": {
                        "sample": {
                            "memory_total_bytes": SPARK_MEMORY,
                            "memory_available_bytes": SPARK_MEMORY
                            - 4 * GB
                            - sum(
                                self.recipes[run["recipe"]].observed_memory
                                for run in self.runs
                                if node_id in run["node_ids"]
                                and run["recipe"] in self.recipes
                            ),
                        }
                    },
                }
            )
        return {"nodes": nodes}

    # -- profiles --------------------------------------------------------------------

    def _profile(self, number: int | None, verb: str, a: list[str]) -> tuple[int, Any]:
        n = number or 1
        if verb == "list":
            return 0, {
                "profiles": [
                    {
                        "number": k,
                        "definition": {
                            "assignments": [],
                            "labels": v.get("labels", {}),
                        },
                    }
                    for k, v in sorted(self.profiles.items())
                ]
            }
        if verb in ("progress", "export"):  # reads never create a profile
            data = self.profiles.get(n) or self._empty()
        else:
            data = self.profiles.setdefault(n, self._empty())
        if verb == "add" and n == 91 and self.reject_pins:
            return self._error("profile.refused", "assignment limit reached")
        if verb == "add":
            key, alias = a[0], a[a.index("--as") + 1]
            names = [a[i + 1] for i, x in enumerate(a) if x == "--spark"]
            # The Controller's own refusals of a profile edit, in the wording of
            # its CLI contract check and its 422.
            if not _ALIAS.fullmatch(alias):
                return self._error(
                    "control.api_error",
                    "document does not match the canonical FleetProfileInput "
                    "contract: $.assignments[0].assignment_name: violates pattern "
                    f"{ENDPOINT_ALIAS_PATTERN!r}",
                )
            if any(
                x["assignment_name"] == alias and x["recipe_selector"] != key
                for x in data["assignments"]
            ):
                return self._error(
                    "controller.invalid_request",
                    "request is invalid: body: Value error, running profile "
                    "assignment aliases must be unique",
                )
            data["assignments"] = [
                x for x in data["assignments"] if x["assignment_name"] != alias
            ]
            if (
                self.max_assignments is not None
                and len(data["assignments"]) >= self.max_assignments
            ):
                return self._error(
                    "control.api_error",
                    "document does not match the canonical FleetProfileInput "
                    f"contract: $.assignments: violates maxItems {self.max_assignments}",
                )
            data["assignments"].append(
                {
                    "recipe_selector": key,
                    "spark_ids": names,
                    "assignment_name": alias,
                    "desired_state": a[a.index("--state") + 1],
                }
            )
            data["revision"] += 1
            return 0, {"revision": data["revision"]}
        if verb == "remove":
            before = len(data["assignments"])
            data["assignments"] = [
                x for x in data["assignments"] if x["assignment_name"] != a[0]
            ]
            if len(data["assignments"]) == before:
                return self._error(
                    "selector.absent", "assignment is absent or ambiguous"
                )
            data["revision"] += 1
            return 0, {"revision": data["revision"]}
        if verb == "export":
            return 0, {
                "assignments": data["assignments"],
                "name": f"profile {n}",
                "labels": data.get("labels", {}),
            }
        if verb == "configure":
            for item in a:
                if "=" in item and not item.startswith("-"):
                    name, _, value = item.partition("=")
                    data.setdefault("labels", {})[name] = value
            data["revision"] += 1
            return 0, {"revision": data["revision"]}
        if verb == "endpoint":
            alias = a[0] if a else ""
            return 0, {
                "assignments": [
                    {
                        "alias": x["assignment_name"],
                        "state": "published",
                        "endpoint": {
                            "alias": x["assignment_name"],
                            "api_base": f"{self.api_root}/{x['assignment_name']}/v1",
                        },
                    }
                    for x in data["assignments"]
                    if x["assignment_name"] == alias or not alias
                ]
            }
        if verb == "progress":
            return self._app_progress(data, a)
        if verb == "cancel":
            app = self.apps.get(a[0])
            if (
                app
                and app["state"] in ("queued", "running")
                and self._selected_adopter(app)
            ):
                # continuing_effects.py: the continuing effects belong to the newer
                # selected request (FleetProfileInvalid CONFLICT, cancellation.py).
                return self._error(
                    "profile.request_invalid",
                    "Profile effects belong to a newer selected request; "
                    "cancel that application instead",
                )
            if app and app["state"] in ("queued", "running"):
                app["state"] = "cancelled"
                app["cancel"] = True
                stopping = {
                    item["alias"] for item in app["assign"] if not item["resolved"]
                }
                for run in [r for r in self.runs if r["alias"] in stopping]:
                    recipe = self.recipes.get(run["recipe"])
                    if lag := recipe.orphan_seconds if recipe else 0:
                        self.orphans[run["alias"]] = self.clock.now() + lag
                self.runs = [
                    r
                    for r in self.runs
                    if r["alias"] not in stopping or r["alias"] in self.orphans
                ]
            return 0, self._app_doc(app) if app else {}
        if verb == "load":
            return self._load(n, data, a)
        return self._error("unsupported", f"profile {verb}")

    def review_assignments(self, data: dict[str, Any]) -> dict[str, Any]:
        """The preview's resolved assignments: alias and recipe revision of each running one."""
        return {
            "resolved_assignments": [
                {
                    "id": f"id-{x['assignment_name']}",
                    "alias": x["assignment_name"],
                    "desired_state": x["desired_state"],
                    "recipe_revision_id": self.review_revisions.get(
                        x["recipe_selector"]
                    )
                    or f"rev-{self.recipes[x['recipe_selector']].content}",
                }
                for x in data["assignments"]
                if x["desired_state"] == "running"
                and x["recipe_selector"] in self.recipes
                and self.review_revisions.get(x["recipe_selector"], "") is not None
            ]
        }

    def _desired_by_spark(
        self, data: dict[str, Any]
    ) -> dict[str, list[dict[str, Any]]]:
        out: dict[str, list[dict[str, Any]]] = {}
        for x in data["assignments"]:
            if x["desired_state"] != "running":
                continue
            for name in x["spark_ids"]:
                out.setdefault(name, []).append(x)
        return out

    def _identical_renames(self, data: dict[str, Any]) -> dict[str, str]:
        """vonk-forge #2112: a run matching an assignment by execution identity (recipe and
        Sparks) under another route alias is kept and renamed by a load, never restarted."""
        names = {name: nid for nid, name in self.sparks}
        wanted = [x for x in data["assignments"] if x["desired_state"] == "running"]
        taken = {x["assignment_name"] for x in wanted}
        renames: dict[str, str] = {}
        for run in self.runs:
            if run["alias"] in taken:
                continue
            for x in wanted:
                if (
                    x["assignment_name"] not in renames.values()
                    and x["assignment_name"] not in {r["alias"] for r in self.runs}
                    and run["recipe"] == x["recipe_selector"]
                    and run["node_ids"] == [names[s] for s in x["spark_ids"]]
                ):
                    renames[run["alias"]] = x["assignment_name"]
                    break
        return renames

    def _load(self, n: int, data: dict[str, Any], a: list[str]) -> tuple[int, Any]:
        by_spark = self._desired_by_spark(data)
        renames = self._identical_renames(data)
        if "--review" not in a:
            for run in self.runs:
                run["alias"] = renames.get(run["alias"], run["alias"])
        running = {r["alias"]: r for r in self.runs}
        names = {name: nid for nid, name in self.sparks}
        blocked: dict[str, list[dict[str, str]]] = {}
        for spark, items in by_spark.items():
            total = (
                sum(self.recipes[i["recipe_selector"]].memory for i in items) + 8 * GB
            )
            # The Controller admits one oversized estimate on a Spark that holds nothing
            # (vonk-forge #2020); it refuses while anything else is held or colocated.
            holds = (
                len(items) > 1
                or any(names[spark] in r["node_ids"] for r in self.runs)
                or any(
                    e["state"] == "pending" and names[spark] in e["node_ids"]
                    for app in self.apps.values()
                    for e in app.get("effects", [])
                )
            )
            if total > SPARK_MEMORY and holds:
                for i in items:
                    if i["assignment_name"] not in running:
                        blocked.setdefault(i["assignment_name"], []).append(
                            {
                                "code": "run-switch.resource.insufficient_capacity",
                                "detail": f"{spark} lacks memory",
                            }
                        )
        desired_aliases = {
            x["assignment_name"]
            for x in data["assignments"]
            if x["desired_state"] == "running"
        }
        if "--review" in a:
            adopted = []
            # An identical repeat of an application's whole profile is a new request:
            # the Controller adopts nothing from it (continuing_effects.py).
            repeat = hashlib.sha256(
                json.dumps(data["assignments"], sort_keys=True).encode()
            ).hexdigest()
            for x in data["assignments"]:
                existing = running.get(x["assignment_name"])
                if (
                    existing is None
                    or existing["ready"]
                    or existing["recipe"] != x["recipe_selector"]
                    or existing["node_ids"] != [names[s] for s in x["spark_ids"]]
                ):
                    continue
                for app in self.apps.values():
                    if (
                        app["state"] not in ("queued", "running")
                        or app.get("admission_pending")
                        or app.get("plan_digest") == repeat
                    ):
                        continue  # continuing_effects.py: pending and repeats adopt nothing
                    child = next(
                        (
                            item
                            for item in app["assign"]
                            if item["alias"] == x["assignment_name"]
                            and not item["resolved"]
                        ),
                        None,
                    )
                    if child is not None:
                        adopted.append(
                            {
                                "application_id": app["id"],
                                "plan_digest": app["plan_digest"],
                                "workload_intent_ordinal": child["ordinal"],
                                "node_ids": sorted(existing["node_ids"]),
                                "assignment_ids": child["assignment_ids"],
                            }
                        )
                        break
            if self.cleanup_adoption:
                for original in self.apps.values():
                    pending_stops = [
                        row
                        for row in original.get("effects", [])
                        if row["state"] == "pending"
                        and row["application_id"] == original["id"]
                    ]
                    if pending_stops:
                        adopted.append(
                            {
                                "application_id": original["id"],
                                "plan_digest": original["plan_digest"],
                                "workload_intent_ordinal": 1,
                                "node_ids": sorted(
                                    {
                                        node
                                        for row in pending_stops
                                        for node in row["node_ids"]
                                    }
                                ),
                                "assignment_ids": [],
                                "stops": [
                                    {
                                        "effect": row["stop_effect"],
                                        "queue_index": row["queue_index"],
                                        "operation_id": row["operation_id"],
                                        "request_key": row["request_key"],
                                    }
                                    for row in pending_stops
                                ],
                            }
                        )
            self.reviewed_cleanup_effects.append(adopted)
            doc = {
                "allowed": not blocked,
                "waits_for_preparation": False,
                **self.review_assignments(data),
                "effects": {
                    "adopted": adopted,
                    "runs": [
                        {
                            "alias": renames.get(r["alias"], r["alias"]),
                            **(
                                {"previous_alias": r["alias"]}
                                if r["alias"] in renames
                                else {}
                            ),
                            "run_id": r["run_id"],
                            "installation_id": r.get("installation_id")
                            or str(uuid5(NAMESPACE_URL, r["run_id"])),
                            "node_ids": r["node_ids"],
                            "action": "keep"
                            if r["alias"] in desired_aliases or r["alias"] in renames
                            else "stop",
                        }
                        for r in self.runs
                    ],
                },
                "admission_decisions": [
                    {
                        "alias": alias,
                        "allowed": False,
                        "blockers": found,
                    }
                    for alias, found in blocked.items()
                ],
                "reasons": [],
            }
            return (0 if not blocked else 2), doc
        request = a[a.index("--request-key") + 1]
        if request in self.by_request:
            return 0, self._app_doc(self.apps[self.by_request[request]])
        if self.stale_loads > 0 and data.get("latest"):
            self.stale_loads -= (
                1  # an old, finished application comes back for a new request
            )
            return 0, self._app_doc(self.apps[data["latest"]])
        app_id = self._id("app")
        plan_digest = hashlib.sha256(
            json.dumps(data["assignments"], sort_keys=True).encode()
        ).hexdigest()
        borrowed_effects = [
            row
            for original in self.apps.values()
            for row in original.get("effects", [])
            if row["state"] == "pending" and row["application_id"] == original["id"]
        ]
        # A newer whole-fleet observer retains original effects, never takes ownership.
        effects = []
        pending_targets = {
            row["target_id"]
            for original in self.apps.values()
            for row in original.get("effects", [])
            if row["state"] == "pending"
        }
        for run in self.runs:
            if run["alias"] in desired_aliases or run["run_id"] in pending_targets:
                continue
            index = len(effects)
            scope = {
                "run_id": run["run_id"],
                "installation_id": run.get("installation_id")
                or str(uuid5(NAMESPACE_URL, run["run_id"])),
                "alias": run["alias"],
                "node_ids": sorted(run["node_ids"]),
                "action": "stop",
            }
            effects.append(
                {
                    "effect_id": f"{app_id}:queue:{index}:stop:{run['run_id']}",
                    "application_id": app_id,
                    "plan_digest": plan_digest,
                    "workload_intent_ordinal": 1,
                    "queue_index": index,
                    "kind": "stop",
                    "target_id": run["run_id"],
                    "node_ids": scope["node_ids"],
                    "request_key": str(uuid5(NAMESPACE_URL, f"{request}/stop/{index}")),
                    "operation_id": str(uuid5(NAMESPACE_URL, f"{app_id}/stop/{index}")),
                    "original_operation_id": None,
                    "state": "pending",
                    "result": None,
                    "stop_effect": scope,
                    "finish_at": self.clock.now()
                    + self.cleanup_stop_seconds.get(run["alias"], 0.0),
                }
            )
        if self.ignore_clearing > 0 and not desired_aliases:
            self.ignore_clearing -= 1  # a new application that stops nothing
            effects = []
        else:
            # Stop receipts, rather than this apply acceptance, remove physical runs.
            pass
        assign = []
        held_by: list[dict[str, str]] = []
        replaced: list[dict[str, Any]] = []
        started: list[dict[str, Any]] = []
        for x in data["assignments"]:
            alias = x["assignment_name"]
            if x["desired_state"] != "running":
                continue
            existing = running.get(alias)
            exact = (
                existing is not None
                and existing["recipe"] == x["recipe_selector"]
                and existing["node_ids"] == [names[s] for s in x["spark_ids"]]
            )
            if exact:
                assert existing is not None
                if not existing["ready"]:
                    # The new whole-fleet snapshot waits on the unchanged child;
                    # the original application keeps owning and reporting it.
                    child = next(
                        (
                            item
                            for app in reversed(list(self.apps.values()))
                            if app["state"] in ("queued", "running")
                            for item in app["assign"]
                            if item["alias"] == alias and not item["resolved"]
                        ),
                        None,
                    )
                    if child is not None:
                        assign.append(child)
                continue
            if existing is not None:
                replaced.append(existing)
            recipe = self.recipes[x["recipe_selector"]]
            started.append(
                {
                    "alias": alias,
                    "recipe": recipe.key,
                    "run_id": self._id("run"),
                    "node_ids": [names[s] for s in x["spark_ids"]],
                    "ready": False,
                }
            )
            hold = None
            if recipe.blocked and recipe.blocked_for is not None:
                hold = self.held_until.setdefault(
                    recipe.key, self.clock.now() + recipe.blocked_for
                )
            if recipe.blocked and (hold is None or self.clock.now() < hold):
                held_by.append(
                    {
                        "code": recipe.blocker_code,
                        "detail": "1 exact active run claim(s) may retain 0..100000000000 bytes",
                        "severity": "error",
                        **({} if recipe.blocker_unnamed else {"assignment": alias}),
                    }
                )
            assign.append(
                {
                    "alias": alias,
                    "node_ids": [names[s] for s in x["spark_ids"]],
                    "ordinal": len(assign) + 1,
                    "assignment_ids": [self._id("assignment")],
                    "at": (
                        10**12
                        if recipe.blocked and hold is None
                        else max(self.clock.now(), hold or 0.0)
                        + recipe.copy_seconds
                        + recipe.load_seconds
                    ),
                    "fail": recipe.blocked_then or recipe.fail_load,
                    "phase": recipe.fail_phase,
                    "resolved": False,
                }
            )
        # The load fences the Sparks it changes: new runs and stopped ones.
        nodes = {
            node
            for item in [*started, *effects, *borrowed_effects]
            for node in item["node_ids"]
        }
        # queue_application.py:622-677: an older bound load whose intent scope meets
        # this load's fence, and that keeps no adopted (unchanged) child, is
        # superseded by this one, naming it; a removed assignment's child is
        # cancelled (run_switch_operations/advance.py) and its run stopped above.
        adopted_children = {id(item) for item in assign}
        for older in self.apps.values():
            if (
                older["profile"] == n
                and older["state"] in ("queued", "running")
                and not older.get("admission_pending")
                and not older.get("owner")
                and older.get("nodes", set()) & nodes
                and any(not item["resolved"] for item in older["assign"])
                and not any(id(item) in adopted_children for item in older["assign"])
            ):
                older.update(
                    state=LifecycleState.SUPERSEDED,
                    superseded_by=app_id,
                    reason_code="superseded-by-intent",
                    reason="Profile order was replaced by a later scoped intent",
                )
        self.apps[app_id] = {
            "id": app_id,
            "profile": n,
            "plan_digest": plan_digest,
            "nodes": nodes,
            "parked_effects": effects + borrowed_effects,
            "parked_runs": replaced,
            "parked_runs_new": started,
            "created": self.clock.now(),
            "assign": assign,
            "state": LifecycleState.QUEUED if held_by else LifecycleState.RUNNING,
            "admission_pending": bool(held_by),
            "accepted_revision": data.get("revision"),
            "replan_at": self.clock.now() + self.admission_retry_seconds,
            "request_key": request,
            "copy": max(
                (
                    self.recipes[x["recipe_selector"]].copy_seconds
                    for x in data["assignments"]
                    if x["desired_state"] == "running"
                    and x["assignment_name"] not in running
                ),
                default=0.0,
            ),
            "blocked": bool(held_by),
            "held_until": max(
                (
                    self.held_until.get(x["recipe_selector"], float("inf"))
                    for x in data["assignments"]
                    if x["assignment_name"] not in running
                    and self.recipes[x["recipe_selector"]].blocked
                ),
                default=float("inf"),
            ),
            "held_by": held_by,
            "start_progress": any(
                self.recipes[x["recipe_selector"]].start_progress
                for x in data["assignments"]
                if x["assignment_name"] not in running
            ),
            "copy_stalls": any(
                self.recipes[x["recipe_selector"]].copy_stalls
                for x in data["assignments"]
                if x["assignment_name"] not in running
            ),
            "copy_reexecutes": any(
                self.recipes[x["recipe_selector"]].copy_reexecutes
                for x in data["assignments"]
                if x["assignment_name"] not in running
            ),
            "copy_retries": any(
                self.recipes[x["recipe_selector"]].copy_retries
                for x in data["assignments"]
                if x["assignment_name"] not in running
            ),
            "phase_flap": any(
                self.recipes[x["recipe_selector"]].phase_flap
                for x in data["assignments"]
                if x["assignment_name"] not in running
            ),
        }
        if not held_by:
            self._admit(self.apps[app_id])
        data["latest"] = app_id
        self.by_request[request] = app_id
        self._tick()
        if not assign and not effects and not borrowed_effects:
            self.apps[app_id]["state"] = "succeeded"
        return 0, self._app_doc(self.apps[app_id])

    def _child_progress(self, app: dict[str, Any]) -> dict[str, Any]:
        """The Controller's child progress, shaped as run_switch_progress.py merges it.

        ``bytes`` is the max-merged aggregate; ``operation`` is the current attempt's
        snapshot, replaced on every merge (a retry resets it), whose
        ``last_progress_at`` is restamped only when its bytes, items or phase advance.
        """
        now = self.clock.now()
        elapsed = now - app.get("created", 0)
        copy = app.get("copy", 0.0)
        total = 318 * 2**30

        def stamp(at: float) -> str:
            return datetime.fromtimestamp(at, UTC).isoformat()

        if app["state"] in ("queued", "running") and copy > 0 and elapsed < copy:
            moved_at = now
            done = int(total * elapsed / copy)
            attempt_bytes, retry, key = done, None, None
            if app.get("copy_reexecutes"):
                key = "copy-1"
                if elapsed > copy * 0.5:  # re-executed from zero under attempt 1
                    key = "copy-2"
                    attempt_bytes = int(total * (elapsed - copy * 0.5) / copy)
                    done = max(attempt_bytes, int(total * 0.5))
            elif app.get("copy_stalls") and done > total * 0.2:
                done = attempt_bytes = int(total * 0.2)  # frozen at 20 %
                moved_at = app["created"] + copy * 0.2
            elif app.get("copy_retries"):
                attempt = int(elapsed // (copy * 0.2))  # every attempt fails at 20 %
                attempt_bytes = int(total * (elapsed - attempt * copy * 0.2) / copy)
                done = max(attempt_bytes, int(total * 0.2) if attempt else 0)
                retry = attempt + 1 if attempt else None
            return {
                "phase": "target-copy",
                "bytes": done,
                "total_bytes": total,
                "retry_attempt": retry,
                "operation": {
                    "phase": "copying",
                    "completed_bytes": attempt_bytes,
                    "last_progress_at": stamp(moved_at),
                    **({"checkpoint": {"key": key}} if key else {}),
                },
            }
        if app.get("phase_flap") and app["state"] in ("queued", "running"):
            flips = int(elapsed // 30)  # a phase change restamps the progress time
            return {
                "phase": "runtime-install",
                "bytes": 0,
                "operation": {
                    "phase": ("prepare", "runtime-preflight")[flips % 2],
                    "activity": "waiting",
                    "completed_bytes": 0,
                    "last_progress_at": stamp(app["created"] + flips * 30),
                },
            }
        if app.get("start_progress") and app["state"] in ("queued", "running"):
            items = int(elapsed // 60)
            return {
                "phase": "start",
                "operation": {
                    "phase": "start",
                    "completed_items": items,
                    "last_progress_at": stamp(app["created"] + items * 60),
                },
            }
        return {"phase": app.get("phase")}

    def _app_doc(self, app: dict[str, Any]) -> dict[str, Any]:
        # pending_application.py: queued, no operation or child, step 0, with a wait.
        pending = app.get("admission_pending") and app["state"] == LifecycleState.QUEUED
        return {
            "id": app["id"],
            "request_key": app.get("request_key", ""),
            "state": app["state"],
            "status_reason": app.get("reason"),
            "superseded_by": app.get("superseded_by"),
            "reason_code": app.get("reason_code"),
            "retry_of_application_id": app.get("successor_of"),
            "blockers": app.get("blockers", []),
            "current_operation_id": None if pending else app["id"],
            **(
                {"current_step": 0, "wait": self._admission_wait(app)}
                if pending
                else {}
            ),
            "progress": {
                "admission_pending": bool(pending),
                **(
                    {"effects": effects}
                    if (effects := self._effect_rows(app)) or self.cleanup_projection
                    else {}
                ),
                "child_progress": {} if pending else self._child_progress(app),
                "intended_profile": {
                    "assignments": [
                        {
                            "id": item["assignment_ids"][0],
                            "alias": item["alias"],
                            "nodes": [
                                {
                                    "node_id": node,
                                    "rank": rank,
                                    "role": "entrypoint" if rank == 0 else "worker",
                                }
                                for rank, node in enumerate(item["node_ids"])
                            ],
                        }
                        for item in app["assign"]
                    ]
                },
                "switch_adapter": {"assignment_failures": app.get("failures", [])},
                "blockers": (
                    app.get("held_by", [])
                    if app.get("blocked") and app["state"] in ("queued", "running")
                    else []
                ),
            },
            **(
                {"cancellation": {"cause": app.get("cause", "operator")}}
                if app.get("cancel")
                else {}
            ),
        }

    @staticmethod
    def _admission_wait(app: dict[str, Any]) -> dict[str, Any]:
        """The deferred admission's wait (persisted_waits.schedule_wait on the application)."""
        reason = "observation-unavailable"
        return {
            "reason": reason,
            "blockers": [
                {
                    "code": reason,
                    "detail": reason,
                    "operation": {"id": app["id"], "kind": "fleet-profile"},
                    "severity": "warning",
                }
            ],
        }

    def _app_progress(self, data: dict[str, Any], a: list[str]) -> tuple[int, Any]:
        if "--load" in a:
            app = self.apps.get(a[a.index("--load") + 1])
        elif "--request-key" in a:
            app = self.apps.get(
                self.by_request.get(a[a.index("--request-key") + 1], "")
            )
        else:
            app = self.apps.get(data.get("latest") or "")
        if app is None:
            return self._error("controller.not_found", "no application")
        return 0, self._app_doc(app)


# -- harness -----------------------------------------------------------------------


def _is_job(fleet: FakeFleet, run: dict[str, Any]) -> bool:
    recipe = fleet.recipes.get(run.get("recipe", ""))
    return recipe is not None and recipe.adapter.endswith("-job")


def make_definitions(recipes: list[FakeRecipe]) -> Any:
    """Definitions for fake recipes: the repository's real M0 and A391 service cases.

    A job recipe gets one job: the digit PNG fixture in, one PNG out.
    """

    shared = json.loads(
        (ROOT / "qualification" / "shared.json").read_text(encoding="utf-8")
    )
    document = {
        "fixtures": shared["fixtures"],
        "service_case_templates": shared["service_case_templates"],
        "service_recipes": {
            r.key: {"alias": r.alias or r.slug, "smoke_cases": ["M0", "A391"]}
            for r in recipes
            if r.adapter == "openai"
        },
        "recipes": {
            r.key: {
                "interface": r.adapter,
                "parameters": {},
                "inputs": [{"slot": "image", "fixture": "service-digit7-png"}],
                "output_limits": {
                    "max_files": 1,
                    "max_file_bytes": 1048576,
                    "max_total_bytes": 1048576,
                    "allowed_media_types": ["image/png"],
                },
                "timeout_seconds": 300,
                "assertions": [
                    {"kind": "file-count", "exact": 1},
                    {"kind": "format", "format": "png"},
                ],
            }
            for r in recipes
            if r.adapter.endswith("-job")
        },
    }
    return Definitions(document, ROOT / "qualification")


class ImmediateExecutor(DaemonExecutor):
    """Runs the work in the caller's thread, so the fake clock never races it.

    A test about work that is still going sets ``DaemonExecutor`` itself.
    """

    def submit(self, fn, *args):
        future = Future()
        try:
            future.set_result(fn(*args))
        except BaseException as error:  # noqa: BLE001 - delivered through the future, as the real one does
            future.set_exception(error)
        return future


def _locked(runner: Any) -> Any:
    """Reads of one pass run concurrently; the fake Controller takes one call at a time."""
    lock = threading.RLock()

    def call(argv: Any, timeout: float) -> Any:
        with lock:
            return runner(argv, timeout)

    return call


def make_sweep(
    tmp_path: Path,
    recipes: list[FakeRecipe],
    models: list[FakeModel],
    *,
    gateway: Gateway | None = None,
    fleet: FakeFleet | None = None,
    **overrides: Any,
) -> tuple[Any, FakeFleet, FakeClock]:

    if fleet is None:
        clock = FakeClock()
        root = gateway.start() if gateway else "http://127.0.0.1:1"
        fleet = FakeFleet(clock, recipes, models, root)
    clock = fleet.clock
    prefetch = overrides.pop("prefetch", PrefetchConfig(pin_profile=91))
    # The fake source authored what the fake catalog serves now, unless a test says otherwise.
    authored = overrides.pop(
        "authored", {key: r.content for key, r in fleet.recipes.items()}
    )
    settings: dict[str, Any] = {
        "poll_seconds": 10.0,
        "catalog_seconds": 10.0,
        "status_seconds": 30.0,
        "owner_poll_seconds": 10.0,
        "retry_delay": 30.0,
        "defer_delay": 60.0,
        "boost": (),
        **overrides,
    }
    config = SweepConfig(
        state_dir=tmp_path, authority_id="test-authority", prefetch=prefetch, **settings
    )
    sweep = Sweep(
        config,
        Vonkctl("vonkctl", runner=_locked(fleet.runner)),
        State.load(tmp_path / "state.json", clock.now),
        ResultsLog(tmp_path / "results.jsonl", "test-authority"),
        make_definitions(recipes),
        clock,
        executor=ImmediateExecutor(),
        authored=authored,
    )
    sweep.catalog_executor = ImmediateExecutor()
    return sweep, fleet, clock


def production_service_cases(
    definitions: Definitions, key: str, alias: str
) -> list[dict[str, Any]]:
    """The recipe's smoke cases rendered as the sweep does: with its api document's voice."""
    api = definitions.recipe_api(key.partition("/")[2])
    return definitions.service_cases(key, alias, speech_voice(api))

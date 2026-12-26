"""Keep the NAS ahead of the Sparks: bounded downloads, and pins against eviction.

``recipe download`` fetches a recipe's model (Hugging Face) and its runtime
image (GHCR) as children of one operation, so the two sources already run
concurrently inside an operation; the prefetcher adds concurrency across
operations. Two budgets bound it: model downloads in flight and image-only
pulls in flight.

The Controller owns NAS space: it admits a download only into the free space
the running transfers leave, and a shortfall is a queued ``download_blocked``
wait while retention evicts unused model files, least recently used first.
The sweep shows it as a typed NAS-space wait whose window restarts while the
Controller holds it: no attempt spent, no infrastructure problem, no pause of
other downloads or pulls. A terminal ``free_space`` failure is a wait too and
pauses new model downloads for a while.

The Controller never evicts what a saved profile names, loaded or not. The
prefetcher therefore keeps one never-loaded *pin profile* that names every
recipe that has been downloaded (or is downloading) and not yet tested, and
removes each recipe from it once tested. While sets the online lanes can test
fill the profile, a new model download waits for pin capacity: an unpinned
untested set would be evicted and downloaded again. Sets no online topology can
test hold nothing, and are downloaded when their lanes return.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from typing import Any, Protocol

from recipe_tooling.qualification.identity import execution_key

from .catalog import Model, Recipe
from .fanout import DaemonExecutor, gather
from .identity import AcceptedRequest, content_identity, verdict_matches
from .lifecycle import TERMINAL, WAITING, LifecycleState, RetestReason, active
from .policy import (
    Boost,
    Failure,
    GroupPlan,
    RateTracker,
    assets_cached,
    classify,
    excerpt,
    plan_groups,
)
from .receipt import receipt_failure, terminal_outcome
from .state import State
from .verdict import (
    CONTROLLER_OWNED_WAITS,
    Disposition,
    Progress,
    RecoveryReason,
    disposition,
    download_signal,
    progress_verdict,
    reply_disposition,
    request_refused,
    retry_delay,
    wait_expiry,
    watch_expired,
)
from .vonkctl import (
    CONTROLLER_NOT_FOUND,
    Reply,
    Vonkctl,
    VonkctlError,
    request_key,
)

# The stall window of a download: no bytes, items, phase or last-progress change for this long.
DOWNLOAD_STALL_SECONDS = 3600.0


class FailureHandler(Protocol):
    def __call__(
        self, key: str, failure: Failure, op_id: str | None, *, model_level: bool
    ) -> None: ...


DoneHandler = Callable[[str], None]


def _open(record: Mapping[str, Any]) -> bool:
    """An accepted request that has not ended, also one that waits for an operator."""
    state = record.get("state")
    return state in WAITING or (state != DOWNLOAD_RETIRED and active(state))


def _holds_slot(record: Mapping[str, Any], now: float) -> bool:
    """A download that moves. One that waits on an operator, on access terms or on NAS
    space, or that is shown as stalled, leaves its slot to one that can."""
    watch = record.get("watch") or {}
    return (
        record.get("state") not in WAITING
        and (watch.get("wait") or {}).get("reason") not in CONTROLLER_OWNED_WAITS
        and not watch_expired(watch, now, window=DOWNLOAD_STALL_SECONDS)
    )


@dataclass(frozen=True)
class PrefetchConfig:
    max_model_downloads: int = 3
    max_image_pulls: int = 2
    pin_profile: int | None = None
    pins_per_tick: int = 8
    retry_cooldown: float = 120.0
    pressure_pause: float = 600.0
    group_window: int = 16
    pin_spark: str = ""  # a Spark to name in the (never loaded) pin profile


# The Controller's FleetProfileInput contract: $.assignments maxItems. The contract schema is
# not vendored in contracts/, so the limit is named here.
PIN_PROFILE_MAX_ASSIGNMENTS = 64
PIN_RETRY_MAX_SECONDS = 3600.0


#: A download record the sweep gave up on without a Controller state: a local disposition, not a
#: ``LifecycleState`` (download records mix both; separating them is a follow-up).
DOWNLOAD_RETIRED = "retired"
SWEEP_LABEL = ("purpose", "hardware-sweep")
PIN_ALIAS_PREFIX = "pin-"


RESULT_KEYS = ("artifact_set_sha256", "oci_archive_sha256", "build_id")


def result_identity(document: Mapping[str, Any]) -> dict[str, str]:
    """What a finished download produced: the typed ``result`` of the operation."""
    result = document.get("result")
    if not isinstance(result, Mapping):
        return {}
    return {
        name: value
        for name in RESULT_KEYS
        if isinstance(value := result.get(name), str)
    }


def pin_alias(key: str) -> str:
    return (
        PIN_ALIAS_PREFIX
        + hashlib.sha1(key.encode(), usedforsecurity=False).hexdigest()[:12]
    )


class Prefetcher:
    def __init__(
        self,
        vk: Vonkctl,
        state: State,
        config: PrefetchConfig,
        rate: RateTracker,
        clock: Callable[[], float],
        on_failure: FailureHandler,
        on_done: DoneHandler = lambda _key: None,
    ) -> None:
        self.vk = vk
        self.state = state
        self.config = config
        self.rate = rate
        self.clock = clock
        self.on_failure = on_failure
        self.on_done = on_done
        self.read_executor = DaemonExecutor()
        # Set by the sweep: a client, protocol or transport problem is reported, never a recipe's failure.
        self.on_infra: Callable[[str, str], None] = lambda _source, _message: None
        self.on_ok: Callable[[str], None] = lambda _source: None
        # Set by the sweep: how many lanes are online now (None: unknown, all count).
        self.online_lanes: Callable[[], int | None] = lambda: None
        # Set by the sweep: the deployed Controller release a download starts on.
        self.release: Callable[[], str | None] = lambda: None
        self.pause_until = 0.0
        self.library_fresh_since = 0.0  # start of the newest complete library pass
        self.pressure_until = 0.0
        self.pin_error: str | None = None
        self.pin_failures = 0
        self.pin_retry_at = 0.0
        # Free assignments in the pin profile at its last read (None: not read yet).
        self.pin_room: int | None = None
        # (sets to protect, free pins) while new model downloads wait for pin capacity.
        self.pin_hold: tuple[int, int] | None = None
        self.last_plans: list[GroupPlan] = []

    # -- operations ---------------------------------------------------------

    def _poll(self) -> float:
        """Refresh our operations; returns the summed live throughput."""
        total_rate = 0.0
        now = self.clock()
        polling: list[tuple[str, dict[str, Any]]] = []
        for key, record in list(self.state.downloads.items()):
            if (
                record.get("state") == "external"
                or (
                    record.get("state") == DOWNLOAD_RETIRED
                    and not record.get("request_key")
                )
                or (
                    record.get("state") in TERMINAL
                    and record.get("state")
                    not in (LifecycleState.CANCELLED, LifecycleState.SUPERSEDED)
                )
            ):
                continue
            record.setdefault("started_at", now)
            if now < float(record.get("next_check", 0)):
                continue
            polling.append((key, record))
        # The records' progress reads are independent; each record's effects apply in order.
        reads = gather(
            {
                key: partial(
                    self.vk.run, "recipe", "progress", *self._progress_args(record)
                )
                for key, record in polling
            },
            self.read_executor,
        )
        for key, record in polling:
            reply = reads[key].result()
            if reply.is_not_found and record.get("operation_id"):
                # The accepted operation no longer exists: end that intent, ask again.
                self._end_intent(key, record, now, CONTROLLER_NOT_FOUND)
                continue
            if reply.is_not_found and not record.get("operation_id"):
                # No accepted operation yet: a canonical absence permits replaying the
                # same intent and request UUID (an accepted one ends above instead).
                if record.get("refusal"):
                    refusal = record["refusal"]
                    record.update(
                        state=LifecycleState.FAILED, rejection_verified_at=now
                    )
                    self._refused(key, record, Reply(reply.argv, 2, refusal, ""))
                    continue
                intent = record.get("requested_intent")
                action: list[str] | None = None
                if isinstance(intent, Mapping):
                    if (
                        intent.get("kind") == "selector"
                        and isinstance(intent.get("selector"), str)
                        and intent.get("force") is False
                    ):
                        action = ["download", intent["selector"]]
                    elif intent.get("kind") == "retry" and isinstance(
                        intent.get("operation_id"), str
                    ):
                        action = ["retry", intent["operation_id"]]
                if action is not None:
                    reply = self.vk.run(
                        "recipe",
                        *action,
                        "--yes",
                        "--detach",
                        "--request-key",
                        str(record["request_key"]),
                    )
                    if request_refused(reply):
                        record["refusal"] = reply.document
                        record["next_check"] = now + min(
                            self.config.retry_cooldown, 60.0
                        )
                        continue  # confirm canonical absence before settling rejection
            document = reply.document
            record["next_check"] = now + min(self.config.retry_cooldown, 60.0)
            watch = record.setdefault("watch", {})
            if not reply.ok or not isinstance(document, dict):
                # Unknown: keep the last truthful state, wait, and try again next tick.
                if (
                    progress_verdict(
                        None, watch, window=DOWNLOAD_STALL_SECONDS, now=now
                    )
                    is Progress.WAIT_EXPIRED
                ):
                    record["wait_deferral"] = wait_expiry(watch, now).model_dump(
                        mode="json"
                    )
                    self._retire(key, record, record["wait_deferral"]["code"])
                continue
            if not record.get("operation_id"):
                intent = record.get("requested_intent")
                accepted = document.get("request")
                if (
                    not isinstance(document.get("id"), str)
                    or document.get("request_id") != record.get("request_key")
                    or not isinstance(intent, Mapping)
                    or not isinstance(accepted, Mapping)
                    or accepted.get("kind") != intent.get("kind")
                    or (
                        intent.get("kind") == "selector"
                        and (
                            accepted.get("selector") != intent.get("selector")
                            or accepted.get("force", False) is not False
                        )
                    )
                    or (
                        intent.get("kind") == "retry"
                        and accepted.get("operation_id") != intent.get("operation_id")
                    )
                    or intent.get("kind") not in ("selector", "retry")
                ):
                    continue
                record["accepted_intent"] = dict(accepted)
                record.pop(
                    "refusal", None
                )  # exact acceptance outranks an earlier CLI error
                self.on_ok("download")
            if document.get("state") in (
                LifecycleState.CANCELLED,
                LifecycleState.SUPERSEDED,
            ) and (
                (
                    record.get("operation_id")
                    and document.get("id") != record["operation_id"]
                )
                or document.get("request_id") != record.get("request_key")
            ):
                record["state"] = LifecycleState.OBSERVING
                continue
            record["observed_at"] = now
            record["next_check"] = (
                now  # normal polling cadence; backoff is for unreadable replies
            )
            record.pop("reason", None)  # only a retire in this poll states one
            record["operation_id"] = document.get("id", record.get("operation_id"))
            observed_state = document.get("state")
            record["state"] = (
                observed_state if isinstance(observed_state, str) else "observing"
            )
            progress = document.get("progress") or {}
            record["bytes_done"] = progress.get("completed_bytes", 0)
            record["bytes_total"] = progress.get("total_bytes")
            signal = download_signal(document)
            window = dict(watch)  # the wait window before this observation
            moving = progress_verdict(
                signal,
                watch,
                window=DOWNLOAD_STALL_SECONDS,
                now=now,
            )
            speed = (
                progress.get("smoothed_bytes_per_second")
                or progress.get("bytes_per_second")
                or 0
            )
            record["bps"] = speed
            if (
                signal.wait is not None
                and signal.wait.reason in CONTROLLER_OWNED_WAITS
                and now > float(window.get("wait_deadline", now))
            ):
                # The Controller owns a NAS-space wait (its own window; eviction frees
                # the space): progress_verdict renewed ours. Keep the expired window as
                # evidence; it is no infrastructure problem and pauses no other work.
                record["wait_deferral"] = wait_expiry(window, now).model_dump(
                    mode="json"
                )
                self._note(key, record, "download still waits", signal.wait.reason)
            elif moving is Progress.WAIT_EXPIRED:
                record["wait_deferral"] = wait_expiry(watch, now).model_dump(
                    mode="json"
                )
                self._retire(key, record, record["wait_deferral"]["code"])
            elif record["state"] in WAITING:
                self._retire(
                    key, record, f"download.{record['state']}", state=record["state"]
                )
            elif active(record["state"]) and moving is Progress.STALLED:
                # The work's own progress was silent for a whole window: show it and keep
                # observing the original request (never cancelled, never replaced).
                self._retire(key, record, "download.stalled")
            elif active(record["state"]):
                total_rate += float(speed)
                if (
                    signal.wait is None
                    or signal.wait.reason not in CONTROLLER_OWNED_WAITS
                ):
                    record.pop("noted", None)  # it moves: a next wait is news again
            elif record["state"] == LifecycleState.FAILED:
                self._failed(key, record, document)
            elif record["state"] in (
                LifecycleState.CANCELLED,
                LifecycleState.SUPERSEDED,
            ):
                # An exact terminal receipt ends the current intent. Preserve its
                # identity for audit, but never reconnect a new intent to this key.
                record["terminal_receipt"] = dict(document)
                record["terminal_verified_at"] = now
                self._end_intent(key, record, now, str(record["state"]))
                if (cancelled := terminal_outcome(document)) is not None:
                    # An observed outcome (not a verdict): the sweep's bound on identical
                    # outcomes ends a repeat; the retry above stands until then.
                    record["failure"] = cancelled.signature
                    self.on_failure(
                        key,
                        cancelled,
                        str(document.get("id") or ""),
                        model_level=False,
                    )
            if record["state"] == LifecycleState.SUCCEEDED and not record.get(
                "done_at"
            ):
                record["done_at"] = self.clock()
                self._note_result(record, document)
                self.on_done(key)
        self.rate.add(total_rate)
        return total_rate

    def _clear_agreed(self, recipes: Mapping[str, Recipe]) -> None:
        """A fresh library pass reading a recipe cached ends any contradiction about it."""
        for key, record in self.state.downloads.items():
            recipe = recipes.get(key)
            if (
                recipe is not None
                and recipe.local == "cached"
                and record.get("state") == LifecycleState.SUCCEEDED
                and self.library_fresh_since > float(record.get("done_at", 0))
            ):
                record.pop("contradiction", None)
                record.pop("previous_result", None)

    @staticmethod
    def _note_result(record: dict[str, Any], document: Mapping[str, Any]) -> None:
        """Keep what a finished download produced, for the next re-request to compare."""
        if result := result_identity(document):
            record["result_id"] = result

    def _end_intent(
        self, key: str, record: dict[str, Any], now: float, reason: str
    ) -> None:
        """End an accepted request that is over (cancelled, superseded or gone).

        Its key is kept for audit, never reconnected; the next request is fresh
        (same attempt chain, new key) after a bounded backoff.
        """
        if request_key := record.pop("request_key", None):
            record["previous_request_key"] = request_key
        self._retire(key, record, reason)
        record["retry_at"] = now + min(
            self.config.retry_cooldown * 2 ** min(int(record.get("attempt", 1)) - 1, 5),
            PIN_RETRY_MAX_SECONDS,
        )
        self.state.event(f"download intent ended: {key}")
        self.state.save()

    def _note(self, key: str, record: dict[str, Any], what: str, reason: str) -> None:
        """Log a wait once, however often it is observed again."""
        if record.get("noted") != reason:
            record["noted"] = reason
            self.state.event(f"{what}: {key}: {reason}")

    def _retire(
        self,
        key: str,
        record: dict[str, Any],
        reason: str,
        state: str = LifecycleState.OBSERVING,
    ) -> None:
        if record.get("request_key"):
            # A read budget or waiting condition is not terminal proof. Preserve
            # the exact request and re-observe it without cancelling its effects.
            record.update(
                state=state,
                reason=reason,
                next_check=self.clock() + self.config.retry_cooldown,
            )
            self._note(key, record, "download observation deferred", reason)
            return
        record.update(
            state=DOWNLOAD_RETIRED,
            reason=reason,
            retry_at=self.clock() + self.config.retry_cooldown,
        )
        self.state.event(f"download released: {key}: {reason}")

    def _track_external(self, recipes: Mapping[str, Recipe], now: float) -> None:
        """Follow downloads someone else started until they land (a wait on their owner).

        The library lists models and recipes separately and a page at a time, so right
        after an external download finishes a stale model row can still say "missing".
        Remembering that we saw it in flight lets its landing count as done.
        """
        for key, recipe in recipes.items():
            record = self.state.downloads.get(key)
            if recipe.local == "preparing" and record is None:
                self.state.downloads[key] = {
                    "state": "external",
                    "started_at": now,
                    "accepted_content": AcceptedRequest(
                        request_key="", recipe=recipe
                    ).model_dump(mode="json"),
                }
            elif record is not None and record.get("state") == "external":
                if recipe.local == "cached":
                    accepted = AcceptedRequest.read(record)
                    if accepted is not None and execution_key(
                        content_identity(accepted.recipe)
                    ) == execution_key(content_identity(recipe)):
                        record.update(state=LifecycleState.SUCCEEDED, done_at=now)
                        self.on_done(key)
                    else:
                        del self.state.downloads[key]
                elif recipe.local in ("failed", "not_cached"):
                    del self.state.downloads[key]  # it did not land: ours to ask for

    @staticmethod
    def _progress_args(record: Mapping[str, Any]) -> list[str]:
        if record.get("operation_id"):
            return [str(record["operation_id"])]
        return ["--request-key", str(record["request_key"])]

    def _failed(
        self, key: str, record: dict[str, Any], document: Mapping[str, Any]
    ) -> None:
        failure = terminal_outcome(document)
        assert failure is not None  # only a FAILED receipt is routed here
        actions = [str(a) for a in failure.evidence.get("recovery_actions", [])]
        if "free_space" in actions or failure.klass == "capacity":
            self.pressure_until = self.clock() + self.config.pressure_pause
            self.state.event(f"NAS pressure on {key}: new model downloads paused")
        model_child = any(
            child.get("kind") == "model-cache"
            and child.get("state") == LifecycleState.FAILED
            for child in document.get("children", [])
            if isinstance(child, dict)
        )
        record["failure"] = failure.signature
        outcome = disposition(failure)
        if outcome is Disposition.WAIT:
            # NAS space, a network blip: wait and ask again, spending nothing.
            record["retry_at"] = self.clock() + self.config.retry_cooldown
            self.state.event(f"download waits: {key}: {failure.klass}")
            return
        if outcome is Disposition.OBSERVE:
            record["observe_failures"] = int(record.get("observe_failures", 0)) + 1
            record["retry_at"] = self.clock() + retry_delay(
                self.config.retry_cooldown, record["observe_failures"]
            )
            return
        record.pop("retry_at", None)
        self.on_failure(
            key,
            failure,
            str(document.get("id") or ""),
            model_level=model_child or failure.model_level,
        )

    def _refused(self, key: str, record: dict[str, Any], reply: Reply) -> None:
        document = reply.document
        failure = classify(
            "download",
            str(document.get("code") or "")
            if reply_disposition(reply) is Disposition.FAIL
            else RecoveryReason.REQUEST_REFUSED,
            str(document.get("detail") or reply.error_text),
            evidence={"request_key": record["request_key"], "refusal": document},
        )
        self.on_failure(key, failure, None, model_level=failure.model_level)

    def _request(self, recipe: Recipe, kind: str) -> None:
        if self.clock() < self.pause_until:
            return  # backing off after an infrastructure error
        record = self.state.downloads.get(recipe.key, {})
        attempt = int(record.get("attempt", 0)) + 1
        rerequests = int(record.get("rerequests", 0)) + (
            1 if record.get("state") == LifecycleState.SUCCEEDED else 0
        )
        key = request_key(
            "download", self.state.nonce, recipe.key, recipe.content_sha256, attempt
        )
        previous_result = (
            record.get("result_id")
            if record.get("state") == LifecycleState.SUCCEEDED
            else None
        )
        accepted = AcceptedRequest.read(record)
        same_content = accepted is not None and execution_key(
            content_identity(accepted.recipe)
        ) == execution_key(content_identity(recipe))
        retry_of = (
            record.get("operation_id")
            if record.get("state") == LifecycleState.FAILED and same_content
            else None
        )
        content = AcceptedRequest(request_key=key, recipe=recipe).model_dump(
            mode="json"
        )
        requested_intent = (
            {"kind": "retry", "operation_id": retry_of}
            if retry_of
            else {"kind": "selector", "selector": recipe.key, "force": False}
        )
        # Persist the next request before effects. An interrupted reply reconnects
        # this same UUID rather than losing it or creating a different attempt.
        self.state.downloads[recipe.key] = {
            "accepted_content": content,
            "request_key": key,
            "state": "observing",
            "kind": kind,
            "attempt": attempt,
            "observe_failures": int(record.get("observe_failures", 0)),
            "requested_intent": requested_intent,
            "retry_of_operation_id": retry_of,
            "started_at": self.clock(),
            "release": self.release(),
            "request_intent": {
                "recipe_key": recipe.key,
                "content_sha256": recipe.content_sha256,
                "revision_id": recipe.revision_id,
            },
        }
        entry = self.state.entry(recipe.key)
        retest = entry.get("retest")
        if isinstance(retest, Mapping):
            entry["download_retest_consumed_at"] = retest.get("at")
        self.state.save()
        action = ["retry", str(retry_of)] if retry_of else ["download", recipe.key]
        try:
            document = self.vk.call(
                "recipe",
                *action,
                "--yes",
                "--detach",
                "--request-key",
                key,
                tolerate=(1, 2),
            )
        except VonkctlError as error:
            if request_refused(error.reply):
                rejected = self.state.downloads[recipe.key]
                rejected["refusal"] = error.reply.document if error.reply else None
                # A deterministic error is not by itself absence of an accepted
                # parent. Poll the same UUID first; never replay this refusal.
                rejected["next_check"] = self.clock()
                return
            if reply_disposition(error.reply) is Disposition.WAIT:
                self.on_infra("download", str(error))
                return
            document = (
                error.reply.document
                if error.reply and isinstance(error.reply.document, dict)
                else {}
            )
            failure = classify(
                "download",
                error.code,
                str(document.get("detail", error)),
                evidence={
                    "request_key": key,
                    "reason": excerpt(document.get("detail") or error, 500),
                    "reply": excerpt(document, 1000),
                },
            )
            self.state.downloads[recipe.key] = {
                "accepted_content": content,
                "request_key": key,
                "state": "failed",
                "kind": kind,
                "attempt": attempt,
                "observe_failures": int(record.get("observe_failures", 0)),
                "failure": failure.signature,
                # The release the request started on (recorded with the persisted request).
                "release": self.state.downloads[recipe.key].get("release"),
                "request_intent": {
                    "recipe_key": recipe.key,
                    "content_sha256": recipe.content_sha256,
                    "revision_id": recipe.revision_id,
                },
            }
            outcome = disposition(failure)
            if outcome is Disposition.WAIT or (outcome is Disposition.OBSERVE):
                self.state.downloads[recipe.key]["retry_at"] = (
                    self.clock() + self.config.retry_cooldown
                )
                if outcome is Disposition.OBSERVE:
                    self.state.downloads[recipe.key]["observe_failures"] = (
                        int(record.get("observe_failures", 0)) + 1
                    )
            else:
                self.on_failure(
                    recipe.key, failure, None, model_level=failure.model_level
                )
            return
        self.on_ok("download")
        op_state = str(document.get("state", "queued"))
        self.state.downloads[recipe.key] = {
            "operation_id": document.get("id"),
            "accepted_content": content,
            "request_key": key,
            "state": op_state,
            "kind": kind,
            "attempt": attempt,
            "observe_failures": int(record.get("observe_failures", 0)),
            "rerequests": rerequests,
            **({"previous_result": previous_result} if previous_result else {}),
            "accepted_intent": document.get("request"),
            "retry_of_operation_id": retry_of,
            "request_intent": {
                "recipe_key": recipe.key,
                "content_sha256": recipe.content_sha256,
                "revision_id": recipe.revision_id,
            },
            "started_at": self.clock(),
            "release": self.state.downloads[recipe.key].get("release"),
        }
        self.state.event(f"download {kind}: {recipe.key}")

    # -- planning -----------------------------------------------------------

    def _in_flight(
        self, recipes: Mapping[str, Recipe], models: Mapping[str, Model]
    ) -> tuple[int, int]:
        now = self.clock()
        model_ops = image_ops = 0
        counted: set[str] = set()
        downloading: set[str] = set()
        for key, record in self.state.downloads.items():
            if record.get("state") != "external" and _open(record):
                counted.add(key)
                if record.get("kind") == "model":
                    model_ops += _holds_slot(record, now)
                    accepted = AcceptedRequest.read(record)
                    if accepted is not None:
                        downloading.update(accepted.recipe.model_digests)
                else:
                    image_ops += _holds_slot(record, now)
        for (
            key,
            recipe,
        ) in recipes.items():  # started by someone else: do not re-request, do count
            if (
                recipe.local == "preparing"
                and key not in counted
                and self.state.downloads.get(key, {}).get("state") != DOWNLOAD_RETIRED
            ):
                missing = {
                    d
                    for d in recipe.model_digests
                    if models.get(d, Model("", d, 0, "unknown")).local != "cached"
                }
                if missing:
                    # Preparing recipe views can share the same model download.
                    # Count new model work, not every recipe waiting for those bytes.
                    if missing - downloading:
                        model_ops += 1
                        downloading.update(missing)
                else:
                    image_ops += 1
        return model_ops, image_ops

    def plan_queue(
        self,
        pending: Sequence[Recipe],
        sizes: Mapping[str, int],
        present: set[str],
        boost: Boost,
    ) -> list[GroupPlan]:
        """Plan cached ready work without observing or changing preparation operations."""
        self.last_plans = plan_groups(pending, sizes, present, boost)
        return self.last_plans

    def tick(
        self,
        recipes: Mapping[str, Recipe],
        models: Mapping[str, Model],
        pending: Sequence[Recipe],
        sizes: Mapping[str, int],
        present: set[str],
        boost: Boost,
        cached: set[str] | None = None,
    ) -> dict[str, Any]:
        now = self.clock()
        live_rate = self._poll()
        self._clear_agreed(recipes)
        self._track_external(recipes, now)
        # Sets that landed in this poll are on the NAS before the library says so: they
        # are pinned (and count against the pin room) from this tick on.
        present = present | {
            digest
            for record in self.state.downloads.values()
            if record.get("state") == LifecycleState.SUCCEEDED
            and float(record.get("done_at", now - 1)) >= now
            and (accepted := AcceptedRequest.read(record)) is not None
            for digest in accepted.recipe.model_digests
        }
        plans = self.plan_queue(pending, sizes, present, boost)
        model_ops, image_ops = self._in_flight(recipes, models)
        by_key = {r.key: r for r in pending}
        lanes = self.online_lanes()

        def placeable(key: str) -> bool:
            """Testable on the lanes online now (a recipe under test already is)."""
            recipe = by_key.get(key)
            return recipe is None or lanes is None or recipe.node_count <= lanes

        # A new model set needs a pin of its own: when the profile has no room left,
        # starting one would leave a downloaded, untested set unprotected from eviction.
        # Every untested set wants its pin, also one waiting for offline lanes; the hold
        # lasts while a set the online lanes can test will drain the profile.
        pinning = self.config.pin_profile is not None and bool(self.config.pin_spark)
        room = PIN_PROFILE_MAX_ASSIGNMENTS if self.pin_room is None else self.pin_room
        desired = self.desired_pins(plans, by_key, present)
        wanted = len(desired)
        drainable = sum(placeable(k) for k in desired)
        held = None

        if cached is None:
            cached = {d for d, model in models.items() if model.local == "cached"}

        def needs_fetch(plan: Any) -> bool:
            # A recipe whose own assets are cached never fetches, whatever its models say.
            return bool(plan.digests - cached) and any(
                not assets_cached(by_key[k]) for k in plan.recipes if k in by_key
            )

        needs_model = [plan for plan in plans if needs_fetch(plan)]
        model_ready = [plan for plan in plans if not needs_fetch(plan)]
        window = self.config.group_window
        for plan in needs_model[:window] + model_ready[:window]:
            leads = [by_key[k] for k in plan.recipes if k in by_key]
            if needs_fetch(plan):
                # The model is not on the NAS yet: one lead recipe fetches it; siblings wait for it.
                if any(
                    self._active(r.key)
                    or (
                        r.local == "preparing"
                        and self.state.downloads.get(r.key, {}).get("state")
                        != DOWNLOAD_RETIRED
                    )
                    for r in leads
                ):
                    continue
                # A set only recipes needing more lanes than are online can use waits
                # for those lanes: it is downloaded when they return.
                lead = next(
                    (
                        r
                        for r in leads
                        if not assets_cached(r)
                        and placeable(r.key)
                        and self._can_request(r, now)
                    ),
                    None,
                )
                if (
                    lead is not None
                    and model_ops < self.config.max_model_downloads
                    and now >= self.pressure_until
                ):
                    if pinning and drainable and wanted >= room > 0:
                        held = (wanted, room)  # tests drain pins; then downloads go on
                        continue
                    self._request(lead, "model")
                    model_ops += 1
                    wanted += 1
                    drainable += 1  # the lead is placeable
                continue
            for recipe in leads:  # model cached: only the runtime image is missing
                if (
                    not assets_cached(recipe)
                    and (
                        recipe.local != "preparing"
                        or self.state.downloads.get(recipe.key, {}).get("state")
                        == DOWNLOAD_RETIRED
                    )
                    and image_ops < self.config.max_image_pulls
                    and self._can_request(recipe, now)
                ):
                    self._request(recipe, "image")
                    image_ops += 1
        if held is not None and self.pin_hold is None:
            self.state.event(
                f"new model downloads wait for pin capacity: {held[0]} sets to protect, {held[1]} pins"
            )
        self.pin_hold = held
        self._reconcile_pins(plans, by_key, present)
        return {
            "model_ops": model_ops,
            "image_ops": image_ops,
            "rate": self.rate.rate,
            "live_rate": live_rate,
            "pressure": now < self.pressure_until,
        }

    def _active(self, key: str) -> bool:
        record = self.state.downloads.get(key)
        return record is not None and _open(record)

    def _can_request(self, recipe: Recipe, now: float) -> bool:
        if self.state.status(recipe.key) in ("passed", "failed", "skipped"):
            return False
        record = self.state.downloads.get(recipe.key)
        if record is None:
            return True
        accepted = AcceptedRequest.read(record)
        if record.get("refusal"):
            # Proven rejection created no remote parent; a changed document may
            # re-plan immediately, but the unchanged intent is settled with proof.
            return (
                record.get("rejection_verified_at") is not None
                and accepted is not None
                and (
                    execution_key(content_identity(accepted.recipe))
                    != execution_key(content_identity(recipe))
                    # A refusal is the Controller's word on that release; a new
                    # release may answer differently. The new request records its
                    # own release, so an unchanged refusal settles again.
                    or (
                        (current := self.release()) is not None
                        and record.get("release") != current
                    )
                    or (
                        isinstance(
                            retest := self.state.entry(recipe.key).get("retest"),
                            Mapping,
                        )
                        and retest.get("reason") == RetestReason.OPERATOR
                        and retest.get("at")
                        != self.state.entry(recipe.key).get(
                            "download_retest_consumed_at"
                        )
                    )
                )
            )
        if _open(record):
            return False
        accepted = AcceptedRequest.read(record)
        if accepted is not None and execution_key(
            content_identity(accepted.recipe)
        ) != execution_key(content_identity(recipe)):
            # A new document needs a new selector request, never a retry of the old parent.
            if record.get("state") == LifecycleState.SUCCEEDED:
                return True
            if not record.get("request_key"):
                return True  # the old intent already ended
            if record.get("operation_id") and accepted.request_key:
                reply = self.vk.run(
                    "recipe", "progress", "--request-key", accepted.request_key
                )
                document = reply.document
                if (
                    reply.ok
                    and isinstance(document, Mapping)
                    and document.get("id") == record["operation_id"]
                    and document.get("request_id") == accepted.request_key
                    and document.get("recipe_content_sha256")
                    == accepted.recipe.content_sha256
                    and document.get("state") in TERMINAL
                ):
                    record["terminal_receipt"] = dict(document)
                    record["terminal_verified_at"] = now
                    return True
                if reply.is_not_found:
                    self._end_intent(recipe.key, record, now, CONTROLLER_NOT_FOUND)
                    return True  # the old request is gone; nothing left to supersede
            return False
        if record.get("state") == DOWNLOAD_RETIRED:
            if record.get("request_key"):
                return self._terminal_retest(recipe, record, now)
            return now >= float(record.get("retry_at", 0))
        if record.get("state") == LifecycleState.SUCCEEDED:
            # A finished download stands. Ask again only if a library read made *after*
            # it still says the cache is empty (evicted). Fresh evidence, not a count,
            # authorizes recovery; the cooldown bounds lagging-listing churn.
            done_at = float(record.get("done_at", now))
            fresh = self.library_fresh_since > done_at
            if not (recipe.local == "not_cached" and fresh and now - done_at > 600):
                return False
            result = record.get("result_id")
            if result and record.get("previous_result") == result:
                # The last request returned this very result and the library still
                # reads the cache as empty: asking again cannot change the answer.
                record["contradiction"] = {"at": now}
                return False
            return True
        if record.get("state") in (
            LifecycleState.FAILED,
            LifecycleState.CANCELLED,
            LifecycleState.SUPERSEDED,
        ) and record.get("operation_id"):
            # Accepted parents always need a fresh exact terminal receipt. An old
            # retry timer must never override an active or unreadable observation.
            return self._terminal_retest(recipe, record, now)
        return bool(record.get("retry_at")) and now >= float(record["retry_at"])

    def _terminal_retest(
        self, recipe: Recipe, record: dict[str, Any], now: float
    ) -> bool:
        """Every accepted-parent retry needs an observed terminal exact receipt."""
        entry = self.state.entry(recipe.key)
        retest = entry.get("retest")
        scheduled = (
            entry.get("status") == "pending"
            and isinstance(retest, Mapping)
            and retest.get("at") != entry.get("download_retest_consumed_at")
            and retest.get("reason")
            in (
                RetestReason.SCHEDULED,
                RetestReason.OWNER_CHANGED,
                RetestReason.RELEASE_CHANGED,
                RetestReason.OPERATOR,
            )
            and verdict_matches(entry, recipe)
        )
        # ``retry_at`` is set only where ``disposition`` allowed another request: a wait
        # (no budget) or the first observation of an uncertain outcome.
        bounded_retry = bool(record.get("retry_at")) and isinstance(
            record.get("request_intent"), Mapping
        )
        if (
            not (scheduled or bounded_retry)
            or record.get("state") not in (LifecycleState.FAILED, DOWNLOAD_RETIRED)
            or not record.get("operation_id")
            or not record.get("request_key")
            or now < float(record.get("retry_at", 0))
            or now < float(entry.get("finished_at", 0)) + self.config.retry_cooldown
            or now < float(entry.get("not_before", 0))
            or now < float(entry.get("defer_until", 0))
        ):
            return False
        intent = record.get("request_intent")
        if isinstance(intent, Mapping) and (
            intent.get("recipe_key") != recipe.key
            or intent.get("content_sha256") != recipe.content_sha256
        ):
            return False
        # A request lookup binds the saved UUID to its actual terminal receipt.
        # Permission errors, client timeouts and active states cannot authorize a
        # replacement request; only a canonical absence ends the intent (new key).
        reply = self.vk.run(
            "recipe", "progress", "--request-key", str(record["request_key"])
        )
        if reply.is_not_found:
            self._end_intent(recipe.key, record, now, CONTROLLER_NOT_FOUND)
            return False
        document = reply.document
        if (
            not reply.ok
            or not isinstance(document, Mapping)
            or document.get("id") != record["operation_id"]
            or document.get("request_id") != record["request_key"]
            or document.get("recipe_content_sha256") != recipe.content_sha256
            or receipt_failure(document) is None
            or not isinstance(document.get("request"), Mapping)
            or document.get("state") != LifecycleState.FAILED
        ):
            return False
        original_intent = record.get("accepted_intent")
        observed_intent = document["request"]
        # Only the saved exact intent can authorize a retry; load adoption has
        # already normalized old selector records without consulting the catalog.
        if (
            not isinstance(original_intent, Mapping)
            or observed_intent != original_intent
        ):
            return False
        record["terminal_receipt"] = dict(document)
        record["terminal_verified_at"] = now
        record["state"] = "failed"
        return True

    # -- pins ---------------------------------------------------------------

    def _live_assignments(self, number: int) -> list[str] | None:
        """The assignment names the Controller really holds in the pin profile, or None if unreadable.

        The sweep's own bookkeeping can drift from the profile (a timed-out add the Controller
        still applied, a lost state file, an assignment someone else added), and the contract
        limit applies to the real document, so every pin decision counts on this.
        """
        reply = self.vk.run("profile", "export", profile=number)
        if reply.is_not_found:
            # Canonical absence permits rebuilding only our never-loaded pins.
            # A transport/auth failure cannot authorize replacement of a profile.
            try:
                self.vk.call(
                    "profile",
                    "configure",
                    "--name",
                    "Hardware sweep pins (never loaded)",
                    "--label",
                    "=".join(SWEEP_LABEL),
                    "--yes",
                    profile=number,
                )
            except VonkctlError as error:
                self.pin_error = str(error)[:200]
                return None
            reply = self.vk.run("profile", "export", profile=number)
        document = reply.document if reply.ok else None
        if not isinstance(document, dict) or not isinstance(
            document.get("assignments"), list
        ):
            self.pin_error = (
                reply.error_text if not reply.ok else "invalid pin assignments"
            )
            return None
        return [
            str(item.get("assignment_name") or "")
            for item in document.get("assignments", [])
            if isinstance(item, dict)
        ]

    def release_pins(self) -> None:
        """Nothing is left to protect: empty the pin profile."""
        number = self.config.pin_profile
        if number is None or self.clock() < self.pin_retry_at:
            return
        live = self._live_assignments(number)
        if live is None:
            self._pin_failed()
            return
        for alias in [n for n in live if n.startswith(PIN_ALIAS_PREFIX)]:
            try:
                self.vk.call("profile", "remove", alias, "--yes", profile=number)
            except VonkctlError:
                self._pin_failed()
                return
        self.state.data["pins"] = []
        self.pin_failures = 0
        self.pin_error = None
        self.pin_retry_at = 0.0

    def _pin_failed(self) -> None:
        """Back off (never give up for good): the next attempt is later, the sweep carries on."""
        self.pin_failures += 1
        delay = min(
            self.config.retry_cooldown * 2 ** min(self.pin_failures - 1, 5),
            PIN_RETRY_MAX_SECONDS,
        )
        self.pin_retry_at = self.clock() + delay
        self.state.event(
            f"pin observation deferred: {self.pin_error}; next check at {self.pin_retry_at}"
        )

    def desired_pins(
        self,
        plans: Sequence[Any],
        by_key: Mapping[str, Recipe],
        present: set[str],
    ) -> list[str]:
        """One pin per model set that is on (or heading to) the NAS and not yet tested."""
        wanted = list(
            self.state.slots
        )  # a recipe under test already protects its models
        covered = {
            frozenset(slot.get("digests", ())) for slot in self.state.slots.values()
        }
        for plan in plans:
            if (
                plan.digests - present
                and not any(self._active(k) for k in plan.recipes)
                and not any(
                    assets_cached(by_key[k]) for k in plan.recipes if k in by_key
                )
            ):
                continue  # not downloaded, not requested: nothing to protect
            # The model is what needs protecting: one recipe per model set, plus any recipe
            # that needs a different combination of models.
            members = [k for k in plan.recipes if k in by_key]
            wanted += [
                k
                for i, k in enumerate(members)
                if (i == 0 and plan.digests not in covered)
                or by_key[k].model_set != plan.digests
            ]
        return wanted  # nearest in the queue first; the reconcile caps it to the room

    def _reconcile_pins(
        self,
        plans: Sequence[Any],
        by_key: Mapping[str, Recipe],
        present: set[str],
    ) -> None:
        number = self.config.pin_profile
        if (
            number is None
            or self.clock() < self.pin_retry_at
            or not self.config.pin_spark
        ):
            return
        live = self._live_assignments(number)
        if live is None:
            self._pin_failed()
            return
        # Everything that is not one of our pins counts against the limit and is never removed.
        foreign = [n for n in live if not n.startswith(PIN_ALIAS_PREFIX)]
        cap = max(PIN_PROFILE_MAX_ASSIGNMENTS - len(foreign), 0)
        self.pin_room = cap
        wanted = self.desired_pins(plans, by_key, present)[:cap]
        wanted_aliases = {pin_alias(k): k for k in wanted}
        held = [n for n in live if n.startswith(PIN_ALIAS_PREFIX)]
        budget = self.config.pins_per_tick
        try:
            stale = [n for n in held if n not in wanted_aliases]
            # Over the limit (or at it): removals come first and are not rationed by the budget.
            overflow = len(live) - PIN_PROFILE_MAX_ASSIGNMENTS
            for alias in stale[: max(budget, overflow, 0)]:
                self.vk.call("profile", "remove", alias, "--yes", profile=number)
                held.remove(alias)
                live.remove(alias)
                budget -= 1
            for key in [k for k in wanted if pin_alias(k) not in held][
                : max(budget, 0)
            ]:
                if len(live) + 1 > PIN_PROFILE_MAX_ASSIGNMENTS:
                    break  # the document would break the contract: never submit it
                self.vk.call(
                    "profile",
                    "add",
                    key,
                    "--spark",
                    self.config.pin_spark,
                    "--as",
                    pin_alias(key),
                    "--state",
                    "installed",
                    "--yes",
                    profile=number,
                )
                held.append(pin_alias(key))
                live.append(pin_alias(key))
            self.pin_failures = 0
            self.pin_retry_at = 0.0
            self.pin_error = None
        except VonkctlError as error:
            self.pin_error = str(error)[:200]
            self._pin_failed()
            self.state.event(
                f"pin profile {number} could not be updated: {self.pin_error}"
            )
        current = [k for k in wanted if pin_alias(k) in held]
        self.state.data["pins"] = current

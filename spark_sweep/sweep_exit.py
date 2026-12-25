"""Interrupting, finishing and leaving the fleet (methods of ``Sweep``)."""

from __future__ import annotations

import itertools
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from . import cleanup, verdict
from .catalog import (
    dig,
)
from .finalization import FinalAction, Finalization
from .lifecycle import TERMINAL as SETTLED
from .lifecycle import (
    LifecycleState,
)
from .report import write_status
from .stop import StopEvent, StopMode, pause_event, stop_after
from .vonkctl import VonkctlError, request_key

if TYPE_CHECKING:
    from .run import Sweep


class SweepExit:
    # ---------------------------------------------------------- end of a run

    def observe_stop(self: Sweep) -> None:  # pyright: ignore[reportGeneralTypeIssues]
        """Read the pause file: the durable input of ``StopMode.DRAIN`` (see ``stop``).

        An owner window ignores it: the owner starts a window while the file keeps the
        unattended sweep idle.
        """
        if self.cfg.window is not None:
            return
        before = self.stop_mode
        self.stop_mode = stop_after(before, pause_event(self.cfg.state_dir))
        if self.stop_mode is not before:
            self.state.event(f"stop mode {before} -> {self.stop_mode}")

    def drained(self: Sweep) -> bool:  # pyright: ignore[reportGeneralTypeIssues]
        """Draining and no lane or cleanup is left: nothing in flight, so the run may leave."""
        return (
            self.stop_mode is StopMode.DRAIN
            and self.catalog_loaded
            and not self.state.slots
            and not self._cleanup_nodes()
        )

    def leave_for_newer_source(self: Sweep) -> bool:  # pyright: ignore[reportGeneralTypeIssues]
        """``--exit-when-source-behind``: leave for a newer source, at a pass boundary.

        True (the mode is then ``REFETCH``) when the last complete library pass served
        selected recipes this source does not author, or served other content while the
        sweep waits for the catalog (``unserved_keys``), the library commit is known and
        is not this source's commit, and this state has not already left once for that
        library commit. That last rule keeps a catalog that really is behind, or a recipe
        the library serves but main no longer authors, from restarting the sweep forever:
        after one refetch the recipe waits or is skipped, as without the option. The
        library commit is saved before the mode changes; a failed save changes nothing
        and the next pass decides again.
        """
        if self.stop_mode is StopMode.REFETCH:
            return True  # ``smoke_behind_source`` already decided
        commit = self.library_commit
        if (
            not self.cfg.exit_when_source_behind
            or self.cfg.window is not None
            or not (self.source_missing_keys or self.unserved_keys)
            # A page of a pass in progress already carries the new commit while both
            # sets are still the last complete pass's: decide once it completes.
            or self.recipe_list.in_pass
            or not commit
            or commit == self.cfg.source_commit
            or self.state.data["source_refetch"] == commit
        ):
            return False
        return self._refetch(commit)

    def smoke_behind_source(self: Sweep, commit: str | None) -> bool:  # pyright: ignore[reportGeneralTypeIssues]
        """True when a failed smoke is not a verdict: its cases come from a source older than ``commit``.

        ``commit`` is the library commit the Controller served the recipe at. The smoke
        cases are read from this sweep's own source, so an older source can send a case
        the recipe no longer declares (an image case to a text-only server) and fail it
        falsely. The failure is then not recorded: the sweep leaves exactly as for a
        missing recipe (``leave_for_newer_source``) and the next process, on the newer
        source, re-smokes the run. Only a failure leaves, so a passing smoke never
        restarts the sweep. Once per library commit; without ``--exit-when-source-behind``
        or in a window the failure counts as before.
        """
        if self.stop_mode is StopMode.REFETCH:
            return True  # another lane of this tick already decided: record nothing
        if (
            not commit
            or not self.cfg.exit_when_source_behind
            or self.cfg.window is not None
            or commit == self.cfg.source_commit
            or self.state.data["source_refetch"] == commit
            or stop_after(self.stop_mode, StopEvent.SOURCE_BEHIND)
            is not StopMode.REFETCH  # a drain finishes and records as before
        ):
            return False
        # A failed save records nothing too: the slot stays, and the next pass re-smokes it.
        self._refetch(commit)
        return True

    def _refetch(self: Sweep, commit: str) -> bool:  # pyright: ignore[reportGeneralTypeIssues]
        """Save ``commit`` as left-for, then move the stop mode to ``REFETCH``."""
        if stop_after(self.stop_mode, StopEvent.SOURCE_BEHIND) is not StopMode.REFETCH:
            return False  # a drain finishes and leaves instead
        before = self.state.data["source_refetch"]
        self.state.data["source_refetch"] = commit
        try:
            self.state.save()
        except OSError as error:
            self.state.data["source_refetch"] = before  # the next pass decides again
            self.note_infra("state-save", f"{type(error).__name__}: {error}")
            return False
        self.state.event(
            f"source {self.cfg.source_commit[:12]} differs from library {commit[:12]}: "
            "leaving for a newer source (exit 75); the next process adopts the work"
        )
        self.stop_mode = stop_after(self.stop_mode, StopEvent.SOURCE_BEHIND)
        return True

    def detach(self: Sweep) -> None:  # pyright: ignore[reportGeneralTypeIssues]
        """SIGTERM: go. Loads and runs stay on the Controller; the next process adopts them.

        The state file stays as the last deliberate save left it, exactly as after a crash:
        a mid-pass snapshot could hold half a step. No cancel, no requeue, no restore of
        the owner profile and no final evidence flush (the publisher sends whatever a run
        left at the next start). Only the status page learns the mode.
        """
        self.executor.shutdown(wait=False, cancel_futures=True)
        for running in self.probes.values():
            running.stop.set()  # a quick probe in flight never holds the exit
        try:
            write_status(self)
        except Exception as error:  # noqa: BLE001 - a status page never holds a stop
            print(
                f"sweep: final status not written ({type(error).__name__})", flush=True
            )

    def interrupt(self: Sweep) -> None:  # pyright: ignore[reportGeneralTypeIssues]
        """Ctrl-C: cancel the lane's current load and give its recipes back to the queue."""
        self.stop_mode = stop_after(self.stop_mode, StopEvent.SIGINT)
        for load in list(self.state.data["loads"].values()):
            self._cancel_load(load, force=True)
        for key in list(self.state.slots):
            self.futures.pop(key, None)
        self.state.event("interrupted: lane loads cancelled, recipes requeued")
        self.preempt("sweep interrupted")
        self.cleanup_finished()

    def _cancel_load(
        self: Sweep,  # pyright: ignore[reportGeneralTypeIssues]
        load: Mapping[str, Any],
        *,
        force: bool = False,
    ) -> None:
        if not force and self._adopted_slots_live(load):
            return  # root cancellation also owns adopted effects, so preserve their observer
        if not force and self._ridden_by_live_lane(
            load.get("app_id"), load.get("request_key")
        ):
            return
        if load.get("app_id"):
            self._hold_lanes(load)
            self.vk.run(
                "profile",
                "cancel",
                load["app_id"],
                "--yes",
                "--detach",
                profile=self.cfg.sweep_profile,
            )

    def finish(self: Sweep, *, interrupted: bool = False) -> None:  # pyright: ignore[reportGeneralTypeIssues]
        self.executor.shutdown(wait=False, cancel_futures=True)
        if not interrupted:
            self.cleanup_finished()
            if not any(self._open(k) for k in self.recipes):
                self.prefetcher.release_pins()
        self._leave_fleet()
        write_status(self, final=True)
        self.state.save()

    def _own_key(self: Sweep, kind: str, profile: int) -> str:  # pyright: ignore[reportGeneralTypeIssues]
        """A request key never used before: nonce, load kind, profile and a persisted sequence number.

        The Controller answers a repeated request key with the application it already
        made. For a clearing, stop or restore load that would be an old, finished
        application and nothing would change, so every attempt gets a key of its own.
        """
        seq = int(self.state.data["own_seq"]) + 1
        self.state.data["own_seq"] = seq
        return request_key(kind, self.state.nonce, profile, seq)

    def _submit_reviewed_load(
        self: Sweep,  # pyright: ignore[reportGeneralTypeIssues]
        profile: int,
        kind: str,
        *,
        owner: bool = False,
        key: str | None = None,
    ) -> Any:
        """Persist reviewed stop intent, including an empty scope, before effects."""
        if profile == self.cfg.sweep_profile:
            pruned = self._prune_profile()
            if pruned.waiting_on is not None:
                raise RuntimeError(pruned.waiting_on)
        review = self.vk.call(
            "profile",
            "load",
            "--review",
            profile=profile,
            allow_owner_write=owner,
        )
        if review.get("allowed") is not True:
            raise RuntimeError(f"the {kind} load has no allowed canonical review")
        key = key or self._own_key(kind, profile)
        if kind == FinalAction.STOP:
            runs = dig(review, "effects", "runs")
            adopted = self._adopted_cleanup_requests(review)
            if not isinstance(runs, list) or adopted is None:
                raise RuntimeError("final stop review cannot bind pending cleanup")
            self.state.data["cleanup_loads"][key] = {
                "request_key": key,
                "app_id": None,
                "reviewed_stops": sorted(
                    cleanup.stop_signature(row)
                    for row in runs
                    if isinstance(row, Mapping) and row.get("action") == "stop"
                ),
                "adopted_cleanup_requests": adopted,
            }
            self.state.save()
        return self._submit_load(profile, key, kind, owner=owner)

    def _submit_load(
        self: Sweep,  # pyright: ignore[reportGeneralTypeIssues]
        profile: int,
        key: str,
        kind: str,
        *,
        owner: bool = False,
    ) -> Any:
        """Submit a load the sweep itself decided on.

        Its request key is written to the state *before* the call, and the application id
        after it, so the owner guard can tell it from an owner's load, in this process and
        in the next one (a restore of the owner's profile is otherwise an "owner load").
        """
        own: list[dict[str, Any]] = self.state.data["own_loads"]
        record = next((item for item in own if item["request_key"] == key), None)
        if record is None:
            record = {
                "request_key": key,
                "kind": kind,
                "profile": profile,
                "at": self.clock.now(),
            }
            own.append(record)
            protected = set(self.state.data["loads"]) | set(
                self.state.data["cleanup_loads"]
            )
            inactive = [item for item in own if item["request_key"] not in protected]
            keep = {item["request_key"] for item in inactive[-200:]} | protected
            own[:] = [item for item in own if item["request_key"] in keep]
        if kind in ("takeover", "stop"):
            self.state.data["cleanup_loads"].setdefault(
                key, {"request_key": key, "app_id": record.get("application_id")}
            )
        self.state.save()
        document = self.vk.call(
            "profile",
            "load",
            "--yes",
            "--detach",
            "--request-key",
            key,
            profile=profile,
            allow_owner_write=owner,
        )
        if document.get("request_key") != key:
            raise RuntimeError(
                "profile acceptance does not match the owned request; observing original request"
            )
        if isinstance(document.get("id"), str):
            record["application_id"] = document["id"]
            if kind in ("takeover", "stop"):
                self.state.data["cleanup_loads"][key]["app_id"] = document["id"]
            self.state.save()
        return document

    def _leave_fleet(self: Sweep) -> None:  # pyright: ignore[reportGeneralTypeIssues]
        """Keep owning stop/restore until its exact terminal receipt confirms it.

        Unknown acceptance always observes the persisted request first. Only a
        canonical absence permits replay; a proven terminal failure re-reviews
        with a new request. A newer owner load supersedes the sweep's end intent.
        """
        number = self.cfg.restore_owner
        if not self.state.data.get("dirty"):
            return
        if number is None and not self.cfg.stop_at_end:
            return
        action = FinalAction.RESTORE if number is not None else FinalAction.STOP
        profile = number if number is not None else self.cfg.sweep_profile
        saved = self.state.data.get("finalization")
        final = (
            Finalization.model_validate(saved)
            if saved
            else Finalization(
                action=action,
                profile=profile,
                request_key=self._own_key(action, profile),
                since=self.clock.now(),
            )
        )
        for _ in itertools.count():
            now = self.clock.now()
            if now < final.next_check:
                write_status(self)
                self.clock.sleep(min(self.cfg.poll_seconds, final.next_check - now))
                continue
            final.attempts += 1
            final.next_check = now + verdict.retry_delay(
                self.cfg.retry_delay, final.attempts
            )
            self.state.data["finalization"] = final.model_dump(mode="json")
            self.state.save()
            write_status(self)
            try:
                owner_status = self.guard.check(now)
                if owner_status.new_activity:
                    self.state.event(
                        "final fleet intent superseded by a newer owner load"
                    )
                    self.state.data["dirty"] = False
                    break
                own = next(
                    (
                        item
                        for item in self.state.data["own_loads"]
                        if item["request_key"] == final.request_key
                    ),
                    None,
                )
                if own is not None:
                    reply = self.vk.run(
                        "profile",
                        "progress",
                        "--request-key",
                        final.request_key,
                        profile=final.profile,
                    )
                    document = reply.document
                    if reply.ok and isinstance(document, Mapping):
                        if (
                            document.get("request_key") != final.request_key
                            or not isinstance(document.get("id"), str)
                            or (
                                own.get("application_id")
                                and document.get("id") != own["application_id"]
                            )
                        ):
                            raise RuntimeError(
                                "final receipt does not match the owned request/application"
                            )
                        if document.get("state") == LifecycleState.SUCCEEDED:
                            # A new invocation may request a different final state. Finish
                            # observing the old accepted effect before applying the new one.
                            if final.action != action or final.profile != profile:
                                final = Finalization(
                                    action=action,
                                    profile=profile,
                                    request_key=self._own_key(action, profile),
                                    since=now,
                                )
                                continue
                            self.state.data["dirty"] = False
                            self.state.event(
                                f"confirmed final {final.action} profile {final.profile}"
                            )
                            break
                        if document.get("state") in SETTLED:
                            final.request_key = self._own_key(
                                final.action, final.profile
                            )
                            raise RuntimeError(
                                "final load ended without confirming the requested state; re-reviewing"
                            )
                        continue
                    if not reply.is_not_found or own.get("application_id"):
                        raise RuntimeError(
                            "final receipt unavailable; observing the same request"
                        )
                    # Canonical absence proves this unaccepted cleanup intent has
                    # no remote effects to adopt into its own fresh review.
                    self.state.data["cleanup_loads"].pop(final.request_key, None)
                if owner_status.paused:
                    raise RuntimeError(owner_status.reason)
                self.cleanup_finished()
                self._submit_reviewed_load(
                    final.profile,
                    final.action,
                    owner=final.action is FinalAction.RESTORE,
                    key=final.request_key,
                )
            except (VonkctlError, RuntimeError, OSError) as error:
                self.state.event(
                    f"final fleet reconciliation pending: {str(error)[:150]}"
                )
                self.note_infra("finalization", str(error))
            self.state.data["finalization"] = final.model_dump(mode="json")
            write_status(self)
            self.state.save()
        self.state.data.pop("finalization", None)
        self.clear_infra("finalization")
        self.state.save()

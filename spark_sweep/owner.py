"""Owner safety: the sweep never writes the owner's profiles and never fights a load of theirs.

The guard watches the latest application of each owner profile. While one is
queued or running, the sweep submits nothing. A load that starts *after* the
sweep began is also a preemption (it replaces whatever the Sparks run), so the
sweep requeues its in-flight tests without blaming the recipes, and stays out
of the way for a hold period after the owner's load completes.

The sweep's own loads (its restores of an owner profile) are recognised by id or
request key, and so are the Controller's continuations of them: an application
whose ``retry_of_application_id`` lineage reaches an own application is the same
decision, and is recorded as ours so the next process knows it too.
"""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass
from typing import Any

from pydantic import ValidationError

from . import verdict
from .fanout import Outcome
from .lifecycle import ACTIVE
from .removal_contract import ProfileList
from .state import State
from .sweep_contract import (
    InfrastructureIncident,
    SweepWait,
    SweepWaitReason,
)
from .vonkctl import OWNER_PROFILES, Vonkctl, VonkctlError

OWNER_OBSERVATION_SECONDS = 120.0
#: The bound the sweep gives the platform: parallel reads on a loaded laptop take seconds each.
OWNER_READ_SECONDS = 30.0

LINEAGE_HOPS = 16  # how far back a continuation chain is followed to an own load


def _incident_source(number: int | str) -> str:
    return f"owner-profile-{number}" if isinstance(number, int) else "owner-profiles"


@dataclass(frozen=True)
class OwnerStatus:
    paused: bool = False
    reason: str = ""
    new_activity: bool = False


class OwnerGuard:
    def __init__(
        self,
        vk: Vonkctl,
        state: State,
        hold_seconds: float,
        profiles: Collection[int] | None = None,
    ) -> None:
        self.vk = vk
        self.state = state
        self.hold_seconds = hold_seconds
        # None: the owner profiles are whatever ``profile list`` shows inside the owner range.
        self.discovers = profiles is None
        self.profiles = sorted(profiles or ())
        self.listing_error: VonkctlError | None = None
        self.reads: dict[int, Outcome] = {}
        self.listed: set[int] | None = None  # the numbers of the last successful list

    def refresh_listing(self) -> None:
        """One ``profile list`` per pass: the owner profiles that exist (1 + K reads, not one per number).

        The Controller lists by number ascending, 128 per page, so the first page always
        holds every number of the owner range. An unreadable list keeps the last known set.
        """
        if not self.discovers:
            return
        try:
            reply = self.vk.run(
                "profile",
                "list",
                timeout=min(self.vk.timeout, OWNER_READ_SECONDS),
            )
            if not reply.ok:
                raise VonkctlError(
                    reply.argv,
                    reply,
                    f"owner profile list is unreadable: {reply.error_text}",
                )
            listed = ProfileList.model_validate(reply.document)
        except (VonkctlError, ValidationError) as error:
            self.listing_error = (
                error
                if isinstance(error, VonkctlError)
                else VonkctlError(
                    ("profile", "list"), None, f"owner profile list is invalid: {error}"
                )
            )
            return
        self.listing_error = None
        numbers = {p.number for p in listed.profiles if p.number in OWNER_PROFILES}
        if self.listed is not None:
            baseline = self.state.data["owner"]["baseline"]
            for number in numbers - self.listed:
                # Created since the last list: any application it has is new ("none yet").
                baseline.setdefault(str(number), {"id": "", "state": ""})
        self.listed = numbers
        self.profiles = sorted(numbers)

    def read_latest(self, number: int) -> tuple[str, str, str, str] | None:
        reply = self.vk.run(
            "profile",
            "progress",
            profile=number,
            timeout=min(self.vk.timeout, OWNER_READ_SECONDS),
        )
        document = reply.document
        if (
            reply.ok
            and isinstance(document, dict)
            and isinstance(document.get("id"), str)
        ):
            return (
                document["id"],
                str(document.get("state", "")),
                str(document.get("request_key", "")),
                _retry_of(document),
            )
        if reply.is_not_found:
            return None
        raise VonkctlError(
            reply.argv, reply, f"owner application is unreadable: {reply.error_text}"
        )

    def _own(self, app_id: str, request: str) -> dict[str, Any] | None:
        return next(
            (
                item
                for item in self.state.data["own_loads"]
                if item.get("application_id") == app_id
                or (request and item["request_key"] == request)
            ),
            None,
        )

    def _is_ours(
        self, number: int, app_id: str, request: str, retry_of: str, now: float
    ) -> bool:
        if self._own(app_id, request) is not None:
            return True
        # A Controller continuation (new id, new request key) of an own load is ours too.
        ancestor, seen = retry_of, {app_id}
        for _ in range(LINEAGE_HOPS):
            if not ancestor or ancestor in seen:
                return False
            seen.add(ancestor)
            origin = self._own(ancestor, "")
            if origin is None:
                reply = self.vk.run(
                    "profile", "progress", "--load", ancestor, profile=number
                )
                document = reply.document
                if not reply.ok or not isinstance(document, dict):
                    return False  # an unreadable lineage is not proof: the guard holds
                origin = self._own(ancestor, str(document.get("request_key", "")))
                if origin is None:
                    ancestor = _retry_of(document)
                    continue
            self.state.data["own_loads"].append(
                {
                    "request_key": request or origin["request_key"],
                    "application_id": app_id,
                    "kind": origin.get("kind", ""),
                    "profile": number,
                    "at": now,
                    "continuation_of": ancestor,
                }
            )
            return True
        return False

    def _unreadable(
        self, number: int | str, error: VonkctlError, now: float
    ) -> str | None:
        """Courtesy protection expires per profile; keep observing after fail-open."""
        watch = (
            self.state.data["owner"]
            .setdefault("unreadable", {})
            .setdefault(str(number), {})
        )
        detail = (
            f"profile {number} ownership is unreadable: {str(error)[:160]}"
            if isinstance(number, int)
            else f"owner profile list is unreadable: {str(error)[:160]}"
        )
        progress = verdict.bounded_wait(
            SweepWait(reason=SweepWaitReason.OBSERVATION, detail=detail),
            watch,
            window=OWNER_OBSERVATION_SECONDS,
            now=now,
        )
        message = f"{detail}; waiting until {watch['wait_deadline']}"
        if progress is verdict.Progress.WAIT_EXPIRED:
            expiry = verdict.wait_expiry(watch, now)
            message = (
                f"{expiry.code}: {detail}; proceeding without observed owner activity; "
                "still observing"
            )
            if "expiry" not in watch:
                watch["expiry"] = expiry.model_dump(mode="json")
                self.state.event(message)
        source = _incident_source(number)
        incident = InfrastructureIncident.model_validate(
            self.state.data["infra"].get(source) or {"since": watch["wait_started_at"]}
        )
        incident.count += 1
        incident.message = message
        incident.until = now
        self.state.data["infra"][source] = incident.model_dump(exclude_none=True)
        if incident.count == 1:
            self.state.event(message)
        return message if progress is verdict.Progress.WAITING else None

    def _readable(self, number: int | str) -> None:
        self.state.data["owner"].setdefault("unreadable", {}).pop(str(number), None)
        if self.state.data["infra"].pop(_incident_source(number), None) is not None:
            what = (
                f"profile {number}" if isinstance(number, int) else "owner profile list"
            )
            self.state.event(f"{what} ownership is readable again")

    def _latest_of(self, number: int) -> tuple[str, str, str, str] | None:
        outcome = self.reads.pop(number, None)
        return outcome.result() if outcome is not None else self.read_latest(number)

    def check(self, now: float) -> OwnerStatus:
        """Reads ``self.reads`` (this pass's concurrent ``read_latest`` outcomes) first."""
        owner = self.state.data["owner"]
        baseline: dict[str, dict[str, str]] = owner["baseline"]
        paused: list[str] = []
        new_activity = False
        if self.listing_error is not None:
            reason = self._unreadable("list", self.listing_error, now)
            if reason is not None:
                paused.append(reason)
        else:
            self._readable("list")
        for number in self.profiles:
            try:
                latest = self._latest_of(number)
            except VonkctlError as error:
                reason = self._unreadable(number, error, now)
                if reason is not None:
                    paused.append(reason)
                continue
            self._readable(number)
            known = baseline.get(str(number))
            if latest is None:
                baseline.setdefault(
                    str(number), {"id": "", "state": ""}
                )  # none yet: any later one is new
                continue
            app_id, app_state, request, retry_of = latest
            if self._is_ours(number, app_id, request, retry_of, now):
                # The sweep's own load (a restore of the owner's profile, a clearing load): not an
                # owner's. While it runs we wait for it; afterwards no hold, no preemption.
                if app_state in ACTIVE:
                    paused.append(
                        f"profile {number} application {app_id} is loading (our own load)"
                    )
                baseline[str(number)] = {"id": app_id, "state": app_state}
                continue
            changed = known is not None and known["id"] != app_id
            if app_state in ACTIVE:
                paused.append(f"profile {number} application {app_id} is loading")
                if changed:
                    new_activity = True
            elif known is not None and (changed or known["state"] in ACTIVE):
                # An owner application that appeared or settled while we ran.
                owner["hold_until"] = max(
                    float(owner["hold_until"]), now + self.hold_seconds
                )
                new_activity = new_activity or changed
            baseline[str(number)] = {"id": app_id, "state": app_state}
        if not paused and now < float(owner["hold_until"]):
            paused.append(f"holding after an owner load until {owner['hold_until']}")
        return OwnerStatus(bool(paused), "; ".join(paused), new_activity)


def _retry_of(document: dict[str, Any]) -> str:
    value = document.get("retry_of_application_id")
    return value if isinstance(value, str) else ""

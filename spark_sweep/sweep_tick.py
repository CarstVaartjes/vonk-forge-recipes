"""The tick: what is pending, waiting, paused and stalled (methods of ``Sweep``)."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from functools import partial
from typing import TYPE_CHECKING, Any

from vonk_forge_contracts import (
    QualificationStatus,
    QualificationStatusView,
)

from . import policy
from .catalog import (
    Recipe,
    fetch_fleet,
)
from .fanout import Outcome, gather
from .identity import (
    AcceptedRequest,
)
from .lifecycle import (
    OPEN,
    LifecycleState,
    RecipeStatus,
    RetestReason,
)
from .qualification import (
    scheduling_priority,
)
from .receipt import CANCELLED_FAILURE
from .report import write_status
from .sweep_support import (
    RETEST_SECONDS,
    WAIT_EVENT_SECONDS,
)
from .vonkctl import VonkctlError

if TYPE_CHECKING:
    from .run import Sweep


class SweepTick:
    def pending(self: Sweep) -> list[Recipe]:  # pyright: ignore[reportGeneralTypeIssues]
        out: list[Recipe] = []
        for recipe in self.recipes.values():
            entry = self.state.recipes.get(recipe.key)
            if (
                entry is None
                or entry.get("status") != "pending"
                or recipe.key in self.state.slots
            ):
                continue
            if not self._selected(recipe):
                continue
            if recipe.key in self.unserved_keys:
                continue  # the catalog still serves other content than the source
            if recipe.key not in self.authored:
                continue  # this sweep's source is older than the library
            out.append(recipe)
        out.sort(
            key=lambda recipe: (
                scheduling_priority(view)
                if (view := self.qualification_view(recipe)) is not None
                else scheduling_priority(
                    QualificationStatusView(
                        status=QualificationStatus.UNTESTED,
                        required_sparks=recipe.node_count,
                    )
                )
            )
        )
        if self.cfg.limit:
            done = sum(
                1
                for e in self.state.recipes.values()
                if e.get("status") in ("passed", "failed")
                and float(e.get("finished_at", 0)) >= self.run_started_at
            )
            out = out[: max(0, self.cfg.limit - done)]
        return out

    # ------------------------------------------------------------------ tick

    def waiting(self: Sweep, what: str, since: float) -> None:  # pyright: ignore[reportGeneralTypeIssues]
        """Called on every poll of a wait: save state and status, say what is awaited and since when.

        A wait is never silent: the state file's ``updated_at`` and the status page move on every
        poll. A wait never expires into a verdict.
        """
        now = self.clock.now()
        self.state.data["waiting"] = {"what": what, "since": since, "at": now}
        if now - self._wait_event_at >= WAIT_EVENT_SECONDS:
            self._wait_event_at = now
            self.state.event(f"waiting for {what} since {int((now - since) // 60)} min")
        self._save_quietly()
        try:
            write_status(self)
        except Exception as error:  # noqa: BLE001 - a status page never stops a wait
            self.note_infra("status", f"{type(error).__name__}: {error}")
        else:
            self.clear_infra("status")

    @property
    def paused(self: Sweep) -> bool:  # pyright: ignore[reportGeneralTypeIssues]
        """Only fresh owner safety observations stop every lane."""
        return self.owner_status.paused

    @property
    def pause_reason(self: Sweep) -> str:  # pyright: ignore[reportGeneralTypeIssues]
        return self.owner_status.reason

    def observe_stalls(self: Sweep) -> None:  # pyright: ignore[reportGeneralTypeIssues]
        """Alert on stalled work without making an item's stall a fleet-wide hold.

        Read from the followed applications' ``progress.stalled`` blocker and from
        ``/api/platform.stalled_applications``. Both are additive: absent means no stall.
        A condition the Controller states, re-read every pass, never a timed backoff.
        """
        stalled = [
            f"{load.get('app_id')} {load['stalled']}"
            for load in self.state.data["loads"].values()
            if load.get("stalled")
        ]
        listed = self.state.data["platform"].get("stalled_applications")
        self.stalled_applications = {
            item["application_id"]
            for item in listed or []
            if isinstance(item, Mapping) and isinstance(item.get("application_id"), str)
        }
        stalled += [
            f"{item.get('application_id')} {item.get('detail') or ''}".strip()
            for item in listed or []
            if isinstance(item, Mapping)
        ]
        reason = (
            "Controller reports stalled work: " + "; ".join(dict.fromkeys(stalled))
            if stalled
            else ""
        )
        if reason != self.stall_reason:
            self.state.event(
                f"lane alert: {reason}"
                if reason
                else "resumed: the Controller reports no stalled work"
            )
        self.stall_reason = reason

    def done_waiting(self: Sweep) -> None:  # pyright: ignore[reportGeneralTypeIssues]
        self.state.data.pop("waiting", None)
        self._wait_event_at = -1e18

    def tick(self: Sweep) -> None:  # pyright: ignore[reportGeneralTypeIssues]
        """One pass. A Controller that stops answering costs a pass, never the sweep."""
        try:
            self._tick()
            self.clear_infra("tick")
        except VonkctlError as error:
            self.state.event(f"vonkctl failed, will retry: {str(error)[:150]}")
            self._save_quietly()
        except Exception as error:  # noqa: BLE001 - an unattended sweep never dies of one bad pass
            self.note_infra("tick", f"{type(error).__name__}: {error}")
            self.state.event(
                f"unexpected error in a pass, will retry: {type(error).__name__}: {str(error)[:150]}"
            )
            self._save_quietly()
        finally:
            self._reads.clear()
            self.guard.reads = {}
            self.done_waiting()

    def _save_quietly(self: Sweep) -> None:  # pyright: ignore[reportGeneralTypeIssues]
        try:
            self.state.save()
        except Exception as error:  # noqa: BLE001 - the next pass saves again
            self.note_infra("state-save", f"{type(error).__name__}: {error}")
        else:
            self.clear_infra("state-save")

    def _startup(self: Sweep, step: Callable[[], None]) -> bool:  # pyright: ignore[reportGeneralTypeIssues]
        """One try of a startup step that only reads the fleet: a failing vonkctl waits, never exits.

        The caller tries again on its next pass; the wait has no deadline and backs off.
        """
        try:
            step()
        except (VonkctlError, OSError) as error:
            self.note_infra("startup", f"{type(error).__name__}: {error}")
            item = self.state.data["infra"]["startup"]
            item["until"] = self.clock.now() + self.cfg.poll_seconds
            self.waiting(f"startup {step.__name__}: {error}", float(item["since"]))
            self.clock.sleep(self.cfg.poll_seconds)
            return False
        self.clear_infra("startup")
        self.done_waiting()
        return True

    def _observe_owner(self: Sweep, now: float) -> None:  # pyright: ignore[reportGeneralTypeIssues]
        self.owner_status = self.guard.check(now)
        if self.owner_status.new_activity:
            self._request_clearing()  # their load replaced what ours ran
            self.state.data["owner"]["seen_at"] = now
            self.preempt("an owner profile was loaded")
        if self.owner_status.paused:
            # Readable owner activity holds; unreadable observations have a per-profile budget.
            self.state.data["owner"].setdefault("paused_at", now)
        else:
            self.state.data["owner"].pop("paused_at", None)

    def _observe_concurrently(self: Sweep) -> None:  # pyright: ignore[reportGeneralTypeIssues]
        """The independent read-only observations of a pass, all at once, right before the
        owner check (after catalog and release work).

        Run after catalog/release work (which may update vonkctl or re-read the fleet), so no
        prefetched read predates it. Each consumer takes its outcome at its own place in
        the pass and an error is raised there; writes stay sequential and unchanged.
        """

        def owner_reads() -> dict[str, Outcome]:
            # One list, then one progress read per owner profile that exists.
            self.guard.refresh_listing()
            return gather(
                {
                    str(n): partial(self.guard.read_latest, n)
                    for n in self.guard.profiles
                },
                self.read_executor,
            )

        calls: dict[str, Callable[[], Any]] = {"owner": owner_reads}
        calls["platform"] = lambda: self.vk.run("platform", timeout=30)
        if self.state.slots:
            calls["fleet"] = lambda: fetch_fleet(self.vk, self.cfg.default_spark_memory)
        self._reads = gather(calls, self.read_executor)
        self.guard.reads = {
            int(n): outcome for n, outcome in self._reads.pop("owner").result().items()
        }

    def _tick_read(self: Sweep, name: str, fallback: Callable[[], Any]) -> Any:  # pyright: ignore[reportGeneralTypeIssues]
        outcome = self._reads.pop(name, None)
        return outcome.result() if outcome is not None else fallback()

    def _tick(self: Sweep) -> None:  # pyright: ignore[reportGeneralTypeIssues]
        # Placement/cleanup re-derive these observations only when asked this pass.
        self.state.data.pop("profile_edit_wait", None)
        self.state.data.pop("dual_reservation", None)
        self.adoption_holds.clear()
        self.fit_holds.clear()
        self.observe_stop()
        now = self.clock.now()
        self.advance_catalog(now)
        if self.retry_failed_pending and self.catalog_loaded:
            self.requeue_failed()
            self.retry_failed_pending = False
        self.observe_lanes()
        self.check_release(now)
        if self.cfg.watch_seconds > 0:
            for key, entry in list(self.state.recipes.items()):
                if (
                    entry.get("status") == RecipeStatus.FAILED
                    and (
                        key not in self.recipes
                        or (view := self.qualification_view(self.recipes[key])) is None
                        or view.status != QualificationStatus.BLOCKED_PLATFORM
                    )
                    and now >= float(entry.get("finished_at", now)) + RETEST_SECONDS
                    and self._selected_key(key)
                ):
                    self._schedule_retest(key, RetestReason.SCHEDULED)
        self._observe_concurrently()
        self._observe_owner(now)
        self.observe_platform()
        self.advance_slots(now)
        self.observe_stalls()
        self.heal_fleet_skips()
        self.enqueue_finished_cleanup()
        # Cold-start paging may not yet have seen the owner's seed/priority recipe.
        # Existing receipts still advance above; new work uses the first complete view.
        pending = self.pending() if self.catalog_loaded else []
        self.cached_models = self._cached_models()
        self.prefetcher.library_fresh_since = self.recipe_list.complete_started_at
        present = self._present()
        plans = self.prefetcher.plan_queue(pending, self.sizes, present, self.boost)
        self.queue = policy.order_queue(
            plans,
            self.recipes,
            ready=self.ready_keys(key for plan in plans for key in plan.recipes),
            sizes=self.sizes,
            revalidate={
                k for k, e in self.state.recipes.items() if e.get("revalidate")
            },
            deprioritised=self._deprioritised(pending),
            variants_last=self.cfg.variants_last,
            boost=self._placement_priority(),
            refreshed={
                k
                for k, e in self.state.recipes.items()
                if e.get("requeued_because")
                in (
                    RetestReason.PASSED_OLDER_REVISION,
                    RetestReason.FAILED_OLDER_REVISION,
                    RetestReason.DEFERRED_OLDER_REVISION,
                )
            },
        )
        self.queue.sort(
            key=lambda key: (
                scheduling_priority(view)
                if (view := self.qualification_view(self.recipes[key])) is not None
                else 1
            )
        )
        if self.cfg.publish_evidence and self.qualification_evidence:
            self.evidence_publisher.tick(now)
        if not self.paused:
            self.schedule(self.clock.now())
            if not self.state.data.get("profile_edit_wait"):
                self.cleanup_finished()
        # Previously confirmed immutable stop receipts may feed a fresh canonical
        # admission before optional progress reads of an offline borrowed child.
        self.observe_cleanup()
        # Ready cached placements and their durable request receipts come first.
        # Download observation, preparation and pin maintenance may wait on the API.
        self.last_prefetch = self.prefetcher.tick(
            self.recipes,
            self.models,
            self.pending() if self.catalog_loaded else [],
            self.sizes,
            present,
            self.boost,
            self.cached_models,
        )
        self.check_idle(self.clock.now())
        self.state.data["rate"] = {"ema": self.rate.rate, "samples": self.rate.samples}
        if now - self.status_at >= self.cfg.status_seconds:
            self.status_at = now
            write_status(self)
        self.state.save()

    def _models_done_times(self: Sweep) -> dict[str, float]:  # pyright: ignore[reportGeneralTypeIssues]
        """When each ``models_done`` digest finished downloading: saved, receipt, or first sighting.

        Legacy state files stored only the digest list: a digest without a saved time
        takes its newest succeeded download receipt, or now. Never an older complete
        pass, so it cannot be pruned until a pass that starts after it is observed.
        """
        done = self.state.data["models_done"]
        times = self.state.data.setdefault("models_done_at", {})
        if not done:
            if times:
                times.clear()
            return times
        unique_done = list(dict.fromkeys(done))
        saved_times: dict[str, float] = {}
        missing: set[str] = set()
        for digest in unique_done:
            saved = times.get(digest)
            if (
                isinstance(saved, (int, float))
                and not isinstance(saved, bool)
                and float(saved) > 0.0
            ):
                saved_times[digest] = float(saved)
            else:
                missing.add(digest)
        latest: dict[str, float] = {}
        if missing:
            for record in self.state.downloads.values():
                if record.get("state") != LifecycleState.SUCCEEDED:
                    continue
                accepted = AcceptedRequest.read(record)
                if accepted is None:
                    continue
                done_at = float(record.get("done_at") or 0.0)
                for digest in accepted.recipe.model_digests:
                    if digest in missing:
                        latest[digest] = max(latest.get(digest, 0.0), done_at)
        now = self.clock.now()
        kept: dict[str, float] = {}
        for digest in unique_done:
            if digest in saved_times:
                kept[digest] = saved_times[digest]
            else:
                finished = latest.get(digest, 0.0)
                kept[digest] = finished if finished > 0.0 else now
        if times != kept:
            times.clear()
            times.update(kept)
        return times

    def _prune_models_done(self: Sweep) -> None:  # pyright: ignore[reportGeneralTypeIssues]
        """Retire completion hints a complete model pass has since settled.

        A pass started after the download finished either confirms the model cached
        (its row now says so), confirms it absent from the catalog, or confirms it
        evicted. A pass that started earlier, or any partial/failed pass, proves
        nothing and leaves every digest in place.
        """
        done = self.state.data["models_done"]
        times = self._models_done_times()
        complete = self.model_list.complete_started_at
        keep: list[str] = []
        for digest in dict.fromkeys(done):
            if complete <= times[digest]:
                keep.append(digest)
                continue
            model = self.models.get(digest)
            if model is None or model.local in ("cached", "not_cached"):
                del times[digest]
                continue
            keep.append(digest)
        if keep != done:
            self.state.data["models_done"] = keep

    def _cached_models(self: Sweep) -> set[str]:  # pyright: ignore[reportGeneralTypeIssues]
        """Models on the NAS: the library says so or a download of ours finished. Per model, never
        recipe readiness (``ready``) and never fleet fit."""
        self._prune_models_done()
        cached = {d for d, m in self.models.items() if m.local == "cached"}
        cached |= set(self.state.data["models_done"])
        return cached

    def _present(self: Sweep) -> set[str]:  # pyright: ignore[reportGeneralTypeIssues]
        """Models on the NAS or arriving."""
        return policy.present_models(self.models) | self.cached_models

    def _download_done(self: Sweep, key: str) -> None:  # pyright: ignore[reportGeneralTypeIssues]
        entry = self.state.recipes.get(key, {})
        repeat = entry.get("exit_repeat") or {}
        if (repeat.get("key") or {}).get("klass") == CANCELLED_FAILURE:
            entry.pop("exit_repeat")  # a download that landed ends the run of cancels
        record = self.state.downloads.get(key)
        accepted = AcceptedRequest.read(record)
        if accepted is not None:
            times = self.state.data.setdefault("models_done_at", {})
            finished = float((record or {}).get("done_at") or self.clock.now())
            done = set(self.state.data["models_done"]) | set(
                accepted.recipe.model_digests
            )
            for digest in accepted.recipe.model_digests:
                previous = times.get(digest)
                saved = (
                    float(previous)
                    if isinstance(previous, (int, float))
                    and not isinstance(previous, bool)
                    else 0.0
                )
                times[digest] = max(saved, finished)
            self.state.data["models_done"] = sorted(done)

    def _deprioritised(self: Sweep, pending: Iterable[Recipe]) -> set[str]:  # pyright: ignore[reportGeneralTypeIssues]
        failures = self.state.data["model_failures"]
        return {r.key for r in pending if any(d in failures for d in r.model_digests)}

    def done(self: Sweep) -> bool:  # pyright: ignore[reportGeneralTypeIssues]
        if not self.catalog_loaded or self.state.slots or self.unserved_recipes:
            return False
        if self._cleanup_nodes():
            return False
        if any(r.get("state") in OPEN for r in self.state.downloads.values()):
            return False
        return not any(self._open(k) for k in self.recipes)

    def _open(self: Sweep, key: str) -> bool:  # pyright: ignore[reportGeneralTypeIssues]
        entry = self.state.recipes.get(key)
        return bool(
            entry
            and entry.get("status") == "pending"
            and key in self.authored  # an older source cannot test what it lacks
            and self._selected(self.recipes[key])
        )

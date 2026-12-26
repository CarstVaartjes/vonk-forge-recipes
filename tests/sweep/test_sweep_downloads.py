"""Downloads: prefetch, download history and retests."""

from __future__ import annotations

import copy
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from sweep_fakes import GB, FakeModel, FakeRecipe, Gateway, make_sweep

from spark_sweep import prefetch
from spark_sweep.lifecycle import LifecycleState
from spark_sweep.prefetch import DOWNLOAD_STALL_SECONDS, SWEEP_LABEL, PrefetchConfig
from spark_sweep.report import build_status
from spark_sweep.state import State
from spark_sweep.sweep_contract import SweepWaitReason
from spark_sweep.vonkctl import request_key

# ----------------------------------------------------------------------------
# Prefetch: bounded concurrency, in-flight downloads, eviction pins, measured throughput.


TIB = 1024**4


@pytest.fixture
def gateway():
    gateway = Gateway()
    yield gateway
    gateway.stop()


def _active_ops(fleet) -> int:
    return sum(1 for op in fleet.ops.values() if op["state"] == "running")


def _many(n: int) -> tuple[list[FakeRecipe], list[FakeModel]]:
    return [FakeRecipe(f"r{i}", (f"m{i}",)) for i in range(n)], [
        FakeModel(f"m{i}") for i in range(n)
    ]


def test_model_downloads_never_exceed_the_slot_budget(
    tmp_path: Path, gateway: Gateway
) -> None:
    recipes, models = _many(6)
    sweep, fleet, clock = make_sweep(
        tmp_path,
        recipes,
        models,
        gateway=gateway,
        prefetch=PrefetchConfig(max_model_downloads=2, pin_profile=91),
    )
    peak = []
    clock.hooks.append(lambda _t: peak.append(_active_ops(fleet)))
    sweep.run()
    assert max(peak) == 2  # saturated, never above the budget
    assert {e["status"] for e in sweep.state.recipes.values()} == {"passed"}


def test_preparing_siblings_share_one_model_download_slot(tmp_path: Path) -> None:
    """One active model with many preparing recipe views cannot exhaust the pool."""
    recipes = [FakeRecipe(f"shared-{i}", ("shared",)) for i in range(8)]
    recipes += [FakeRecipe(f"cold-{i}", (f"cold-{i}",)) for i in range(3)]
    models = [FakeModel("shared"), *(FakeModel(f"cold-{i}") for i in range(3))]
    sweep, fleet, _ = make_sweep(
        tmp_path,
        recipes,
        models,
        prefetch=PrefetchConfig(max_model_downloads=3, pin_profile=91),
    )
    sweep.preflight()
    sweep.refresh_catalog()
    sweep.prefetcher._request(sweep.recipes[recipes[0].key], "model")
    # All recipes sharing that model report preparing; only one parent exists.
    for recipe in recipes[:8]:
        recipe.local = "preparing"
    sweep.refresh_catalog()
    result = sweep.prefetcher.tick(
        sweep.recipes,
        sweep.models,
        list(sweep.recipes.values()),
        sweep.sizes,
        sweep._present(),
        sweep.boost,
    )
    assert result["model_ops"] == 3
    assert _active_ops(fleet) == 3
    assert sum(args[:2] == ("recipe", "download") for _, args in fleet.calls) == 3


@pytest.mark.unbounded_clock
def test_a_gated_access_wait_is_the_owners_and_pauses_no_download(
    tmp_path: Path, gateway: Gateway
) -> None:
    """A model-cache child denied by the source (recorded ``access_denied``) is a Controller
    wait for the owner: past the sweep's window it is no infrastructure problem, pauses no
    download and shows the page to visit. Once access is granted the model child runs under
    a parent that stays in backoff: rising bytes renew the window and the run completes."""
    gated = FakeRecipe(
        "gated", ("g",), download_access_denied_for=3 * DOWNLOAD_STALL_SECONDS
    )
    sweep, fleet, clock = make_sweep(
        tmp_path,
        [gated, FakeRecipe("free", ("f",))],
        [FakeModel("g"), FakeModel("f")],
        gateway=gateway,
        prefetch=PrefetchConfig(max_model_downloads=2, pin_profile=91),
    )
    fleet.download_seconds = 2 * DOWNLOAD_STALL_SECONDS  # longer than one window
    seen: list[tuple[set[str], list[str], str | None, int, float | None]] = []

    def observe(_now: float) -> None:
        record = sweep.state.downloads.get(gated.key)
        if record is None or record.get("state") != "backoff":
            return
        watch = record.get("watch") or {}
        seen.append(
            (
                set(sweep.state.data["infra"]),
                build_status(sweep)["alerts"],
                (watch.get("wait") or {}).get("reason"),
                int(record.get("bytes_done") or 0),
                watch.get("wait_started_at"),
            )
        )

    clock.hooks.append(observe)
    sweep.run()

    assert all("download" not in infra for infra, *_ in seen)
    denied = [row for row in seen if row[2] == SweepWaitReason.ACCESS_TERMS]
    assert denied
    assert all(row[3] == 0 for row in denied)
    owner = (
        "owner: grant Hugging Face access at "
        "https://huggingface.co/stabilityai/stable-audio-3-small-sfx "
        "(accept terms / configure token)"
    )
    assert any(owner in row[1] for row in denied)
    # Granted: the parent stays in backoff while bytes rise, and each rise renews the window.
    moving = [row for row in seen if row[3] > 0]
    assert moving
    assert {row[2] for row in moving} == {SweepWaitReason.OPERATION_BACKOFF}
    assert len({row[4] for row in moving}) > 1
    assert not [
        e for e in sweep.state.data["events"] if "download released" in e["message"]
    ]
    assert {e["status"] for e in sweep.state.recipes.values()} == {"passed"}


def test_gated_sets_hold_no_download_slot(tmp_path: Path, gateway: Gateway) -> None:
    """More gated sets than download slots: other downloads still start."""
    gated = [
        FakeRecipe(f"gated{i}", (f"g{i}",), download_access_denied_for=2 * 3600.0)
        for i in range(3)
    ]
    free = [FakeRecipe(f"free{i}", (f"f{i}",)) for i in range(2)]
    sweep, _, clock = make_sweep(
        tmp_path,
        [*gated, *free],
        [FakeModel(r.digests[0]) for r in [*gated, *free]],
        gateway=gateway,
        prefetch=PrefetchConfig(max_model_downloads=2, pin_profile=91),
    )
    free_started: list[float] = []
    gated_waiting: list[float] = []

    def observe(now: float) -> None:
        reasons = [
            ((sweep.state.downloads.get(r.key) or {}).get("watch") or {})
            .get("wait", {})
            .get("reason")
            for r in gated
        ]
        if all(reason == SweepWaitReason.ACCESS_TERMS for reason in reasons):
            gated_waiting.append(now)
            if any(sweep.state.downloads.get(r.key) for r in free):
                free_started.append(now)

    clock.hooks.append(observe)
    sweep.run()

    assert gated_waiting
    assert free_started
    assert {e["status"] for e in sweep.state.recipes.values()} == {"passed"}


def test_downloads_that_wait_for_nas_space_leave_the_slots_to_others(
    tmp_path: Path,
) -> None:
    """The one slot moves past every blocked download, and each is requested once."""
    blocked = [
        FakeRecipe(f"b{i}", (f"b{i}",), download_blocked_behind="free")
        for i in range(4)
    ]
    sweep, fleet, clock = make_sweep(
        tmp_path,
        [*blocked, FakeRecipe("free", ("free",))],
        [*(FakeModel(f"b{i}", bytes=TIB) for i in range(4)), FakeModel("free")],
        prefetch=PrefetchConfig(max_model_downloads=1),
    )
    for _ in range(40):
        sweep.tick()
        clock.sleep(sweep.cfg.poll_seconds)
    asked = [c[2] for _, c in fleet.calls if c[:2] == ("recipe", "download")]
    assert sorted(asked) == sorted({*asked})
    assert {r.key for r in blocked} <= set(asked)


def test_a_controller_space_hold_longer_than_the_window_pauses_no_other_work(
    tmp_path: Path, gateway: Gateway
) -> None:
    """The Controller alone owns NAS space: a download it cannot fit yet is a queued
    ``download_blocked`` wait until eviction can free a set, here once the sweep has
    tested and unpinned it. Past the sweep's own observation window it stays a typed
    NAS-space wait, not an infrastructure problem: other downloads and image pulls go on
    (the hold is released only by them)."""
    # The hold lifts once m3's recipes are tested; m3 is the last set to download
    # and two recipes share it, so once it lands its second recipe pulls only an image.
    blocked = FakeRecipe("blocked", ("big",), download_blocked_behind="m3")
    others = [FakeRecipe(f"o{i}", (f"m{i}",)) for i in (1, 2, 4)]
    o3, o3img = FakeRecipe("o3", ("m3",)), FakeRecipe("o3img", ("m3",), engine="sglang")
    sweep, fleet, clock = make_sweep(
        tmp_path,
        [blocked, *others, o3, o3img],
        [
            FakeModel("big", bytes=TIB),
            *(FakeModel(f"m{i}", bytes=TIB) for i in (1, 2, 4)),
            FakeModel("m3", bytes=3 * TIB),
        ],
        gateway=gateway,
        prefetch=PrefetchConfig(max_model_downloads=2, pin_profile=91),
    )
    fleet.download_seconds = 2500.0
    fleet.page_size = 100  # the first catalog view is complete: plan order is fixed
    start = clock.now()
    during: list[
        tuple[float, dict[str, Any], set[str], set[str], list[dict[str, Any]]]
    ] = []
    runaway: list[float] = []

    def observe(now: float) -> None:
        op = next((o for o in fleet.ops.values() if o["recipe"] == blocked.key), None)
        record = sweep.state.downloads.get(blocked.key)
        if op is None or op["state"] != "backoff" or record is None:
            return
        if now - start > 40000:  # the hold is released only by the work behind it
            runaway.append(now)
            op.update(state="running", started=now)
            return
        during.append(
            (
                now,
                dict(record.get("watch") or {}),
                {o["recipe"] for o in fleet.ops.values()},
                set(sweep.state.data["infra"]),
                build_status(sweep)["downloads"]["in_flight"],
            )
        )

    clock.hooks.append(observe)
    sweep.run()

    assert not runaway, "other work stopped behind the Controller's space hold"
    assert during[-1][0] - during[0][0] > DOWNLOAD_STALL_SECONDS
    # Past its window the wait is no infrastructure problem and pauses nothing.
    assert all("download" not in infra for _, _, _, infra, _ in during)
    _, _, requested, _, _ = during[-1]
    assert {o3.key, o3img.key} <= requested
    kinds = {sweep.state.downloads[k]["kind"] for k in (o3.key, o3img.key)}
    assert kinds == {"model", "image"}
    # A typed, visible NAS-space wait on the original request, never a failure.
    watches = [watch for _, watch, _, _, _ in during if watch]  # once observed
    assert len(watches) > 1
    assert all(w["wait"]["reason"] == SweepWaitReason.NAS_SPACE for w in watches)
    assert all(
        w["wait_deadline"] <= w["wait_started_at"] + DOWNLOAD_STALL_SECONDS
        for w in watches
        if "wait_deadline" in w
    )
    # Its window restarts: it is looked at again once per window, not once per poll.
    assert any(
        w.get("wait_started_at", start) > start + DOWNLOAD_STALL_SECONDS
        for w in watches
    )
    renewals = [e for e in sweep.state.data["events"] if "still waits" in e["message"]]
    assert len(renewals) == 1  # said once, not once per window
    shown = [
        item["waiting_on"]
        for *_, in_flight in during
        for item in in_flight
        if item["recipe"] == blocked.key
    ]
    while shown and shown[0] is None:
        shown.pop(0)  # requested, not yet observed
    assert shown
    assert all(w is not None and w.startswith(SweepWaitReason.NAS_SPACE) for w in shown)
    downloads = [c for _, c in fleet.calls if c[:2] == ("recipe", "download")]
    assert [c[2] for c in downloads].count(blocked.key) == 1
    # Eviction freed the space: the download ran and the recipe was tested.
    assert {e["status"] for e in sweep.state.recipes.values()} == {"passed"}
    assert not sweep.state.recipes[blocked.key].get("failure_class")
    assert not [c for p, c in fleet.calls if p == 91 and c[:2] == ("profile", "load")]


def test_new_model_downloads_wait_for_pin_capacity_and_resume_as_pins_drain(
    tmp_path: Path, gateway: Gateway, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A downloaded, untested set left out of the full pin profile would be evicted and
    downloaded again. While the sets to protect fill the profile, no new model download
    starts; the hold is visible and lifts as tested sets leave the profile."""
    limit = 3  # the contract's 64, scaled down
    monkeypatch.setattr(prefetch, "PIN_PROFILE_MAX_ASSIGNMENTS", limit)
    recipes, models = _many(6)
    sweep, fleet, clock = make_sweep(
        tmp_path,
        recipes,
        models,
        gateway=gateway,
        prefetch=PrefetchConfig(max_model_downloads=6, pin_profile=91),
    )
    fleet.max_assignments = limit
    unprotected: list[set[str]] = []
    holds: list[dict[str, Any]] = []

    def observe(_now: float) -> None:
        pinned = {
            a["recipe_selector"]
            for a in fleet.profiles.get(91, {}).get("assignments", [])
        }
        untested = {
            r.key
            for r in recipes
            if sweep.state.recipes.get(r.key, {}).get("status") == "pending"
            and (
                all(fleet.models[d].local == "cached" for d in r.digests)
                or any(
                    o["recipe"] == r.key and o["state"] == "running"
                    for o in fleet.ops.values()
                )
            )
        }
        unprotected.append(untested - pinned)
        if (hold := build_status(sweep)["downloads"].get("pin_capacity")) is not None:
            holds.append(hold)

    clock.hooks.append(observe)
    sweep.run()

    assert not any(unprotected), [u for u in unprotected if u][:3]
    assert holds
    assert {h["reason"] for h in holds} == {SweepWaitReason.PIN_CAPACITY}
    assert sweep.prefetcher.pin_hold is None  # released as the pins drained
    downloads = [c[2] for _, c in fleet.calls if c[:2] == ("recipe", "download")]
    assert sorted(downloads) == sorted(r.key for r in recipes)  # each fetched once
    assert {e["status"] for e in sweep.state.recipes.values()} == {"passed"}


def test_sets_no_online_lane_can_test_hold_no_download_during_an_outage(
    tmp_path: Path, gateway: Gateway, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Dual-Spark sets cannot drain while a Spark is offline: when only they fill the pin
    profile, nothing holds (no forever-hold), single-Spark downloads go on, a dual-only
    set waits for its lanes, and everything is tested once the Spark is back."""
    limit = 3
    monkeypatch.setattr(prefetch, "PIN_PROFILE_MAX_ASSIGNMENTS", limit)
    duals = [
        FakeRecipe(f"d{i}", (f"dm{i}",), node_count=2, local="cached") for i in range(3)
    ]
    cold_dual = FakeRecipe("d3", ("dm3",), node_count=2)
    singles = [FakeRecipe(f"s{i}", (f"sm{i}",)) for i in range(2)]
    sweep, fleet, clock = make_sweep(
        tmp_path,
        [*duals, cold_dual, *singles],
        [
            *(FakeModel(f"dm{i}", local="cached") for i in range(3)),
            FakeModel("dm3"),
            *(FakeModel(f"sm{i}") for i in range(2)),
        ],
        gateway=gateway,
        prefetch=PrefetchConfig(pin_profile=91),
    )
    fleet.max_assignments = limit
    fleet.offline_nodes = {"spk_b"}
    start = clock.now()
    during: list[set[str]] = []

    def outage(now: float) -> None:
        if not fleet.offline_nodes:
            return
        if now - start > 3000:
            fleet.offline_nodes.clear()  # the Spark answers again
            return
        during.append({o["recipe"] for o in fleet.ops.values()})

    clock.hooks.append(outage)
    sweep.run()

    requested = during[-1]
    assert {r.key for r in singles} <= requested  # not held behind undrainable pins
    assert cold_dual.key not in requested  # waits for its lanes, then downloads
    assert {e["status"] for e in sweep.state.recipes.values()} == {"passed"}


def test_untested_sets_stay_pinned_through_a_partial_outage(
    tmp_path: Path, gateway: Gateway, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cached dual-Spark sets cannot be tested while a Spark is offline, but they still
    need their pins: single-Spark downloads wait for the profile room the single-Spark
    tests drain, so no untested set is ever unpinned (and evicted, then fetched again)."""
    limit = 3
    monkeypatch.setattr(prefetch, "PIN_PROFILE_MAX_ASSIGNMENTS", limit)
    duals = [
        FakeRecipe(f"d{i}", (f"dm{i}",), node_count=2, local="cached") for i in range(2)
    ]
    singles = [FakeRecipe(f"s{i}", (f"sm{i}",)) for i in range(3)]
    recipes = [*duals, *singles]
    sweep, fleet, clock = make_sweep(
        tmp_path,
        recipes,
        [
            *(FakeModel(f"dm{i}", local="cached") for i in range(2)),
            *(FakeModel(f"sm{i}") for i in range(3)),
        ],
        gateway=gateway,
        prefetch=PrefetchConfig(max_model_downloads=6, pin_profile=91),
    )
    fleet.max_assignments = limit
    fleet.offline_nodes = {"spk_b"}
    start = clock.now()
    unprotected: list[set[str]] = []
    recovered: list[str] = []

    def status(key: str) -> str:
        return sweep.state.recipes.get(key, {}).get("status", "pending")

    def observe(now: float) -> None:
        pinned = {
            a["recipe_selector"]
            for a in fleet.profiles.get(91, {}).get("assignments", [])
        }
        untested = {
            r.key
            for r in recipes
            if status(r.key) == "pending"
            and (
                all(fleet.models[d].local == "cached" for d in r.digests)
                or any(
                    o["recipe"] == r.key and o["state"] == "running"
                    for o in fleet.ops.values()
                )
            )
        }
        unprotected.append(untested - pinned)
        if fleet.offline_nodes and (
            all(status(r.key) == "passed" for r in singles) or now - start > 20000
        ):
            recovered.append("progress" if now - start <= 20000 else "timeout")
            fleet.offline_nodes.clear()  # the Spark answers again

    clock.hooks.append(observe)
    sweep.run()

    assert not any(unprotected), [u for u in unprotected if u][:3]
    assert recovered == ["progress"]  # single-Spark work finished during the outage
    assert {e["status"] for e in sweep.state.recipes.values()} == {"passed"}


def test_a_pin_profile_with_no_room_holds_no_download(
    tmp_path: Path, gateway: Gateway, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Foreign assignments fill the pin profile: no pin can protect anything, so a
    pin-capacity hold would prevent nothing and only stop the sweep."""

    limit = 2
    monkeypatch.setattr(prefetch, "PIN_PROFILE_MAX_ASSIGNMENTS", limit)
    recipes, models = _many(4)
    sweep, fleet, clock = make_sweep(
        tmp_path,
        recipes,
        models,
        gateway=gateway,
        prefetch=PrefetchConfig(max_model_downloads=1, pin_profile=91),
    )
    fleet.max_assignments = limit
    fleet.profiles[91] = {
        "revision": 1,
        "latest": None,
        "labels": {SWEEP_LABEL[0]: SWEEP_LABEL[1]},
        "assignments": [
            {
                "recipe_selector": "vonk-forge/r0",
                "spark_ids": ["spark-a"],
                "assignment_name": f"keep-{i}",
                "desired_state": "installed",
            }
            for i in range(limit)
        ],
    }
    start = clock.now()
    runaway: list[float] = []

    def guard(now: float) -> None:
        if now - start > 20000 and not runaway:
            runaway.append(now)
            fleet.profiles[91]["assignments"] = []  # let a held sweep finish

    clock.hooks.append(guard)
    sweep.run()

    assert not runaway, "downloads were held with no pin room"
    assert {e["status"] for e in sweep.state.recipes.values()} == {"passed"}


def test_a_download_someone_else_started_is_not_requested_again(
    tmp_path: Path, gateway: Gateway
) -> None:
    recipes, models = _many(2)
    sweep, fleet, clock = make_sweep(tmp_path, recipes, models, gateway=gateway)
    # The operator already requested r0 (in flight); the library reports it as preparing.
    fleet.ops["op-ext"] = {
        "id": "op-ext",
        "recipe": "vonk-forge/r0",
        "state": "running",
        "started": clock.now(),
        "duration": 100.0,
        "request": "ext",
        "bytes": 20 * GB,
    }
    sweep.run()
    requested = [c[2] for _, c in fleet.calls if c[:2] == ("recipe", "download")]
    assert "vonk-forge/r0" not in requested
    assert "vonk-forge/r1" in requested
    assert (
        sweep.state.recipes["vonk-forge/r0"]["status"] == "passed"
    )  # tested once it landed


def test_cached_recipes_are_tested_before_ones_that_need_a_download(
    tmp_path: Path, gateway: Gateway
) -> None:
    cold, warm = (
        FakeRecipe("cold", ("m1",)),
        FakeRecipe("warm", ("m2",), local="cached"),
    )
    sweep, fleet, _ = make_sweep(
        tmp_path,
        [cold, warm],
        [FakeModel("m1"), FakeModel("m2", local="cached")],
        gateway=gateway,
        sparks=("spark-a",),
    )
    sweep.run()
    adds = [c[2] for p, c in fleet.calls if p == 90 and c[:2] == ("profile", "add")]
    assert adds == ["vonk-forge/warm", "vonk-forge/cold"]


def test_seed_list_recipes_go_first(tmp_path: Path, gateway: Gateway) -> None:
    recipes, models = _many(4)
    sweep, fleet, _ = make_sweep(
        tmp_path,
        recipes,
        models,
        gateway=gateway,
        seed=frozenset({"r3"}),
        prefetch=PrefetchConfig(max_model_downloads=1, pin_profile=None),
    )
    sweep.run()
    downloads = [c[2] for _, c in fleet.calls if c[:2] == ("recipe", "download")]
    assert downloads[0] == "vonk-forge/r3"


def test_downloaded_recipes_are_pinned_until_tested_and_the_pin_profile_is_never_loaded(
    tmp_path: Path, gateway: Gateway
) -> None:
    recipes, models = _many(3)
    sweep, fleet, clock = make_sweep(tmp_path, recipes, models, gateway=gateway)
    pinned_during = []
    clock.hooks.append(
        lambda _t: pinned_during.append(
            list(fleet.profiles.get(91, {}).get("assignments", []))
        )
    )
    sweep.run()
    assert max(len(p) for p in pinned_during) >= 2
    assert {a["desired_state"] for p in pinned_during for a in p} == {
        "installed"
    }  # named, never started
    assert (
        fleet.profiles[91]["assignments"] == []
    )  # released when everything was tested
    assert not [c for p, c in fleet.calls if p == 91 and c[:2] == ("profile", "load")]
    assert sweep.state.data["pins"] == []


def test_pin_profile_trouble_does_not_stop_the_sweep(
    tmp_path: Path, gateway: Gateway
) -> None:
    recipes, models = _many(2)
    sweep, fleet, _ = make_sweep(tmp_path, recipes, models, gateway=gateway)
    fleet.reject_pins = True
    sweep.run()
    assert {e["status"] for e in sweep.state.recipes.values()} == {"passed"}
    assert "assignment limit" in (sweep.prefetcher.pin_error or "")
    attempts = [c for p, c in fleet.calls if p == 91 and c[:2] == ("profile", "add")]
    assert 1 <= len(attempts) <= 6  # backs off, never hammers, never gives up for good


def test_nas_full_pauses_new_model_downloads_and_is_a_wait(
    tmp_path: Path, gateway: Gateway
) -> None:
    full = FakeRecipe(
        "full",
        ("m1",),
        fail_download="insufficient free space on the NAS",
        fail_download_code="storage.insufficient_capacity",
    )
    sweep, _, clock = make_sweep(
        tmp_path,
        [full, FakeRecipe("next", ("m2",))],
        [FakeModel("m1"), FakeModel("m2")],
        gateway=gateway,
        prefetch=PrefetchConfig(max_model_downloads=1, pin_profile=None),
    )
    start = clock.now()

    def collector_frees_space(now: float) -> None:
        if now - start > 3600:
            full.fail_download = None

    clock.hooks.append(collector_frees_space)
    sweep.run()
    assert any("NAS pressure" in e["message"] for e in sweep.state.data["events"])
    # A full NAS is a wait, never a verdict: once there is room the recipe is tested.
    assert sweep.state.recipes["vonk-forge/full"]["status"] == "passed"
    assert not sweep.state.recipes["vonk-forge/full"].get("failure_class")
    assert sweep.state.recipes["vonk-forge/next"]["status"] == "passed"


def test_throughput_is_measured_from_the_operations(
    tmp_path: Path, gateway: Gateway
) -> None:
    recipes, models = _many(2)
    sweep, _, _ = make_sweep(tmp_path, recipes, models, gateway=gateway)
    sweep.run()
    assert sweep.rate.rate == pytest.approx(
        2 * 20 * GB / 60, rel=0.01
    )  # two operations moving at once
    assert sweep.state.data["rate"]["samples"] > 0


def test_one_pin_protects_a_model_shared_by_several_recipes(
    tmp_path: Path, gateway: Gateway
) -> None:
    recipes = [
        FakeRecipe("a1", ("m1",)),
        FakeRecipe("a2", ("m1",), engine="sglang"),
        FakeRecipe("a3", ("m1",), engine="trtllm"),
        FakeRecipe("b", ("m2",)),
    ]
    sweep, fleet, clock = make_sweep(
        tmp_path, recipes, [FakeModel("m1"), FakeModel("m2")], gateway=gateway
    )
    peak: list[int] = []
    clock.hooks.append(
        lambda _t: peak.append(len(fleet.profiles.get(91, {}).get("assignments", [])))
    )
    sweep.run()
    assert max(peak) == 2  # one per model set, not one per recipe


def _passes(sweep, clock, count: int) -> None:
    """Prefetch passes, each after a fresh library read and past the cooldown."""
    for _ in range(count):
        clock.sleep(700)
        sweep.refresh_catalog()
        sweep.prefetcher.library_fresh_since = clock.now()
        sweep.prefetcher.tick(
            sweep.recipes,
            sweep.models,
            sweep.pending(),
            sweep.sizes,
            set(),
            sweep.boost,
        )


def _lagging(tmp_path: Path):
    recipe = FakeRecipe("a")
    sweep, fleet, clock = make_sweep(tmp_path, [recipe], [FakeModel("m1")])
    sweep.refresh_catalog()
    return sweep, fleet, clock, recipe.key


def _asked(fleet) -> int:
    return len([c for _, c in fleet.calls if c[:2] == ("recipe", "download")])


def test_an_unchanged_result_with_the_library_stuck_not_cached_is_asked_once_more_then_alerted(
    tmp_path: Path,
) -> None:
    sweep, fleet, clock, key = _lagging(tmp_path)
    fleet.library_lag = True  # the Controller bug: the row reads not_cached forever
    _passes(sweep, clock, 8)
    assert _asked(fleet) == 2  # the first request and one more; then it stops
    assert sweep.state.downloads[key]["contradiction"]
    alerts = build_status(sweep)["alerts"]
    assert any(SweepWaitReason.PLATFORM_CONTRADICTION in a and key in a for a in alerts)


def test_a_genuine_evict_and_refetch_is_not_flagged_and_a_second_eviction_refetches(
    tmp_path: Path,
) -> None:
    sweep, fleet, clock, key = _lagging(tmp_path)
    _passes(sweep, clock, 2)  # requested, landed, the library reads cached
    for asked in (2, 3):  # evicted: refetched with the very same result, again
        fleet.recipes[key].local = "not_cached"
        _passes(sweep, clock, 2)  # one request, it lands
        assert _asked(fleet) == asked
        assert "contradiction" not in sweep.state.downloads[key]
        fleet.recipes[key].local = "cached"
        _passes(sweep, clock, 1)  # a fresh pass reads cached


def test_the_flag_clears_when_the_library_reads_the_recipe_cached(
    tmp_path: Path,
) -> None:
    sweep, fleet, clock, key = _lagging(tmp_path)
    fleet.library_lag = True
    _passes(sweep, clock, 8)
    assert sweep.state.downloads[key]["contradiction"]
    fleet.library_lag = False
    _passes(sweep, clock, 1)
    record = sweep.state.downloads[key]
    assert "contradiction" not in record
    assert "previous_result" not in record
    assert not any("contradiction" in a for a in build_status(sweep)["alerts"])


def test_an_image_only_loss_is_requested_again(tmp_path: Path) -> None:
    sweep, fleet, clock, key = _lagging(tmp_path)
    _passes(sweep, clock, 2)
    first = _asked(fleet)
    for model in sweep.models.values():
        assert (
            model.local == "cached"
        )  # the model is on the NAS; only the image is gone
    fleet.recipes[key].local = "not_cached"
    _passes(sweep, clock, 1)
    assert _asked(fleet) == first + 1


# ----------------------------------------------------------------------------
# Old download receipts are evidence, not reservations for absent models.


@pytest.mark.parametrize(
    "state",
    [LifecycleState.SUCCEEDED, LifecycleState.FAILED, LifecycleState.CANCELLED],
)
def test_an_evicted_models_old_receipt_cannot_starve_new_models(
    tmp_path: Path, state: LifecycleState
) -> None:
    old = FakeRecipe("evicted", ("old",))
    new = FakeRecipe("new", ("new",))
    sweep, fleet, clock = make_sweep(
        tmp_path,
        [old, new],
        [FakeModel("old"), FakeModel("new")],
        prefetch=PrefetchConfig(),
    )
    sweep.refresh_catalog()
    old_recipe = sweep.recipes[old.key]
    sweep.state.downloads[old.key] = {
        "state": state,
        "done_at": clock.now(),
        "next_check": clock.now() + 1000,
    }
    # The old receipt stays, but a model no longer present or arriving holds
    # no eviction pin.
    sweep.prefetcher.tick(
        sweep.recipes,
        sweep.models,
        [old_recipe, sweep.recipes[new.key]],
        sweep.sizes,
        set(),
        sweep.boost,
    )
    calls = [c for _, c in fleet.calls if c[:2] == ("recipe", "download")]
    assert any(c[2] == new.key for c in calls)
    assert sweep.state.downloads[old.key]["state"] == state
    plans = sweep.prefetcher.last_plans
    pins = sweep.prefetcher.desired_pins(plans, sweep.recipes, set())
    assert old.key not in pins
    assert new.key in pins


@pytest.mark.parametrize("restart", [False, True])
def test_new_cache_observation_overrides_completed_download_hint(
    tmp_path: Path, restart: bool
) -> None:
    old = FakeRecipe("evicted", ("old",))
    new = FakeRecipe("new", ("new",))
    sweep, fleet, clock = make_sweep(
        tmp_path,
        [old, new],
        [FakeModel("old"), FakeModel("new")],
        prefetch=PrefetchConfig(),
    )
    sweep.refresh_catalog()
    sweep.prefetcher._request(sweep.recipes[old.key], "model")
    clock.sleep(fleet.download_seconds + 1)
    sweep.prefetcher._poll()
    # A completion newer than the cached listing remains useful immediately.
    assert "old" in sweep._cached_models()
    fleet.models["old"].local = "not_cached"
    fleet.recipes[old.key].local = "not_cached"
    clock.sleep(1)
    sweep.state.save()
    if restart:
        sweep, _, _ = make_sweep(
            tmp_path, [old, new], [], fleet=fleet, prefetch=sweep.prefetcher.config
        )
    sweep.refresh_catalog()
    cached = sweep._cached_models()
    assert "old" not in cached
    sweep.cached_models = cached
    assert not sweep.ready(sweep.recipes[old.key])
    sweep.prefetcher.tick(
        sweep.recipes,
        sweep.models,
        list(sweep.recipes.values()),
        sweep.sizes,
        cached,
        sweep.boost,
        cached,
    )
    calls = [c for _, c in fleet.calls if c[:2] == ("recipe", "download")]
    assert any(c[2] == new.key for c in calls)


# ----------------------------------------------------------------------------
# Retests preserve owned download history and wait for actual terminal evidence.


def _failed_download(tmp_path: Path):
    fake = FakeRecipe(
        "retest",
        fail_download="invalid recipe input",
        fail_download_code="recipe.invalid_definition",
    )
    sweep, fleet, clock = make_sweep(
        tmp_path, [fake], [FakeModel("m1")], prefetch=PrefetchConfig(pin_profile=None)
    )
    sweep.refresh_catalog()
    recipe = sweep.recipes[fake.key]
    sweep.prefetcher._request(recipe, "model")
    clock.sleep(fleet.download_seconds + 1)
    sweep.prefetcher._poll()
    entry = sweep.state.entry(recipe.key)
    entry.update(
        status="failed",
        finished_at=clock.now(),
        content_sha256=recipe.content_sha256,
        revision_id=recipe.revision_id,
    )
    assert sweep.state.downloads[recipe.key]["state"] == "failed"
    return sweep, fleet, clock, recipe


def test_terminal_download_retest_waits_then_retries_its_verified_parent(
    tmp_path: Path,
) -> None:
    sweep, fleet, clock, recipe = _failed_download(tmp_path)
    record = copy.deepcopy(sweep.state.downloads[recipe.key])
    previous = copy.deepcopy(sweep.state.entry(recipe.key))
    sweep._schedule_retest(recipe.key, "scheduled-retest")
    assert sweep.state.downloads[recipe.key] == record
    assert not sweep.prefetcher._can_request(recipe, clock.now())
    clock.sleep(sweep.prefetcher.config.retry_cooldown)
    assert sweep.prefetcher._can_request(recipe, clock.now())
    verified = copy.deepcopy(sweep.state.downloads[recipe.key])
    assert verified["terminal_receipt"]["id"] == record["operation_id"]
    assert verified["terminal_receipt"]["state"] == "failed"
    fleet.recipes[recipe.key].fail_download = None
    sweep.prefetcher._request(recipe, "model")
    new = sweep.state.downloads[recipe.key]
    assert new["attempt"] == record["attempt"] + 1
    assert new["request_key"] == request_key(
        "download", sweep.state.nonce, recipe.key, recipe.content_sha256, new["attempt"]
    )
    assert new["operation_id"] != record["operation_id"]
    assert new["request_key"] != record["request_key"]
    assert new["retry_of_operation_id"] == record["operation_id"]
    assert new["accepted_intent"] == {
        "kind": "retry",
        "operation_id": record["operation_id"],
    }
    retry_calls = [call for _, call in fleet.calls if call[:2] == ("recipe", "retry")]
    assert retry_calls == [
        (
            "recipe",
            "retry",
            record["operation_id"],
            "--yes",
            "--detach",
            "--request-key",
            new["request_key"],
        )
    ]
    event = sweep.state.entry(recipe.key)["recovery_history"][-1]
    assert all(
        event["previous"][key] == value
        for key, value in previous.items()
        if key in event["previous"]
    )
    sweep.state.save()
    resumed = State.load(sweep.state.path, clock.now)
    assert resumed.downloads[recipe.key] == new


def test_active_and_unknown_receipts_keep_exact_download_identity(
    tmp_path: Path,
) -> None:
    sweep, fleet, clock, recipe = _failed_download(tmp_path)
    sweep._schedule_retest(recipe.key, "scheduled-retest")
    clock.sleep(sweep.prefetcher.config.retry_cooldown)
    sweep.state.downloads[recipe.key]["retry_at"] = clock.now() - 1
    original = copy.deepcopy(sweep.state.downloads[recipe.key])
    canonical = fleet._op_doc(fleet.ops[original["operation_id"]])
    for saved_state in ("failed", "retired"):
        sweep.state.downloads[recipe.key]["state"] = saved_state
        unchanged = copy.deepcopy(sweep.state.downloads[recipe.key])
        for state in ("queued", "running", "observing", "unexpected-state"):
            fleet.observations.append(
                (("recipe", "progress"), 0, {**canonical, "state": state})
            )
            assert not sweep.prefetcher._can_request(recipe, clock.now())
            assert sweep.state.downloads[recipe.key] == unchanged
    assert (
        len([call for _, call in fleet.calls if call[:2] == ("recipe", "download")])
        == 1
    )


def test_bounded_transient_retry_still_requires_exact_terminal_receipt(
    tmp_path: Path,
) -> None:
    sweep, fleet, clock, recipe = _failed_download(tmp_path)
    entry = sweep.state.entry(recipe.key)
    entry.clear()
    entry["status"] = "pending"
    record = sweep.state.downloads[recipe.key]
    record["retry_at"] = clock.now() + sweep.prefetcher.config.retry_cooldown
    assert not sweep.prefetcher._can_request(recipe, clock.now())
    clock.sleep(sweep.prefetcher.config.retry_cooldown)
    assert sweep.prefetcher._can_request(recipe, clock.now())
    assert record["terminal_receipt"] == fleet._op_doc(
        fleet.ops[record["operation_id"]]
    )
    assert not entry.get("retest")


def test_foreign_or_unreadable_terminal_receipt_cannot_authorize_new_attempt(
    tmp_path: Path,
) -> None:
    sweep, fleet, clock, recipe = _failed_download(tmp_path)
    sweep._schedule_retest(recipe.key, "scheduled-retest")
    clock.sleep(sweep.prefetcher.config.retry_cooldown)
    sweep.state.downloads[recipe.key]["retry_at"] = clock.now() - 1
    original = copy.deepcopy(sweep.state.downloads[recipe.key])
    for status, document in (
        (0, {"id": "another-operation", "state": "failed"}),
        (2, {"error_type": "control_api", "code": "http.404", "status": 404}),
        (2, {"error_type": "control_api", "code": "controller.transport_timeout"}),
    ):
        fleet.observations.append((("recipe", "progress"), status, document))
        assert not sweep.prefetcher._can_request(recipe, clock.now())
        assert sweep.state.downloads[recipe.key] == original
    canonical = fleet._op_doc(fleet.ops[original["operation_id"]])
    for field, wrong in (
        ("request_id", "another-request"),
        ("recipe_content_sha256", "another-content"),
        ("failure", None),
        (
            "request",
            {"kind": "selector", "selector": "vonk-forge/another", "force": False},
        ),
    ):
        document = {**canonical, field: wrong}
        fleet.observations.append((("recipe", "progress"), 0, document))
        assert not sweep.prefetcher._can_request(recipe, clock.now())
        assert sweep.state.downloads[recipe.key] == original


def test_lost_new_reply_persists_same_request_before_effect(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sweep, fleet, clock, recipe = _failed_download(tmp_path)
    sweep._schedule_retest(recipe.key, "scheduled-retest")
    clock.sleep(sweep.prefetcher.config.retry_cooldown)
    assert sweep.prefetcher._can_request(recipe, clock.now())
    old = copy.deepcopy(sweep.state.downloads[recipe.key])
    original_call = sweep.vk.call

    def interrupted(*args, **kwargs):
        saved = json.loads(sweep.state.path.read_text())
        persisted = saved["downloads"][recipe.key]
        assert persisted["state"] == "observing"
        assert persisted["attempt"] == old["attempt"] + 1
        assert persisted["request_key"] != old["request_key"]
        assert args[:3] == ("recipe", "retry", old["operation_id"])
        assert persisted["retry_of_operation_id"] == old["operation_id"]
        assert persisted["requested_intent"] == {
            "kind": "retry",
            "operation_id": old["operation_id"],
        }
        fleet.observations.append(
            (
                ("recipe", "retry"),
                2,
                {"error_type": "control_api", "code": "controller.transport_timeout"},
            )
        )
        return original_call(*args, **kwargs)

    monkeypatch.setattr(sweep.vk, "call", interrupted)
    sweep.prefetcher._request(recipe, "model")
    new = copy.deepcopy(sweep.state.downloads[recipe.key])
    assert new["state"] == "observing"
    assert new["request_intent"] == old["request_intent"]
    resumed = State.load(sweep.state.path, clock.now)
    assert resumed.downloads[recipe.key] == new
    assert not sweep.prefetcher._can_request(recipe, clock.now())


def test_publication_does_not_retest_until_actual_fault_owner_changes(
    tmp_path: Path,
) -> None:
    sweep, fleet, clock, recipe = _failed_download(tmp_path)
    entry = sweep.state.entry(recipe.key)
    entry.update(
        code="arguments",
        recovery_basis={
            "owner": "client",
            "source_sha": "a" * 40,
            "contract_sha256": "c" * 64,
        },
    )
    original = copy.deepcopy(sweep.state.downloads[recipe.key])
    sweep.state.data["client"] = dict(fleet.client_build)
    sweep.observe_platform()
    sweep.observe_publication(
        {"accepted_source_sha": "b" * 40, "accepted_version": "new"}
    )
    sweep.requeue_for_changed_owner()
    assert entry["status"] == "failed"
    assert not entry.get("recovery_history")
    fleet.client_build["source_sha"] = "b" * 40
    sweep.state.data["client"] = dict(fleet.client_build)
    sweep.observe_platform()
    assert entry["status"] == "pending"
    assert entry["retest"]["reason"] == "observed-fault-owner-changed"
    assert entry["retest"]["basis"]["source_sha"] == "b" * 40
    assert sweep.state.downloads[recipe.key] == original
    assert not sweep.prefetcher._can_request(recipe, clock.now())


def test_row_cached_during_a_scheduled_retest_never_gets_a_retry(
    tmp_path: Path,
) -> None:
    """The recipe row turns cached (its model row does not): the pending retest is moot."""
    sweep, fleet, clock, recipe = _failed_download(tmp_path)
    sweep._schedule_retest(recipe.key, "scheduled-retest")
    clock.sleep(sweep.prefetcher.config.retry_cooldown)
    assert sweep.prefetcher._can_request(
        recipe, clock.now()
    )  # a cold recipe is retried
    fleet.recipes[recipe.key].local = "cached"
    sweep.refresh_catalog()
    current = sweep.recipes[recipe.key]
    assert current.local == "cached"
    assert sweep.models["m1"].local == "not_cached"
    sweep.prefetcher.tick(
        sweep.recipes,
        sweep.models,
        [current],
        sweep.sizes,
        sweep._present(),
        sweep.boost,
        sweep._cached_models(),
    )
    sent = [
        c[:2]
        for _, c in fleet.calls
        if c[:2] in (("recipe", "retry"), ("recipe", "download"))
    ]
    assert sent == [("recipe", "download")]  # only the original request


def test_cache_arriving_during_retest_reuses_assets_without_download(
    tmp_path: Path,
) -> None:
    sweep, fleet, clock, recipe = _failed_download(tmp_path)
    sweep._schedule_retest(recipe.key, "scheduled-retest")
    clock.sleep(sweep.prefetcher.config.retry_cooldown)
    original = copy.deepcopy(sweep.state.downloads[recipe.key])
    fleet.assessments = (
        True  # publish canonical exact-assets readiness, not only local cache state
    )
    fleet.recipes[recipe.key].local = "cached"
    fleet.models["m1"].local = "cached"
    sweep.refresh_catalog()
    current = sweep.recipes[recipe.key]
    assert current.local == "cached"
    sweep.prefetcher.tick(
        sweep.recipes,
        sweep.models,
        [current],
        sweep.sizes,
        sweep._present(),
        sweep.boost,
        sweep._cached_models(),
    )
    assert sweep.state.downloads[recipe.key] == original
    assert (
        len([call for _, call in fleet.calls if call[:2] == ("recipe", "download")])
        == 1
    )


@pytest.mark.parametrize("state", ["cancelled", "superseded"])
def test_operator_retest_replaces_confirmed_cancelled_parent(
    tmp_path: Path, state: str
) -> None:
    sweep, fleet, clock, recipe = _failed_download(tmp_path)
    record = sweep.state.downloads[recipe.key]
    record["state"] = state
    fleet.ops[record["operation_id"]]["state"] = state
    record["retry_at"] = clock.now() - 1
    old_key = record["request_key"]
    sweep._requeue_failed(recipe.key, "operator: --retry-failed")
    assert not sweep.prefetcher._can_request(recipe, clock.now())
    sweep.prefetcher._poll()
    clock.sleep(sweep.prefetcher.config.retry_cooldown)
    assert sweep.prefetcher._can_request(recipe, clock.now())
    sweep.prefetcher._request(recipe, "model")
    assert sweep.state.downloads[recipe.key]["request_key"] != old_key
    assert not [call for _, call in fleet.calls if call[:2] == ("recipe", "retry")]


def test_terminal_retry_uses_content_identity_despite_changed_revision(
    tmp_path: Path,
) -> None:

    sweep, _, clock, recipe = _failed_download(tmp_path)
    sweep._schedule_retest(recipe.key, "scheduled-retest")
    clock.sleep(sweep.prefetcher.config.retry_cooldown)
    current = replace(recipe, revision_id="new-provenance-same-content")
    assert sweep.prefetcher._can_request(current, clock.now())


@pytest.mark.parametrize("restart", [False, True])
def test_download_completion_credits_only_accepted_models_after_catalog_change(
    tmp_path: Path, restart: bool
) -> None:

    fake = FakeRecipe("changing")
    sweep, fleet, clock = make_sweep(
        tmp_path, [fake], [FakeModel("m1"), FakeModel("m2")]
    )
    sweep.refresh_catalog()
    accepted = sweep.recipes[fake.key]
    sweep.prefetcher._request(accepted, "model")
    original = copy.deepcopy(sweep.state.downloads[fake.key])
    sweep.state.save()
    if restart:
        sweep, _, _ = make_sweep(tmp_path, [fake], [], fleet=fleet)
        sweep.refresh_catalog()
    changed = replace(
        accepted, content_sha256="c2", revision_id="rev-c2", model_digests=("m2",)
    )
    sweep.recipes[fake.key] = changed
    clock.sleep(fleet.download_seconds + 1)
    sweep.prefetcher._poll()
    assert sweep.state.data["models_done"] == ["m1"]
    assert not sweep.ready(changed)
    assert sweep.prefetcher._can_request(changed, clock.now())
    sweep.prefetcher._request(changed, "model")
    new = sweep.state.downloads[fake.key]
    assert new["request_key"] != original["request_key"]
    assert new["retry_of_operation_id"] is None
    assert new["accepted_intent"]["kind"] == "selector"


@pytest.mark.parametrize(
    "ending",
    [LifecycleState.FAILED, LifecycleState.CANCELLED, LifecycleState.SUPERSEDED],
)
def test_changed_content_after_terminal_download_gets_a_fresh_selector_request(
    tmp_path: Path, ending: LifecycleState
) -> None:

    fake = FakeRecipe("changing")
    sweep, fleet, clock = make_sweep(
        tmp_path, [fake], [FakeModel("m1"), FakeModel("m2")]
    )
    sweep.refresh_catalog()
    recipe = sweep.recipes[fake.key]
    sweep.prefetcher._request(recipe, "model")
    original = copy.deepcopy(sweep.state.downloads[fake.key])
    fleet.ops[original["operation_id"]]["state"] = ending
    sweep.prefetcher._poll()
    changed = replace(recipe, content_sha256="c2", model_digests=("m2",))
    sweep.recipes[fake.key] = changed
    sweep._reconcile_entry(changed, 2)
    clock.sleep(sweep.prefetcher.config.retry_cooldown)
    assert sweep.prefetcher._can_request(changed, clock.now())
    sweep.prefetcher._request(changed, "model")
    current = sweep.state.downloads[fake.key]
    assert current["request_key"] != original["request_key"]
    assert current["retry_of_operation_id"] is None
    assert current["accepted_intent"]["kind"] == "selector"


def test_missing_saved_intent_cannot_authorize_a_terminal_retry(tmp_path):
    sweep, _, clock, recipe = _failed_download(tmp_path)
    sweep._schedule_retest(recipe.key, "scheduled-retest")
    clock.sleep(sweep.prefetcher.config.retry_cooldown)
    record = sweep.state.downloads[recipe.key]
    record.pop("accepted_intent")
    assert not sweep.prefetcher._can_request(recipe, clock.now())
    # A restart adopts the old record's saved arguments once, before scheduling.
    sweep.state.data["schema"] = 1
    sweep.state.save()
    adopted = State.load(sweep.state.path)
    sweep.state.data = adopted.data
    assert sweep.prefetcher._can_request(recipe, clock.now())


def test_refused_download_is_asked_again_only_after_a_release_change(
    tmp_path: Path,
) -> None:
    sweep, _fleet, clock, recipe = _failed_download(tmp_path)
    record = sweep.state.downloads[recipe.key]
    record.update(
        refusal={"code": "operator.receipt_mismatch"},
        rejection_verified_at=clock.now(),
        release="old-release",
    )
    sweep.state.entry(recipe.key).update(status="pending")
    sweep.prefetcher.release = lambda: "old-release"
    assert not sweep.prefetcher._can_request(recipe, clock.now())
    sweep.prefetcher.release = lambda: "new-release"
    assert sweep.prefetcher._can_request(recipe, clock.now())


@pytest.mark.unbounded_clock
@pytest.mark.parametrize("loop", [False, True], ids=["silent", "bytes-drop-and-rise"])
def test_a_download_stuck_in_backoff_holds_no_slot_and_pauses_nothing(
    tmp_path: Path, gateway: Gateway, loop: bool
) -> None:
    """One download that makes no new progress for a whole window (no bytes, or bytes that
    drop and re-rise to the same maximum) is shown as stalled; it is no infrastructure
    problem and no longer holds the only download slot."""
    stuck = FakeRecipe(
        "a-stuck", ("s",), download_stuck_backoff=not loop, download_bytes_loop=loop
    )
    free = FakeRecipe("z-free", ("f",))
    sweep, fleet, clock = make_sweep(
        tmp_path,
        [stuck, free],
        [FakeModel("s"), FakeModel("f", bytes=TIB)],
        gateway=gateway,
        prefetch=PrefetchConfig(max_model_downloads=1, pin_profile=91),
    )
    start = clock.now()
    infra: list[set[str]] = []
    requested_while_stuck: list[float] = []

    def observe(now: float) -> None:
        infra.append(set(sweep.state.data["infra"]))
        if any(o["recipe"] == free.key for o in fleet.ops.values()) and not (
            requested_while_stuck
        ):
            requested_while_stuck.append(now - start)
        op = next((o for o in fleet.ops.values() if o["recipe"] == stuck.key), None)
        released = op is not None and now - start > 3 * DOWNLOAD_STALL_SECONDS
        if op is not None and released and op["state"] == "backoff":
            op.update(state="running", started=now)  # the test ends once released

    clock.hooks.append(observe)
    sweep.run()

    assert infra
    assert all("download" not in seen for seen in infra)
    # Past one window of silence, well before the hold is released.
    assert requested_while_stuck
    assert requested_while_stuck[0] < 3 * DOWNLOAD_STALL_SECONDS
    assert {e["status"] for e in sweep.state.recipes.values()} == {"passed"}


def test_download_whose_operation_is_gone_is_requested_again(tmp_path: Path) -> None:
    fake = FakeRecipe("gone")
    sweep, fleet, clock = make_sweep(
        tmp_path, [fake], [FakeModel("m1")], prefetch=PrefetchConfig(pin_profile=None)
    )
    sweep.refresh_catalog()
    recipe = sweep.recipes[fake.key]
    sweep.prefetcher._request(recipe, "model")
    old = dict(sweep.state.downloads[fake.key])
    del fleet.ops[old["operation_id"]]  # the Controller forgot the operation
    clock.sleep(sweep.prefetcher.config.retry_cooldown)
    sweep.prefetcher._poll()
    ended = sweep.state.downloads[fake.key]
    assert ended["previous_request_key"] == old["request_key"]
    assert "request_key" not in ended
    assert not sweep.prefetcher._can_request(recipe, clock.now())  # backoff
    clock.sleep(ended["retry_at"] - clock.now())
    assert sweep.prefetcher._can_request(recipe, clock.now())
    sweep.prefetcher._request(recipe, "model")
    new = sweep.state.downloads[fake.key]
    assert new["attempt"] == old["attempt"] + 1
    assert new["request_key"] != old["request_key"]
    assert new["operation_id"] in fleet.ops


def test_a_failed_record_with_a_gone_operation_is_requested_again(
    tmp_path: Path,
) -> None:
    fake = FakeRecipe("gone-failed")
    sweep, fleet, clock = make_sweep(
        tmp_path, [fake], [FakeModel("m1")], prefetch=PrefetchConfig(pin_profile=None)
    )
    sweep.refresh_catalog()
    recipe = sweep.recipes[fake.key]
    sweep.prefetcher._request(recipe, "model")
    old = dict(sweep.state.downloads[fake.key])
    del fleet.ops[old["operation_id"]]
    sweep.state.downloads[fake.key].update(
        state=LifecycleState.FAILED, retry_at=clock.now() + 10
    )
    clock.sleep(11)
    sweep.prefetcher._can_request(recipe, clock.now())  # ends the gone intent
    ended = sweep.state.downloads[fake.key]
    assert ended["previous_request_key"] == old["request_key"]
    clock.sleep(ended["retry_at"] - clock.now())
    assert sweep.prefetcher._can_request(recipe, clock.now())
    sweep.prefetcher._request(recipe, "model")
    new = sweep.state.downloads[fake.key]
    assert new["request_key"] != old["request_key"]
    assert new["operation_id"] in fleet.ops


def test_changed_content_with_a_gone_operation_is_requested_again(
    tmp_path: Path,
) -> None:
    fake = FakeRecipe("gone-changed")
    sweep, fleet, clock = make_sweep(
        tmp_path, [fake], [FakeModel("m1"), FakeModel("m2")]
    )
    sweep.refresh_catalog()
    recipe = sweep.recipes[fake.key]
    sweep.prefetcher._request(recipe, "model")
    old_key = sweep.state.downloads[fake.key]["request_key"]
    del fleet.ops[sweep.state.downloads[fake.key]["operation_id"]]
    sweep.state.downloads[fake.key]["state"] = LifecycleState.FAILED
    changed = replace(recipe, content_sha256="c2", model_digests=("m2",))
    assert sweep.prefetcher._can_request(changed, clock.now())
    sweep.prefetcher._request(changed, "model")
    new = sweep.state.downloads[fake.key]
    assert new["request_key"] != old_key
    assert new["operation_id"] in fleet.ops

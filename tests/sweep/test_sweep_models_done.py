"""``models_done`` completion hints are pruned only by a complete, later model pass."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest
from sweep_fakes import FakeModel, FakeRecipe, make_sweep

from spark_sweep.prefetch import PrefetchConfig
from spark_sweep.state import State


def _downloads(fleet) -> list[str]:
    return [c[2] for _, c in fleet.calls if c[:2] == ("recipe", "download")]


def test_complete_pass_after_download_prunes_absent_and_confirmed_models_done(
    tmp_path: Path,
) -> None:
    old = FakeRecipe("old", ("m1",))
    kept = FakeRecipe("kept", ("m2",))
    sweep, fleet, clock = make_sweep(
        tmp_path,
        [old, kept],
        [FakeModel("m1"), FakeModel("m2")],
        prefetch=PrefetchConfig(pin_profile=None),
    )
    sweep.refresh_catalog()
    sweep.prefetcher._request(sweep.recipes[old.key], "model")
    sweep.prefetcher._request(sweep.recipes[kept.key], "model")
    clock.sleep(fleet.download_seconds + 1)
    sweep.prefetcher._poll()
    assert sorted(sweep.state.data["models_done"]) == ["m1", "m2"]
    assert set(sweep.state.data["models_done_at"]) == {"m1", "m2"}
    finished = max(sweep.state.data["models_done_at"].values())

    # m1 left the catalog; m2's complete listing confirms it cached.
    fleet.recipes[old.key].digests = ()
    del fleet.models["m1"]
    clock.sleep(1)
    sweep.refresh_catalog()
    assert sweep.model_list.complete_started_at > finished

    cached = sweep._cached_models()
    assert sweep.state.data["models_done"] == []
    assert sweep.state.data["models_done_at"] == {}
    assert "m1" not in cached
    assert "m2" in cached


@pytest.mark.parametrize("row", ["not_cached", None])
def test_incomplete_or_failed_pass_drops_nothing_and_requests_no_redownload(
    tmp_path: Path, row: str | None
) -> None:
    recipe = FakeRecipe("big", ("m1",), local="not_cached")
    sweep, fleet, clock = make_sweep(
        tmp_path,
        [recipe],
        [FakeModel("m1")],
        prefetch=PrefetchConfig(pin_profile=None),
    )
    sweep.refresh_catalog()
    sweep.prefetcher._request(sweep.recipes[recipe.key], "model")
    clock.sleep(fleet.download_seconds + 1)
    sweep.prefetcher._poll()
    assert sweep.state.data["models_done"] == ["m1"]
    finished = sweep.state.data["models_done_at"]["m1"]
    assert _downloads(fleet) == [recipe.key]

    # A pass that begins after the download finished, changes nothing, then fails.
    if row is None:
        sweep.models.pop("m1")
    else:
        sweep.models["m1"] = replace(sweep.models["m1"], local=row)
    sweep.model_list.begin(finished + 1)
    fleet.library_faults = ["timeout"]
    assert not sweep.model_list.step(finished + 1)
    assert sweep.model_list.in_pass
    assert sweep.model_list.complete_started_at <= finished

    cached = sweep._cached_models()
    assert sweep.state.data["models_done"] == ["m1"]
    assert sweep.state.data["models_done_at"]["m1"] == finished
    assert "m1" in cached
    sweep.prefetcher.tick(
        sweep.recipes,
        sweep.models,
        list(sweep.recipes.values()),
        sweep.sizes,
        sweep._present(),
        sweep.boost,
        cached,
    )
    assert _downloads(fleet) == [recipe.key]  # no second ~169 GB request


def test_legacy_models_done_list_loads_cleanly_and_rolls_back(tmp_path: Path) -> None:
    path = tmp_path / "state.json"
    path.write_text(json.dumps({"schema": 2, "models_done": ["m1", "ghost"]}))
    loaded = State.load(path)
    assert loaded.data["models_done"] == ["m1", "ghost"]
    assert not list(tmp_path.glob("state.json.unreadable-*"))

    recipe = FakeRecipe("big", ("m1",))
    sweep, _fleet, clock = make_sweep(
        tmp_path, [recipe], [FakeModel("m1")], prefetch=PrefetchConfig(pin_profile=None)
    )
    assert sweep.state.data["models_done"] == ["m1", "ghost"]
    assert not list(tmp_path.glob("state.json.unreadable-*"))
    sweep.refresh_catalog()
    loaded_at = clock.now()
    cached = sweep._cached_models()
    assert set(sweep.state.data["models_done"]) == {"m1", "ghost"}
    assert {"m1", "ghost"} <= cached  # no complete pass started after load yet
    assert sweep.state.data["models_done_at"] == {
        "m1": loaded_at,
        "ghost": loaded_at,
    }

    clock.sleep(1)
    sweep.refresh_catalog()
    cached = sweep._cached_models()
    assert sweep.state.data["models_done"] == []
    assert cached == set()

    sweep.state.data["models_done"] = ["m1"]
    sweep.state.save()
    saved = json.loads(path.read_text())
    assert isinstance(saved["models_done"], list)  # old code reads the saved shape
    saved.pop("models_done_at")  # a rollback's old writer knows no timestamps
    path.write_text(json.dumps(saved))
    rolled_back = State.load(path)
    assert rolled_back.data["models_done"] == ["m1"]
    assert not list(tmp_path.glob("state.json.unreadable-*"))

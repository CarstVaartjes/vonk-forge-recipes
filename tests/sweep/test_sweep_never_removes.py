"""The sweep never removes models: NAS space is the Controller's low-space collector's job."""

from __future__ import annotations

import json
from pathlib import Path

from sweep_fakes import FakeModel, FakeRecipe, make_sweep

from spark_sweep.catalog import parse_recipe
from spark_sweep.identity import content_identity
from spark_sweep.vonkctl import Vonkctl

MODEL = "a" * 64


def test_finished_cached_model_is_never_removed_by_tick_or_final_pass(
    tmp_path: Path,
) -> None:
    state = {
        "schema": 1,
        "nonce": "saved-campaign",
        "recipes": {
            f"vonk-forge/{name}": {"status": "passed", "content_sha256": "c1"}
            for name in ("a", "b")
        },
        "slots": {},
    }
    (tmp_path / "state.json").write_text(json.dumps(state))
    sweep, fleet, _ = make_sweep(
        tmp_path,
        [FakeRecipe("a", digests=(MODEL,)), FakeRecipe("b", digests=(MODEL,))],
        [FakeModel(MODEL, local="cached")],
    )
    for key, entry in sweep.state.recipes.items():
        accepted = parse_recipe(fleet._recipe_row(fleet.recipes[key]))
        assert accepted is not None
        entry["verdict_identity"] = content_identity(accepted).model_dump(mode="json")
    sweep.refresh_catalog()
    calls: list[list[str]] = []

    def runner(argv, timeout):
        calls.append(list(argv))
        return fleet.runner(argv, timeout)

    sweep.vk = Vonkctl(runner=runner)
    sweep.tick()
    sweep.finish()
    assert calls
    assert not [argv for argv in calls if "remove" in argv]

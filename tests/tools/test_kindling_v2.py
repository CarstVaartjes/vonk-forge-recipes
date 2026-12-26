"""A KindlingAI v2 model definition: what a recipe's selection runs, and what moves it."""

from __future__ import annotations

import copy
import json
import unittest
from typing import Any

import pytest

from recipe_tooling import kindling_v2
from recipe_tooling.kit_pins import declarations as kit_declarations
from recipe_tooling.kit_pins.model import KitError
from recipe_tooling.upstream_drift import kit_moves
from recipe_tooling.vendored_manifest import ManifestSuccessor

KIT = "creator/recipes"
PIN, HEAD = "a" * 40, "b" * 40
WEIGHTS, OTHER, DRAFT = "1" * 40, "2" * 40, "3" * 40
MODEL = {
    "model": {"id": "m"},
    "base": {"serve": {"chunk": 512}},
    "variants": [
        {"name": "k4", "weights": {"hf": f"creator/m-k4@{WEIGHTS}"}},
        {"name": "bit2", "weights": {"hf": f"creator/m-bit2@{OTHER}"}},
    ],
    "components": [
        {
            "name": "drafter",
            "for": {"variant": "k4"},
            "ladder": [
                {
                    "name": "dflash",
                    "weights": {"extra": {"draft": f"creator/d@{DRAFT}"}},
                }
            ],
        }
    ],
}
OVERLAYS = {
    "overlays": {
        "cuda": {
            "overlays": {
                "sm_12*": {
                    "serve": {"graphs": True},
                    "scoped": [
                        {
                            "for": {"variant": "k4", "nodes": 2, "fabric": "mesh"},
                            "size": {"device_bytes": 1},
                            "serve": {"split": "tp"},
                        }
                    ],
                },
                "sm_90": {"serve": {"graphs": False}},
            }
        }
    }
}
SELECTION = ManifestSuccessor(
    model="m", variant="k4", components={"drafter": "dflash"}, nodes=1
)
PATTERN = r'^draft = "(?P<repo>[\w.-]+/[\w.-]+)@(?P<version>[0-9a-f]{40})"\s*$'


def edited(**changes: Any) -> dict[str, Any]:
    model = copy.deepcopy(MODEL)
    for name, patch in changes.items():
        variant = next(v for v in model["variants"] if v["name"] == name)
        variant.update(patch)
    return model


class SelectionTests(unittest.TestCase):
    def test_the_selection_launches_its_variant_rungs_and_spark_overlays(self) -> None:
        recipe = kindling_v2.flat_recipe(MODEL, OVERLAYS, SELECTION)
        assert recipe["weights"]["hf"] == f"creator/m-k4@{WEIGHTS}"
        assert recipe["serve"] == {"chunk": 512, "graphs": True}
        assert kindling_v2.weights(recipe)["/models/draft"] == f"creator/d@{DRAFT}"
        dual = SELECTION.model_copy(update={"nodes": 2})
        assert kindling_v2.flat_recipe(MODEL, OVERLAYS, dual)["serve"]["split"] == "tp"

    def test_only_a_change_to_what_the_selection_launches_changes_its_identity(
        self,
    ) -> None:
        before = kindling_v2.identity(MODEL, OVERLAYS, SELECTION)
        other_variant = edited(bit2={"serve": {"chunk": 64}})
        other_machine = copy.deepcopy(OVERLAYS)
        other_machine["overlays"]["cuda"]["overlays"]["sm_90"]["serve"] = {}
        assert kindling_v2.identity(other_variant, other_machine, SELECTION) == before
        for model in (
            edited(k4={"serve": {"chunk": 64}}),
            edited(k4={"weights": {"hf": f"creator/m-k4@{OTHER}"}}),
            edited(k4={"status": "retired"}),
            {**MODEL, "variants": MODEL["variants"][1:]},
        ):
            assert kindling_v2.identity(model, OVERLAYS, SELECTION) != before

    def test_only_a_kv_models_own_numbers_leave_its_identity(self) -> None:
        # A launch of a model with a KV pool passes these four itself; any other model runs them.
        numbers = {
            "kv_dtype": "bf16",
            "kv_cache_tokens": 2048,
            "max_model_len": 1024,
            "slots": 2,
        }
        kv = {"kv": {"ladder": ["fp8"]}}
        tuned = edited(k4={"serve": numbers})
        before = kindling_v2.identity(MODEL | kv, OVERLAYS, SELECTION)
        assert kindling_v2.identity(tuned | kv, OVERLAYS, SELECTION) == before
        assert kindling_v2.identity(MODEL, OVERLAYS, SELECTION) != before
        for name, value in numbers.items():
            changed = edited(k4={"serve": {name: value}})
            assert kindling_v2.identity(
                changed, OVERLAYS, SELECTION
            ) != kindling_v2.identity(MODEL, OVERLAYS, SELECTION)
        faster = edited(k4={"serve": numbers | {"mtp": 4}}) | kv
        assert kindling_v2.identity(faster, OVERLAYS, SELECTION) != before

    def test_gates_are_judged_by_position(self) -> None:
        def gated(base: str | None, variant: str | None, node: str | None) -> Any:
            model = copy.deepcopy(MODEL)
            if base:
                model["base"]["min_tesserax"] = base
            if variant:
                next(v for v in model["variants"] if v["name"] == "k4")[
                    "min_tesserax"
                ] = variant
            overlays = copy.deepcopy(OVERLAYS)
            if node:
                overlays["overlays"]["cuda"]["overlays"]["sm_12*"]["min_tesserax"] = (
                    node
                )
            return model, overlays

        def same(old: Any, new: Any) -> bool:
            def reader(documents: Any) -> Any:
                model, overlays = documents
                return lambda path: model if path.endswith("model.json") else overlays

            return bool(kindling_v2.unchanged([SELECTION], reader(old), reader(new)))

        pinned = gated(">=0.5.0", ">=0.6.0", ">=0.7.2")
        # base and variant: removed, lowered and equal are the same
        assert same(pinned, gated(None, ">=0.6.0", ">=0.7.2"))
        assert same(pinned, gated(">=0.4.0", ">=0.5.9", ">=0.7.2"))
        assert same(pinned, gated(">=0.5.0", ">=0.6.0", ">=0.7.2"))
        # raised, also next to a higher pinned node gate
        assert not same(pinned, gated(">=0.5.1", ">=0.6.0", ">=0.7.2"))
        assert not same(pinned, gated(">=0.5.0", ">=0.6.1", ">=0.7.2"))
        assert not same(gated(None, None, ">=0.9.0"), gated(None, ">=0.1.0", ">=0.9.0"))
        # a node on both paths: any change of its gate is a move
        assert not same(pinned, gated(">=0.5.0", ">=0.6.0", ">=0.7.0"))
        assert not same(pinned, gated(">=0.5.0", ">=0.6.0", ">=0.8.0"))
        assert not same(pinned, gated(">=0.5.0", ">=0.6.0", None))
        # a node that left the path follows the identity: nothing else changed there
        gone = copy.deepcopy(pinned)
        gone[1]["overlays"]["cuda"]["overlays"]["sm_12*"]["status"] = "retired"
        assert not same(pinned, gone)  # its patches left too
        bare = gated(None, None, ">=0.7.2")
        bare[1]["overlays"]["cuda"]["overlays"]["sm_12*"] = {"min_tesserax": ">=0.7.2"}
        gone_bare = copy.deepcopy(bare)
        gone_bare[1]["overlays"]["cuda"]["overlays"]["sm_12*"]["status"] = "retired"
        assert same(bare, gone_bare)
        # not exactly >=X.Y.Z: a change unless the text is equal
        for text in (">=0.7", ">= 0.7.2", ">=v0.7.2", ">=0.7.2-rc1", "~0.7.2"):
            odd = gated(text, None, None)
            assert same(odd, gated(text, None, None))
            assert not same(odd, gated(">=0.1.0", None, None))
            assert not same(gated(None, None, None), odd)

    def test_a_selection_names_every_component_of_its_variant(self) -> None:
        with pytest.raises(kindling_v2.DefinitionError):
            kindling_v2.flat_recipe(
                MODEL, OVERLAYS, SELECTION.model_copy(update={"components": {}})
            )


class FakeSource:
    def __init__(self, files: dict[str, Any]) -> None:
        self.github = self
        self.files = files

    def read(self, _repo: str, _commit: str, path: str) -> str:
        if path not in self.files:
            raise KitError(f"cannot read {path}")
        return json.dumps(self.files[path])


class DeclaredPinTests(unittest.TestCase):
    def declaration(
        self, selections: tuple[ManifestSuccessor, ...] = (SELECTION,), pattern=PATTERN
    ) -> Any:
        manifest = {
            "kit": {
                "dependencies": {
                    "drafter": {
                        "binds": "drafter",
                        "datasource": "hf-revision",
                        "file": "m/model.json",
                        "pattern": pattern,
                    }
                },
            },
            "successor": [s.model_dump() for s in selections],
        }
        return kit_declarations.declarations(manifest)[0]

    def test_a_successor_kit_declares_the_weights_its_selection_runs(self) -> None:
        source = FakeSource({"m/model.json": MODEL, "m/overlays.json": OVERLAYS})
        assert (
            kit_declarations.read_declared(
                source,  # pyright: ignore[reportArgumentType]
                KIT,
                PIN,
                self.declaration(),
            )[:2]
            == ("creator/d", DRAFT)
        )

    def test_choices_that_launch_other_weights_declare_no_single_pin(self) -> None:
        choice = ManifestSuccessor(model="m", variant="bit2", nodes=1)
        source = FakeSource({"m/model.json": MODEL, "m/overlays.json": OVERLAYS})
        main = r'^hf = "(?P<repo>[\w.-]+/[\w.-]+)@(?P<version>[0-9a-f]{40})"\s*$'
        with pytest.raises(KitError):
            kit_declarations.read_declared(
                source,  # pyright: ignore[reportArgumentType]
                KIT,
                PIN,
                self.declaration((SELECTION, choice), main),
            )

    def test_a_kit_without_the_selection_cannot_be_read(self) -> None:
        files = {"m/model.json": {**MODEL, "variants": []}, "m/overlays.json": OVERLAYS}
        with pytest.raises(KitError):
            kit_declarations.read_declared(
                FakeSource(files),  # pyright: ignore[reportArgumentType]
                KIT,
                PIN,
                self.declaration(),
            )


class KitMovedTests(unittest.TestCase):
    def finding(
        self,
        head_model: dict[str, Any] | None,
        selections: tuple[ManifestSuccessor, ...] = (SELECTION,),
    ) -> Any:
        texts = {"old": MODEL, "new": head_model, "ov": OVERLAYS}
        pinned = {"m/model.json": "old", "m/overlays.json": "ov"}
        head = {"m/overlays.json": "ov"}
        if head_model is not None:
            head["m/model.json"] = "new"
        kit = kit_moves.KitPins(
            KIT, {PIN: set(pinned)}, successors={PIN: list(selections)}
        )
        same = kit_moves.selections_unchanged(
            kit, head, {PIN: pinned}, lambda blob: json.dumps(texts[blob])
        )
        return kit_moves.match_kit_move(
            kit, HEAD, head, {PIN: pinned}, ["r"], same=same
        )

    def test_a_change_beside_the_selection_is_no_kit_move(self) -> None:
        assert self.finding(edited(bit2={"serve": {"chunk": 64}})) is None

    def test_a_change_to_a_selection_or_its_removal_is_a_kit_move(self) -> None:
        choice = ManifestSuccessor(model="m", variant="bit2", nodes=1)
        for model, selections in (
            (edited(k4={"serve": {"chunk": 64}}), (SELECTION,)),
            (edited(bit2={"serve": {"chunk": 64}}), (SELECTION, choice)),
            (None, (SELECTION,)),
        ):
            found = self.finding(model, selections)
            assert found is not None
            assert any("m/model.json" in line for line in found.changed_files)

    def test_an_unreadable_definition_is_judged_alone(self) -> None:
        # One model's broken head definition leaves the others' judgement standing.
        beside = edited(bit2={"serve": {"chunk": 64}})
        other = SELECTION.model_copy(update={"model": "n"})
        pinned = {f"{m}/{f}": f for m in "mn" for f in ("model.json", "overlays.json")}
        for broken in ("{", {**MODEL, "variants": None}, {"variants": []}):
            texts = {"model.json": MODEL, "overlays.json": OVERLAYS, "beside": beside}
            texts["broken"] = broken
            head = {**pinned, "m/model.json": "broken", "n/model.json": "beside"}
            kit = kit_moves.KitPins(
                KIT, {PIN: set(pinned)}, successors={PIN: [SELECTION, other]}
            )
            same = kit_moves.selections_unchanged(
                kit,
                head,
                {PIN: pinned},
                lambda blob, texts=texts: (
                    t if isinstance(t := texts[blob], str) else json.dumps(t)
                ),
            )
            assert same == {(PIN, "n/model.json"), (PIN, "n/overlays.json")}

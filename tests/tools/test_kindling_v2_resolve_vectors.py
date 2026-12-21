"""The port of tesserax's resolver (``kindling_v2``) against the creator's own vectors.

``tests/fixtures/tessera-resolve-vectors-d59e5cad.json`` is tessera's
``frontend/recipe/src/resolve-vectors.json`` byte for byte (git blob ``d59e5cad``, at
v0.8.15, the first release whose resolver ends an overlay walk at a retired node). Each
vector names a model, its overlays and a machine, and expects the variant, the rungs and
the flat recipe the resolver chose; the port, given that choice, must build the same
recipe (less the KV numbers, which a recipe passes itself).

Run: the cuda ``sm_121`` vectors with a choice (the DGX Spark path) and
``retired-overlay-node-skipped`` (its ``sm_12*`` node is retired, so the walk ends there
on a Spark too). Not run: ``scoped-component-override``, which plugs in a second overlay
document (the kits ship one ``overlays.json``) and whose scoped ``components`` override
the port carries in ``identity`` rather than applies (tesserax applies it from v0.8.15).
"""

from __future__ import annotations

import json
from typing import Any

import pytest
from repo_root import ROOT

from recipe_tooling import kindling_v2
from recipe_tooling.vendored_manifest import ManifestSuccessor

VECTORS = json.loads(
    (ROOT / "tests/fixtures/tessera-resolve-vectors-d59e5cad.json").read_text()
)
KV_NUMBERS = ("kv_dtype", "slots", "kv_cache_tokens", "max_model_len")


def spark_vectors() -> list[dict[str, Any]]:
    return [
        v
        for v in VECTORS["vectors"]
        if v["expect"].get("chosen")
        and len(v["overlay_refs"]) == 1
        and (
            (v["machine"]["backend"], v["machine"]["device_arch"]) == ("cuda", "sm_121")
            or v["id"] == "retired-overlay-node-skipped"
        )
    ]


@pytest.mark.parametrize("vector", spark_vectors(), ids=lambda v: v["id"])
def test_the_port_builds_the_recipe_the_resolver_chose(vector, monkeypatch):
    machine = vector["machine"]
    monkeypatch.setattr(kindling_v2, "BACKEND", machine["backend"])
    monkeypatch.setattr(kindling_v2, "ARCH", machine["device_arch"])
    monkeypatch.setattr(kindling_v2, "MULTI_NODE_FABRIC", machine.get("fabric"))
    chosen = vector["expect"]["chosen"]
    selection = ManifestSuccessor(
        model=vector["model_ref"],
        variant=chosen["variant"],
        components=chosen["components"],
        nodes=machine["nodes"],
    )
    (overlays,) = (VECTORS["overlays"][ref] for ref in vector["overlay_refs"])
    expected = json.loads(json.dumps(chosen["recipe"]))
    for key in KV_NUMBERS:
        expected["serve"].pop(key, None)
    model = VECTORS["models"][vector["model_ref"]]
    assert kindling_v2.flat_recipe(model, overlays, selection) == expected


def test_the_spark_path_and_a_retired_node_are_covered():
    assert {v["id"] for v in spark_vectors()} >= {
        "multinode-measured-scoped-kv",
        "retired-overlay-node-skipped",
    }

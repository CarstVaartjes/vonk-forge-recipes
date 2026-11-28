"""A gr8 recipe lists every width file its exlr8 manifest reads, for every VARIANT it can start."""

import json
import re

import pytest
from repo_root import ROOT

# manifest content sha256 -> {"layers_by_width": {width: [[first, last], ...]}}. Read from each manifest's
# layers.N.{gate,up,down,shared}: the shared expert counts, it is held at its own width (bit225 keeps it at 4
# on layers 3-77). null: the manifest names no numeric k-width files (DeepSeek mxfp4/fp8) or is gated upstream.
TABLE = json.loads((ROOT / "tests/recipes/gr8_manifest_widths.json").read_text())
RECIPES = sorted(
    p for p in (ROOT / "recipes").glob("*exlr8*gr8*.json")
)


def _variants(recipe):
    env = {e["name"]: e["value"] for e in recipe["runtime"]["environment"]}
    found = {env.get("VARIANT")}
    for option in recipe.get("options", []):
        for choice in option.get("choices", []):
            found.add((choice.get("env") or {}).get("VARIANT"))
    return {re.sub(r"^.*exlr8-manifest-|\.json$", "", v) for v in found if v}


@pytest.mark.parametrize("path", RECIPES, ids=lambda p: p.stem)
def test_recipe_lists_every_width_file_its_manifest_reads(path):
    recipe = json.loads(path.read_text())
    variants = _variants(recipe)
    for entry in recipe["models"]:
        model = json.loads((ROOT / "models" / f"{entry['model']['slug']}.json").read_text())
        by_id = {f["id"]: f for f in model["files"]}
        have = {by_id[f["file_id"]]["path"] for f in entry["files"]}
        manifests = {
            by_id[f["file_id"]]["path"]: by_id[f["file_id"]]["sha256"]
            for f in entry["files"]
            if by_id[f["file_id"]]["path"].startswith("manifests/exlr8-manifest-")
        }
        if not manifests:
            continue
        for variant in sorted(variants):
            name = f"manifests/exlr8-manifest-{variant}.json"
            assert name in manifests, f"{path.name}: VARIANT {variant} has no manifest file in the recipe"
            known = TABLE.get(manifests[name])
            assert known is not None and "layers_by_width" in known, (
                f"{path.name}: add manifest {name} ({manifests[name]}) to tests/recipes/gr8_manifest_widths.json"
            )
            for width, spans in (known["layers_by_width"] or {}).items():
                needed = {
                    f"experts/exlr8-layer-{layer:03d}.k{width}.safetensors"
                    for first, last in spans
                    for layer in range(first, last + 1)
                }
                missing = sorted(needed - have)
                assert not missing, f"{path.name} {variant}: manifest reads files the recipe omits: {missing[:3]}"

"""An added Recipe description must not repeat the recipe's own kit commit; other hex ids are fine."""

from __future__ import annotations

import json
from pathlib import Path

from recipe_tooling.checks import display_pins as guard

KIT = "fda20c0526e387da1446c8880a69cbda227fc851"
NAME = "display/recipes/a.json"


def _root(tmp_path: Path, text: str) -> str:
    recipe = {
        "provenance": {"source_reference": f"https://github.com/o/r/tree/{KIT}"},
        "execution": {"build": {"context": {"path": "adapters/a"}}},
    }
    (tmp_path / "recipes").mkdir()
    (tmp_path / "recipes/a.json").write_text(json.dumps(recipe), encoding="utf-8")
    (tmp_path / "display/recipes").mkdir(parents=True)
    line = f'  "description": "{text}",\n'
    (tmp_path / NAME).write_text(line, encoding="utf-8")
    return f"+++ b/{NAME}\n@@ -0,0 +1 @@\n+{line}"


def test_description_repeating_the_kit_commit_is_refused(tmp_path: Path) -> None:
    diff = _root(tmp_path, f"Kit at {KIT[:8]}.")
    assert [p.split(":")[:2] for p in guard.check(tmp_path, diff)] == [[NAME, "1"]]


def test_model_revision_and_operation_id_are_accepted(tmp_path: Path) -> None:
    diff = _root(tmp_path, "Model revision 84b2e312, operation 3f9c1a7b2e.")
    assert guard.check(tmp_path, diff) == []


def test_description_repeating_an_also_commit_is_refused(tmp_path: Path) -> None:
    also = "6061fa89a34d2a245bc4a230f04948f312347a5e"
    diff = _root(tmp_path, f"Kit at {also[:7]}.")
    (tmp_path / "adapters/a").mkdir(parents=True)
    manifest = {"also": [{"commit": also, "repo": "o/r", "files": ["x"]}]}
    (tmp_path / "adapters/a" / guard.MANIFEST).write_text(
        json.dumps(manifest), encoding="utf-8"
    )
    assert [p.split(":")[:2] for p in guard.check(tmp_path, diff)] == [[NAME, "1"]]

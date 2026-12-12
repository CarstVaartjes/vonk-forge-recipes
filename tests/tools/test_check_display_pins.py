"""An added Recipe display description must not pin a git commit sha; old lines and Model display are not judged."""

from __future__ import annotations

from pathlib import Path

from recipe_tooling.checks import display_pins as guard


def _diff(name: str, text: str) -> str:
    return f'+++ b/{name}\n@@ -0,0 +1 @@\n+  "description": "{text}",\n'


def _write(root: Path, name: str, text: str) -> None:
    (root / name).parent.mkdir(parents=True, exist_ok=True)
    (root / name).write_text(f'  "description": "{text}",\n', encoding="utf-8")


def test_added_recipe_description_with_a_commit_is_refused(tmp_path: Path) -> None:
    name = "display/recipes/a.json"
    _write(tmp_path, name, "vLLM at commit 8f5cb8cf of the fork.")
    problems = guard.check(
        tmp_path, _diff(name, "vLLM at commit 8f5cb8cf of the fork.")
    )
    assert [p.split(":")[:2] for p in problems] == [[name, "1"]]


def test_versions_words_and_model_display_are_accepted(tmp_path: Path) -> None:
    recipe = "display/recipes/a.json"
    text = "vLLM v0.71 with deadbeef-free 12345678 digits, fp8 and a1b2c3."
    _write(tmp_path, recipe, text)
    assert guard.check(tmp_path, _diff(recipe, text)) == []
    models = "display/models/a.json"
    _write(tmp_path, models, "Immutable public snapshot at 3037e66b.")
    assert (
        guard.check(tmp_path, _diff(models, "Immutable public snapshot at 3037e66b."))
        == []
    )

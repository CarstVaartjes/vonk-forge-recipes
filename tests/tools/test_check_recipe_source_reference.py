"""A changed recipe whose source_reference the drift watcher cannot pin fails; others pass."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from recipe_tooling.added_lines import changed_recipes
from recipe_tooling.checks import recipe_source_reference as guard

SHA = "a" * 40


def _recipes(root: Path, references: dict[str, str | None]) -> list[str]:
    (root / "recipes").mkdir()
    for slug, reference in references.items():
        provenance = {} if reference is None else {"source_reference": reference}
        (root / "recipes" / f"{slug}.json").write_text(
            json.dumps({"provenance": provenance})
        )
    return [f"recipes/{slug}.json" for slug in references]


@pytest.mark.parametrize(
    "reference",
    [
        f"https://huggingface.co/o/r/tree/{SHA}",
        f"https://huggingface.co/o/r/resolve/{SHA}/model.bin",
        f"https://github.com/o/r/tree/{SHA}",
        f"https://github.com/o/r/commit/{SHA}",
        f"https://github.com/o/r/blob/{SHA}/README.md",
        None,
    ],
)
def test_a_pinned_or_absent_reference_passes(tmp_path: Path, reference: str) -> None:
    names = _recipes(tmp_path, {"a": reference})
    assert guard.problems(changed_recipes("\n".join(names), tmp_path), tmp_path) == []


@pytest.mark.parametrize(
    "reference",
    [
        f"https://huggingface.co/o/r/blob/{SHA}/README.md",
        "https://huggingface.co/o/r",
        "https://unsloth.ai/docs/models/qwen",
    ],
)
def test_a_reference_the_watcher_cannot_pin_fails(
    tmp_path: Path, reference: str
) -> None:
    names = _recipes(tmp_path, {"a": reference})
    found = guard.problems(changed_recipes("\n".join(names), tmp_path), tmp_path)
    assert [line.split(":")[0] for line in found] == ["recipes/a.json"]


def test_only_the_changed_recipes_are_judged(tmp_path: Path) -> None:
    names = _recipes(tmp_path, {"old": "https://unsloth.ai/docs/x", "new": None})
    changed = tmp_path / "changed.txt"
    changed.write_text(names[1] + "\n")
    assert guard.main(["--root", str(tmp_path), "--paths-from", str(changed)]) == 0
    assert guard.main(["--root", str(tmp_path), "--all"]) == 1

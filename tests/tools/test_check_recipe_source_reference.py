"""A changed recipe whose source_reference the drift watcher cannot pin fails; others pass."""

from __future__ import annotations

from pathlib import Path

from repo_root import ROOT

from recipe_tooling.checks import recipe_source_reference as guard
from recipe_tooling.qualification.documents import recipe

SHA = "a" * 40
SLUG = "agents-a1-nvfp4-r0b0tlab-vllm-single"


def _library(tmp_path: Path, **references: str) -> list[str]:
    """Copies of one real recipe, each with its own source_reference."""
    (tmp_path / "recipes").mkdir()
    (tmp_path / "models").symlink_to(ROOT / "models")
    original = recipe(SLUG)
    for name, reference in references.items():
        provenance = original.provenance.model_copy(
            update={"source_reference": reference}
        )
        copy = original.model_copy(update={"provenance": provenance})
        (tmp_path / "recipes" / f"{name}.json").write_text(copy.model_dump_json())
    return [f"recipes/{name}.json" for name in references]


def test_a_pinned_reference_passes(tmp_path: Path) -> None:
    names = _library(tmp_path, a=f"https://huggingface.co/o/r/tree/{SHA}")
    assert guard.problems(names, tmp_path) == []


def test_a_reference_the_watcher_cannot_pin_fails(tmp_path: Path) -> None:
    names = _library(tmp_path, a=f"https://huggingface.co/o/r/blob/{SHA}/README.md")
    found = guard.problems(names, tmp_path)
    assert [line.split(":")[0] for line in found] == ["recipes/a.json"]


def test_only_the_changed_recipes_are_judged(tmp_path: Path) -> None:
    _library(
        tmp_path,
        old="https://unsloth.ai/docs/x",
        new=f"https://github.com/o/r/tree/{SHA}",
    )
    changed = tmp_path / "changed.txt"
    arguments = ["--root", str(tmp_path), "--paths-from", str(changed)]
    changed.write_text("recipes/new.json\nREADME.md\n")
    assert guard.main(arguments) == 0
    changed.write_text("recipes/old.json\n")
    assert guard.main(arguments) == 1

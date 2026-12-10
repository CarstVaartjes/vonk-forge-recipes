"""A changed recipe the platform's compiler refuses fails; the platform's list is never copied here."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from repo_root import ROOT

from recipe_tooling import recipe_tools
from recipe_tooling.checks import platform_runtime as guard
from vonk_forge_contracts import RecipeDefinition


def _recipe_with_options() -> str:
    for path in sorted((ROOT / "recipes").glob("*.json")):
        if '"options": [\n' in path.read_text(encoding="utf-8"):
            return path.stem
    raise AssertionError("no recipe has options")


def test_each_option_choice_is_compiled_and_a_refusal_names_it() -> None:
    slug = _recipe_with_options()
    seen: list[RecipeDefinition] = []

    def policy(document: RecipeDefinition) -> None:
        seen.append(document)
        if len(seen) == 2:
            raise ValueError("platform-owned: X")

    found = guard.problems([slug], ROOT, policy)
    assert len(found) == 1
    assert found[0].startswith(f"recipes/{slug}.json:")
    assert "platform-owned: X" in found[0]
    assert "[" in found[0]
    assert len(seen) == 2  # the default, then the first choice, where it stopped


def test_the_platform_policy_is_imported_from_the_bundle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    package = tmp_path / "control/src/vonk_control/harnesses"
    package.mkdir(parents=True)
    (package.parent / "__init__.py").write_text("")
    (package / "__init__.py").write_text("")
    (package / "canonical.py").write_text("def validate_runtime_policy(recipe): ...\n")
    (tmp_path / "agent_protocol/src").mkdir(parents=True)
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setattr(sys, "modules", dict(sys.modules))
    policy = guard.platform_policy(tmp_path)
    assert policy.__module__ == "vonk_control.harnesses.canonical"


def _names(tmp_path: Path, *names: str) -> Path:
    path = tmp_path / "changed.txt"
    path.write_text("\n".join(names) + "\n")
    return path


def test_a_change_without_recipes_fetches_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fetched(*_: object) -> None:
        raise AssertionError("fetched")

    monkeypatch.setattr(recipe_tools, "obtain", fetched)
    changed = _names(tmp_path, "docs/x.md", "recipes/missing.json")
    assert guard.main(["--root", str(ROOT), "--paths-from", str(changed)]) == 0


@pytest.mark.parametrize(
    ("error", "code"),
    [
        (recipe_tools.Unreachable("offline"), 0),
        (recipe_tools.Refused("bad digest"), 1),
    ],
)
def test_an_unreachable_channel_is_visible_and_a_refused_bundle_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    error: Exception,
    code: int,
) -> None:
    def obtain(*_: object) -> None:
        raise error

    monkeypatch.setattr(recipe_tools, "obtain", obtain)
    slug = _recipe_with_options()
    changed = _names(tmp_path, f"recipes/{slug}.json")
    arguments = ["--root", str(ROOT), "--paths-from", str(changed)]
    assert guard.main([*arguments, "--cache", str(tmp_path / "cache")]) == code
    assert capsys.readouterr().out.strip()

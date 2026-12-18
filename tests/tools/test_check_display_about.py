from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from repo_root import ROOT

from recipe_tooling.checks import display_about
from recipe_tooling.library_checks import recipe_creator, source_owner
from vonk_forge_contracts import RecipeDefinition, RecipeDisplay

EXAMPLES = ROOT / "contracts/src/vonk_forge_contracts/examples"
# The example recipe's own slug: its file is named after it, as in the library.
RECIPE = "recipes/synthetic-tiny-build.json"
DISPLAY = "display/recipes/synthetic-tiny-build.json"
ABOUT = {
    "summary": "A plain explanation of what this choice is, for a person choosing.",
    "sources": ["https://example.org/readme"],
}
CREATOR = {
    "kind": "creator-display", "slug": "demo", "title": "Demo",
    "homepage": "https://github.com/Demo", "owners": ["github.com/demo"],
    "about": ABOUT,
}  # fmt: skip
FAMILY = {
    "kind": "family-display", "slug": "glm", "title": "GLM", "about": ABOUT,
    "lines": [{"slug": "glm", "title": "GLM",
               "models": [{"slug": "glm-5-3", "title": "GLM 5.3"}]}],
}  # fmt: skip


def _write(root: Path, name: str, document: dict[str, Any]) -> None:
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document), encoding="utf-8")


def _example(name: str) -> dict[str, Any]:
    document: dict[str, Any] = json.loads((EXAMPLES / name).read_text())
    return document


def _library(tmp_path: Path) -> Path:
    """One vLLM recipe from github.com/demo, explained completely."""

    recipe = _example("recipe-source-build.json")
    recipe["provenance"]["source_reference"] = (
        "https://github.com/Demo/recipes/tree/main"
    )
    _write(tmp_path, RECIPE, recipe)
    _write(tmp_path, DISPLAY, _example("recipe-display-source-build.json"))
    _write(
        tmp_path,
        "display/engines/vllm.json",
        {"kind": "engine-display", "slug": "vllm", "title": "vLLM",
         "homepage": "https://github.com/vllm-project/vllm", "about": ABOUT},
    )  # fmt: skip
    _write(tmp_path, "display/creators/demo.json", CREATOR)
    _write(tmp_path, "display/families/glm.json", FAMILY)
    return tmp_path


def test_a_fully_explained_library_passes(tmp_path: Path) -> None:
    assert display_about.check(_library(tmp_path)) == []


@pytest.mark.parametrize(
    ("remove", "named"),
    [
        ("display/engines/vllm.json", "display/engines/vllm.json"),
        ("display/creators/demo.json", "github.com/demo"),
    ],
)
def test_an_unexplained_engine_or_creator_fails(
    tmp_path: Path, remove: str, named: str
) -> None:
    root = _library(tmp_path)
    (root / remove).unlink()

    (problem,) = display_about.check(root)

    assert RECIPE in problem
    assert named in problem


def test_only_the_changed_recipes_and_families_are_judged(tmp_path: Path) -> None:
    root = _library(tmp_path)
    (root / "display/engines/vllm.json").unlink()

    assert display_about.check(root, ["README.md"]) == []
    assert display_about.check(root, [RECIPE]) != []


def test_a_display_origin_names_the_account_its_creator_must_claim(
    tmp_path: Path,
) -> None:
    root = _library(tmp_path)
    display = {**_example("recipe-display-source-build.json"),
               "origin": "https://github.com/Other/recipe"}  # fmt: skip
    _write(root, DISPLAY, display)

    (problem,) = display_about.check(root, [DISPLAY])

    assert RECIPE in problem
    assert "github.com/other" in problem


@pytest.mark.parametrize(
    ("origin", "creator"),
    [(None, "demo"), ("https://github.com/Other/recipe", "other")],
)
def test_the_creator_claims_the_origin_else_the_source_reference_account(
    origin: str | None, creator: str
) -> None:
    recipe = _example("recipe-source-build.json")
    recipe["provenance"]["source_reference"] = "https://github.com/Demo/kit/tree/abc"
    display = {**_example("recipe-display-source-build.json"), "origin": origin}
    claims = {"github.com/demo": "demo", "github.com/other": "other"}

    assert (
        recipe_creator(
            RecipeDefinition.model_validate(recipe),
            RecipeDisplay.model_validate(display),
            claims,
        )
        == creator
    )


def test_a_family_without_about_fails(tmp_path: Path) -> None:
    root = _library(tmp_path)
    _write(root, "display/families/glm.json", {**FAMILY, "about": None})

    (problem,) = display_about.check(root)

    assert "display/families/glm.json" in problem


def test_an_account_claimed_twice_fails(tmp_path: Path) -> None:
    root = _library(tmp_path)
    _write(root, "display/creators/other.json", {**CREATOR, "slug": "other"})

    problems = display_about.check(root)

    assert problems
    assert all("github.com/demo" in problem for problem in problems)


@pytest.mark.parametrize(
    ("reference", "owner"),
    [
        ("https://github.com/NVIDIA/dgx-spark-playbooks/tree/abc", "github.com/nvidia"),
        ("https://raw.githubusercontent.com/eugr/x/abc/README.md", "github.com/eugr"),
        (
            "https://huggingface.co/Qwen/Qwen-Image/blob/abc/README.md",
            "huggingface.co/qwen",
        ),
        ("https://huggingface.co/spaces/Org/demo", "huggingface.co/org"),
        ("https://gitlab.com/someone/repo", None),
    ],
)
def test_source_owner_is_the_host_qualified_lower_case_account(
    reference: str, owner: str | None
) -> None:
    assert source_owner(reference) == owner

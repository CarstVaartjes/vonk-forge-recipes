from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from repo_root import ROOT

from recipe_tooling.checks import display_about
from recipe_tooling.library_checks import source_owner

EXAMPLES = ROOT / "contracts/src/vonk_forge_contracts/examples"
ABOUT = {
    "summary": "A plain explanation of what this choice is, for a person choosing.",
    "sources": ["https://example.org/readme"],
}


def _write(root: Path, name: str, document: dict[str, Any]) -> None:
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document), encoding="utf-8")


def _library(tmp_path: Path) -> Path:
    """One vLLM recipe from github.com/demo, explained completely."""

    recipe = json.loads((EXAMPLES / "recipe-source-build.json").read_text())
    recipe["provenance"]["source_reference"] = (
        "https://github.com/Demo/recipes/tree/main"
    )
    _write(tmp_path, "recipes/demo.json", recipe)
    _write(
        tmp_path,
        "display/engines/vllm.json",
        {"kind": "engine-display", "slug": "vllm", "title": "vLLM",
         "homepage": "https://github.com/vllm-project/vllm", "about": ABOUT},
    )  # fmt: skip
    _write(
        tmp_path,
        "display/creators/demo.json",
        {"kind": "creator-display", "slug": "demo", "title": "Demo",
         "homepage": "https://github.com/Demo", "owners": ["github.com/demo"],
         "about": ABOUT},
    )  # fmt: skip
    _write(
        tmp_path,
        "display/families/glm.json",
        {"kind": "family-display", "slug": "glm", "title": "GLM", "about": ABOUT,
         "lines": [{"slug": "glm", "title": "GLM",
                    "models": [{"slug": "glm-5-3", "title": "GLM 5.3"}]}]},
    )  # fmt: skip
    return tmp_path


def test_a_fully_explained_library_passes(tmp_path: Path) -> None:
    assert display_about.check(_library(tmp_path)) == []


@pytest.mark.parametrize(
    ("remove", "expected"),
    [
        ("display/engines/vllm.json", "engine 'vllm' has no display/engines/vllm.json"),
        ("display/creators/demo.json", "source account github.com/demo is in no"),
    ],
)
def test_an_unexplained_engine_or_creator_fails(
    tmp_path: Path, remove: str, expected: str
) -> None:
    root = _library(tmp_path)
    (root / remove).unlink()

    (problem,) = display_about.check(root)

    assert expected in problem


def test_only_the_changed_recipes_and_families_are_judged(tmp_path: Path) -> None:
    root = _library(tmp_path)
    (root / "display/engines/vllm.json").unlink()

    assert display_about.check(root, ["README.md"]) == []
    assert display_about.check(root, ["recipes/demo.json"]) != []


def test_a_family_without_about_fails(tmp_path: Path) -> None:
    root = _library(tmp_path)
    path = root / "display/families/glm.json"
    family = json.loads(path.read_text())
    del family["about"]
    path.write_text(json.dumps(family))

    assert display_about.check(root) == ["display/families/glm.json: no about"]


def test_an_account_claimed_twice_fails(tmp_path: Path) -> None:
    root = _library(tmp_path)
    creator = json.loads((root / "display/creators/demo.json").read_text())
    _write(root, "display/creators/other.json", {**creator, "slug": "other"})

    problems = display_about.check(root)

    assert any("claimed by creators demo and other" in p for p in problems)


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

"""Repo-wide guard: job recipe runtime arguments satisfy required adapter CLI flags."""

from __future__ import annotations

import ast
import re
from pathlib import Path

from repo_root import ROOT

from recipe_tooling.qualification import documents
from vonk_forge_contracts.recipe import RecipeDefinition, RecipeJobSettings

RECIPES = ROOT / "recipes"
# Flags injected by the Vonk job runner at container start rather than declared in runtime.arguments.
RUNTIME_INJECTED_FLAGS = frozenset({"output-dir"})
ENTRYPOINT_ARG_PATTERN = re.compile(r"/opt/vonk/source/([A-Za-z0-9_]+\.py)")
DOCKERFILE_EXEC_PATTERN = re.compile(
    r"exec python3?\s+(?:[A-Za-z0-9_./-]+/)?([A-Za-z0-9_]+\.py)"
)
FALLBACK_ENTRYPOINTS = ("run.py", "job.py", "vllm_omni_job.py")


def _find_entrypoint_script(recipe: RecipeDefinition) -> Path | None:
    build = recipe.execution.build
    ctx = ROOT / build.context.path
    dockerfile = ROOT / build.dockerfile
    runtime = recipe.runtime

    for item in runtime.arguments:
        if item.name == "entrypoint" and isinstance(item.value, str):
            match = ENTRYPOINT_ARG_PATTERN.search(item.value)
            if match:
                candidate = ctx / match.group(1)
                if candidate.is_file():
                    return candidate

    if dockerfile.is_file():
        df_text = dockerfile.read_text(encoding="utf-8")
        for match in DOCKERFILE_EXEC_PATTERN.finditer(df_text):
            candidate = ctx / match.group(1)
            if candidate.is_file():
                return candidate

    for name in FALLBACK_ENTRYPOINTS:
        candidate = ctx / name
        if candidate.is_file():
            return candidate
    return None


def _required_cli_flags(script: Path) -> set[str]:
    tree = ast.parse(script.read_text(encoding="utf-8"), filename=str(script))
    flags: set[str] = set()
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "add_argument"
            and any(
                kw.arg == "required"
                and isinstance(kw.value, ast.Constant)
                and kw.value.value is True
                for kw in node.keywords
            )
        ):
            for arg in node.args:
                if (
                    isinstance(arg, ast.Constant)
                    and isinstance(arg.value, str)
                    and arg.value.startswith("--")
                ):
                    flags.add(arg.value[2:])
    return flags


def _missing_flags(recipe: RecipeDefinition) -> tuple[Path, list[str]] | None:
    script = _find_entrypoint_script(recipe)
    if script is None:
        return None
    runtime = recipe.runtime
    declared = {item.name for item in runtime.arguments}
    entrypoint_flags = {
        token.lstrip("-").split("=", 1)[0]
        for token in runtime.entrypoint
        if token.startswith("--")
    }
    missing = sorted(
        _required_cli_flags(script)
        - declared
        - entrypoint_flags
        - RUNTIME_INJECTED_FLAGS
    )
    return (script, missing)


def test_every_job_recipe_declares_required_adapter_flags() -> None:
    failures: list[str] = []
    checked = 0
    for path in sorted(RECIPES.glob("*.json")):
        recipe = documents.recipe(path.stem)
        if not isinstance(recipe.settings, RecipeJobSettings):
            continue
        result = _missing_flags(recipe)
        if result is None:
            continue
        checked += 1
        script, missing = result
        if missing:
            rel_script = script.relative_to(ROOT)
            failures.append(f"{path.stem} ({rel_script}): missing {missing}")
    assert checked > 0
    assert not failures, (
        "job recipes missing required adapter CLI flags:\n" + "\n".join(failures)
    )

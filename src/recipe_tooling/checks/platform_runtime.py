"""Refuse a changed recipe whose runtime the dev platform's compiler would refuse.

The platform owns the variables a recipe may not set: the writable-path variables
(``TILELANG_CACHE_DIR``, ``FLASHINFER_WORKSPACE_BASE``, the home and cache roots), the
telemetry switches (``VLLM_NO_USAGE_STATS``, ``DO_NOT_TRACK``) and the fabric variables
(``NCCL_IB_HCA``). Its list lives only in the platform (``vonk_control.runtime.writable_paths``
and ``vonk_control.harnesses.canonical``), so this check does not copy it: it fetches the
dev channel's signed recipe-tools bundle (``recipe_tooling.recipe_tools``, verified once at
ingress and cached by digest) and runs the platform's own ``validate_runtime_policy`` on each
changed recipe, at its default choices and at every single option choice, the first
steps of the platform validator's own runtime check.

Judged: the recipes named by ``--paths-from FILE`` (every recipe with ``--all``); a change
that touches no recipe fetches nothing. ``--platform-root DIR`` names an extracted bundle
(or a forge checkout) instead. When the channel does not answer and no verified bundle is
cached, the check says so and passes: the dev leg of platform-validate.yml judges the same
rule on every pull request. A bundle that fails verification fails the check.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

from recipe_tooling import recipe_tools
from recipe_tooling.added_lines import changed_recipes
from recipe_tooling.paths import REPO_ROOT
from recipe_tooling.qualification.documents import recipe
from vonk_forge_contracts import RecipeDefinition

CHANNEL = "dev"
DEFAULT_CACHE = Path.home() / ".cache" / "vonk-forge-recipes" / "recipe-tools"

type Policy = Callable[[RecipeDefinition], object]


def platform_root(cache: Path) -> Path | None:
    """The extracted dev bundle, fetched and verified into ``cache``; None when unreachable."""

    bundle = cache / CHANNEL
    try:
        got = recipe_tools.obtain(
            CHANNEL,
            recipe_tools.channel_fetch(CHANNEL),
            recipe_tools.attestation_verify,
            bundle,
        )
    except recipe_tools.Unreachable as error:
        print(f"the {CHANNEL} channel did not answer and no bundle is cached: {error}")
        return None
    if got.pointer is None:
        return None
    extracted = cache / f"{CHANNEL}-platform" / got.pointer.sha256
    if not extracted.is_dir():
        shutil.rmtree(extracted.parent, ignore_errors=True)  # newest bundle only
        recipe_tools.extract(bundle, got.pointer, extracted)
    return extracted


def platform_policy(root: Path) -> Policy:
    """The platform's ``validate_runtime_policy``, imported from ``root``."""

    for source in (root / "control" / "src", root / "agent_protocol" / "src"):
        if str(source) not in sys.path:
            sys.path.insert(0, str(source))
    from vonk_control.harnesses.canonical import (  # noqa: PLC0415 - from the platform bundle put on sys.path above
        validate_runtime_policy,
    )

    return validate_runtime_policy


def problems(slugs: list[str], root: Path, policy: Policy) -> list[str]:
    found: list[str] = []
    for slug in slugs:
        document = recipe(slug, root)
        every_choice: list[dict[str, str]] = [{}] + [
            {option.name: choice.value}
            for option in document.options
            for choice in option.choices
        ]
        for choices in every_choice:
            try:
                policy(document.with_option_choices(choices))
            except ValueError as error:  # HarnessCompileError is one
                chosen = ", ".join(f"{k}={v}" for k, v in choices.items())
                found.append(
                    f"recipes/{slug}.json: the platform refuses the runtime"
                    f"{f' [{chosen}]' if chosen else ''}: {error}"
                )
                break
    return found


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--paths-from", type=Path, help="changed paths, one per line")
    source.add_argument("--all", action="store_true", help="judge every recipe")
    parser.add_argument("--platform-root", type=Path, help="an extracted bundle")
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--root", type=Path, default=REPO_ROOT)
    arguments = parser.parse_args(argv)
    root = arguments.root
    if arguments.all:
        names = "\n".join(
            f"recipes/{p.name}" for p in (root / "recipes").glob("*.json")
        )
    else:
        names = arguments.paths_from.read_text(encoding="utf-8")
    slugs = [path.stem for path in changed_recipes(names, root)]
    if not slugs:
        return 0
    try:
        platform = arguments.platform_root or platform_root(arguments.cache)
    except (recipe_tools.Refused, subprocess.CalledProcessError, OSError) as error:
        print(f"the {CHANNEL} recipe-tools bundle is not verified: {error}")
        return 1
    if platform is None:
        print("platform runtime not judged; platform-validate.yml judges it")
        return 0
    found = problems(slugs, root, platform_policy(platform))
    print("\n".join(found))
    return 1 if found else 0

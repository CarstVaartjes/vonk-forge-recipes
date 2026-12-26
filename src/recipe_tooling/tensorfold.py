"""What a TensorFold version requires of a recipe's launcher, and which version a recipe runs.

The one owner of both rules, for the check (``kit-pins check``) and the refresh:

- 1.3.8 and later refuse ranks on more than one host unless every rank holds the same key;
- 1.4.5 and later refuse to serve a non-loopback ``--host`` without an API key.

A release pin says its version in the Dockerfile. A commit pin (``kit-lock.json``, or the
source the Dockerfile fetches) is looked up in the engine's ``build.zig.zon`` at that commit. An engine inside a creator's image, bundle or
own archive says no version here and is not judged.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from recipe_tooling.build_context import adapter_dockerfiles
from recipe_tooling.kit_pins.model import (
    KitError,
    adapter_of,
    is_outage,
    not_served,
    read_lock,
)
from recipe_tooling.kit_pins.upstream import GitHub
from recipe_tooling.vendored_upstream import MANIFEST
from vonk_forge_contracts import RecipeDefinition

ENGINE = "tensorfold"
RANK_KEY_SINCE = (1, 3, 8)
LOOPBACK_ONLY_SINCE = (1, 4, 5)

RANK_KEY_HELPER = "tensorfold-rank-key"
LOOPBACK_HELPER = "tensorfold-loopback"
RANK_KEY_MARKERS = (RANK_KEY_HELPER, "TF_RANK_SECRET_FILE", "--rank-secret")
LOOPBACK_MARKERS = (LOOPBACK_HELPER, "TENSORFOLD_API_KEY", "--api-key")
#: A creator's own patch may let the engine serve an open listener without a key.
OPEN_LAN = "TENSORFOLD_ALLOW_OPEN_LAN"

RELEASE = re.compile(
    r"TF_VERSION=\"?(?:\$\{TF_VERSION:-)?(\d+\.\d+\.\d+)"
    r"|/TensorFold/releases/download/v(\d+\.\d+\.\d+)/"
)
SOURCE = re.compile(
    r"([\w.-]+/TensorFold)(?:/(?:tar\.gz|archive)/|\s+)([0-9a-f]{40})", re.IGNORECASE
)
PACKAGE = "build.zig.zon"
PACKAGE_VERSION = re.compile(r"^\s*\.version\s*=\s*\"(\d+\.\d+\.\d+)", re.MULTILINE)


def is_engine(repo: str) -> bool:
    """Whether the GitHub ``repo`` is TensorFold or a fork of it."""
    return repo.rsplit("/", 1)[-1].lower() == ENGINE


def _launcher_names(context: Path, markers: tuple[str, ...]) -> bool:
    """Whether a launcher names a marker: a top-level file of the build context, not the
    manifest, a Dockerfile or a shared helper (which name them whether or not one runs)."""
    skipped = {MANIFEST, RANK_KEY_HELPER, LOOPBACK_HELPER}
    return any(
        marker in path.read_text(errors="ignore")
        for path in context.iterdir()
        if path.is_file()
        and path.name not in skipped
        and not path.name.startswith("Dockerfile")
        for marker in markers
    )


def passes_rank_key(context: Path) -> bool:
    """Whether the adapter's launcher hands the engine the ranks' shared key."""
    return _launcher_names(context, RANK_KEY_MARKERS)


def _opens_lan(context: Path, recipe: RecipeDefinition) -> bool:
    """The recipe sets ``OPEN_LAN`` and a patch it builds in adds it: the stock engine has none."""
    return any(
        item.name == OPEN_LAN and item.value == "1"
        for item in recipe.runtime.environment
    ) and any(
        re.search(rf"^\+.*{OPEN_LAN}", patch.read_text(errors="ignore"), re.MULTILINE)
        for patch in context.rglob("*.patch")
    )


def missing(version: str | None, context: Path, document: dict[str, Any]) -> list[str]:
    """What TensorFold ``version`` requires that the launcher of the Recipe ``document`` lacks."""
    parts = (version or "").split(".")
    if len(parts) != 3 or not all(part.isdigit() for part in parts):
        return []
    number = tuple(int(part) for part in parts)
    if number < min(RANK_KEY_SINCE, LOOPBACK_ONLY_SINCE):
        return []
    recipe = RecipeDefinition.model_validate(document)
    if recipe.runtime.engine != ENGINE:
        return []
    found = []
    if (
        number >= RANK_KEY_SINCE
        and recipe.topology.node_count > 1
        and not passes_rank_key(context)
    ):
        found.append(
            f"TensorFold {version} refuses ranks on more than one host without a shared "
            f"key, and the launcher passes none: run the engine through {RANK_KEY_HELPER}"
        )
    if (
        number >= LOOPBACK_ONLY_SINCE
        and not _launcher_names(context, LOOPBACK_MARKERS)
        and not _opens_lan(context, recipe)
    ):
        found.append(
            f"TensorFold {version} refuses to serve a non-loopback --host without an API "
            f"key, and the launcher neither runs it behind {LOOPBACK_HELPER} nor passes one"
        )
    return found


def version_at(github: GitHub, repo: str, commit: str) -> str | None:
    """The engine's version at ``commit``; None for a commit older than its Zig package,
    which is older than both rules. A commit GitHub no longer serves raises."""
    try:
        text = github.read(repo, commit, PACKAGE)
    except KitError as error:
        if not not_served(error):
            raise
        github.resolve(repo, commit)
        return None
    match = PACKAGE_VERSION.search(text)
    if match is None:
        raise KitError(f"{repo}@{commit[:12]}:{PACKAGE} names no version")
    return match[1]


def releases(context: Path) -> set[str]:
    """The release versions the adapter's Dockerfiles pin."""
    return {
        match[1] or match[2]
        for path in adapter_dockerfiles(context)
        for match in RELEASE.finditer(path.read_text(encoding="utf-8"))
    }


def commits(context: Path) -> set[tuple[str, str]]:
    """The engine commits the adapter pins: its kit lock's and those its Dockerfiles fetch."""
    locked = (read_lock(context) or {}).get("dependencies", {}).values()
    return {
        (pin["repo"], pin["commit"])
        for pin in locked
        if pin["datasource"] == "git-ref" and is_engine(pin["repo"])
    } | {
        (match[1], match[2])
        for path in adapter_dockerfiles(context)
        for match in SOURCE.finditer(path.read_text(encoding="utf-8"))
    }


def check(
    root: Path,
    recipes: dict[str, dict[str, Any]],
    github: GitHub,
    notice: Callable[[str], None],
) -> Iterator[str]:
    """Each TensorFold recipe whose launcher lacks what its engine requires.

    A commit that cannot be read (GitHub down, or the repository gone) is a ``notice``, never a problem.
    """
    contexts = {
        slug: context
        for slug, document in recipes.items()
        if (context := adapter_of(root, document)) is not None
    }
    pinned = {slug: commits(context) for slug, context in contexts.items()}

    def look_up(pin: tuple[str, str]) -> str | KitError | RuntimeError | OSError | None:
        try:
            return version_at(github, *pin)
        except (KitError, RuntimeError, OSError) as error:  # incl. UpstreamUnanswered
            return error

    wanted = sorted(set().union(*pinned.values()))
    with ThreadPoolExecutor(max_workers=8) as pool:
        versions = dict(zip(wanted, pool.map(look_up, wanted), strict=True))
    for slug, context in contexts.items():
        found = {*releases(context)}
        for pin in sorted(pinned[slug]):
            version = versions[pin]
            if isinstance(version, Exception):
                if is_outage(version) or not_served(version):
                    notice(f"{slug}: engine version not read this run: {version}")
                else:
                    yield f"{slug}: {version}"
            elif version is not None:
                found.add(version)
        for version in sorted(found):
            yield from (
                f"{slug}: {need}" for need in missing(version, context, recipes[slug])
            )

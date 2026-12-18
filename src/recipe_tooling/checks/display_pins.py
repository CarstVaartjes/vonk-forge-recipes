"""Reject a recipe's own kit or engine commit in added Recipe display text.

A recipe's kit or engine commit has one owner: ``kit-lock.json``, ``vendored-upstream.json`` or the
Dockerfile ``ARG``. A copy in ``display/recipes/<slug>.json`` goes stale when a refresh moves the
pin (it happened in #4104 and #4124). Only a hex word that is a prefix of THAT recipe's own commit
is refused; Model revisions, operation and evidence ids and image digests are different values and
stay allowed.

Only added ``"description"`` lines of ``display/recipes/*.json`` are judged, with the diff given by
``--diff FILE|-``; there is no count and no allowlist.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

from recipe_tooling.added_lines import parse_added, read_diff
from recipe_tooling.build_context import adapter_dockerfiles
from recipe_tooling.kit_pins.model import LOCK, MANIFEST, adapter_of, kit_of
from recipe_tooling.paths import REPO_ROOT

DESCRIPTION = re.compile(r'^\s*"description"\s*:')
WORD = re.compile(r"(?<![\w/.-])[0-9a-f]{7,40}(?![\w/-])")
COMMIT = re.compile(r"^[0-9a-f]{40}$")
ARG_COMMIT = re.compile(r"^\s*ARG\s+\w+=([0-9a-f]{40})\s*$", re.MULTILINE)
ADVICE = (
    "it repeats this recipe's own pinned commit, whose owner is "
    "kit-lock.json / vendored-upstream.json / the Dockerfile ARG"
)


def judged(name: str) -> bool:
    return name.startswith("display/recipes/") and name.endswith(".json")


def _load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def own_commits(root: Path, slug: str) -> set[str]:
    """The kit and engine commits recipe ``slug`` pins."""
    recipe = _load(root / "recipes" / f"{slug}.json")
    found: set[str] = set()
    kit = kit_of(recipe)
    if kit is not None:
        found.add(kit[1])
    adapter = adapter_of(root, recipe)
    if adapter is None:
        return found
    lock = _load(adapter / LOCK)
    found.add(lock.get("kit", {}).get("commit", ""))
    for entry in lock.get("dependencies", {}).values():
        if entry.get("datasource") == "git-ref":
            found.add(entry.get("commit", ""))
    manifest = _load(adapter / MANIFEST)
    found.add(manifest.get("source", {}).get("commit", ""))
    found.update(entry.get("commit", "") for entry in manifest.get("also", []))
    for dockerfile in adapter_dockerfiles(adapter):
        found.update(ARG_COMMIT.findall(dockerfile.read_text(encoding="utf-8")))
    return {commit for commit in found if COMMIT.match(commit)}


def scan(source: str, added: set[int], commits: set[str]) -> list[tuple[int, str]]:
    """Added description lines that carry a prefix of one of ``commits``."""
    hits: list[tuple[int, str]] = []
    for number, line in enumerate(source.splitlines(), 1):
        if number in added and DESCRIPTION.match(line):
            hits.extend(
                (number, word[0])
                for word in WORD.finditer(line)
                if any(commit.startswith(word[0]) for commit in commits)
            )
    return hits


def check(root: Path, diff: str) -> list[str]:
    problems: list[str] = []
    for name, lines in sorted(parse_added(diff, judged).items()):
        if not judged(name):
            continue
        source = (root / name).read_text(encoding="utf-8")
        commits = own_commits(root, Path(name).stem)
        problems.extend(
            f"{name}:{number}: commit {value!r} in display text; {ADVICE}"
            for number, value in scan(source, lines, commits)
        )
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument(
        "--diff",
        required=True,
        help="unified -U0 diff to judge: a file, or - for stdin",
    )
    parser.add_argument("--root", type=Path, default=REPO_ROOT)
    arguments = parser.parse_args(argv)
    problems = check(arguments.root, read_diff(arguments.diff))
    print("\n".join(problems))
    return 1 if problems else 0

"""Reject a pinned git commit sha in added Recipe display text.

A Recipe's upstream commit has one owner: ``kit-lock.json``, ``vendored-upstream.json`` or the
Dockerfile ``ARG``. A sha copied into ``display/recipes/*.json`` text goes stale when a refresh
moves the pin (it happened in #4104 and #4124). Display names the creator's version, or nothing.

Only added ``"description"`` lines of ``display/recipes/*.json`` are judged. ``display/models`` is
out of scope: a Model's revision is part of its identity and its display text may name it
(``snapshot at 3037e66b``). Links in licence and source fields are not text. Only lines added by
the diff given with ``--diff FILE|-`` are checked; there is no count and no allowlist.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

from recipe_tooling.added_lines import parse_added, read_diff
from recipe_tooling.paths import REPO_ROOT

DESCRIPTION = re.compile(r'^\s*"description"\s*:')
# 7-40 hex chars with a digit and a letter, as a whole word (not part of a path, url or name).
SHA = re.compile(
    r"(?<![\w/.-])(?=[0-9a-f]*\d)(?=[0-9a-f]*[a-f])[0-9a-f]{7,40}(?![\w/-])"
)
ADVICE = (
    "the commit lives in kit-lock.json / vendored-upstream.json / the Dockerfile ARG; "
    "name the creator's version or nothing"
)


def judged(name: str) -> bool:
    return name.startswith("display/recipes/") and name.endswith(".json")


def scan(source: str, added: set[int]) -> list[tuple[int, str]]:
    """Added description lines that carry a commit-like sha."""
    hits: list[tuple[int, str]] = []
    for number, line in enumerate(source.splitlines(), 1):
        if number in added and DESCRIPTION.match(line):
            hits.extend((number, match[0]) for match in SHA.finditer(line))
    return hits


def check(root: Path, diff: str) -> list[str]:
    problems: list[str] = []
    for name, lines in sorted(parse_added(diff, judged).items()):
        if not judged(name):
            continue
        source = (root / name).read_text(encoding="utf-8")
        problems.extend(
            f"{name}:{number}: pinned commit {value!r} in display text; {ADVICE}"
            for number, value in scan(source, lines)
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

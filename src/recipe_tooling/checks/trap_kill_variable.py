"""Reject an added test line whose ``trap`` kills one ``"$var"`` (a fake that can orphan its child).

A test fake that starts ``sleep N &``, stores ``nap=$!`` and traps TERM with ``kill "$nap"`` loses a
TERM that lands between the fork and the assignment: ``kill ""`` fails, the fake exits and the
orphaned ``sleep`` holds the test's captured pipes until it ends (the Basalt launcher flake, 2026-12-14).

Only lines added by the diff given with ``--diff FILE|-`` are checked, in ``tests/**/*.py``. A hit is
a line with a ``trap '...'`` (or ``"..."``) action containing ``kill`` of a single variable. There is
no count and no allowlist.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

from recipe_tooling.added_lines import parse_added, read_diff
from recipe_tooling.paths import REPO_ROOT

ROOT = REPO_ROOT

TRAP_KILLS_VARIABLE = re.compile(
    r"""\btrap\s+(?:'[^']*|"[^"]*)\bkill\s+(?:-\w+\s+)?"?\$\{?[A-Za-z_]\w*"""
)
ADVICE = (
    "a TERM between the fork and the assignment leaves the child orphaned: "
    "use `kill $(jobs -p)` plus a bare `wait`, or `exec` the command"
)


def scan(source: str, added: set[int] | None) -> list[int]:
    """Line numbers of added lines whose trap kills one variable (all lines when None)."""
    return [
        number
        for number, line in enumerate(source.splitlines(), 1)
        if (added is None or number in added) and TRAP_KILLS_VARIABLE.search(line)
    ]


def is_test_file(name: str) -> bool:
    return name.startswith("tests/") and name.endswith(".py")


def check(root: Path, diff: str) -> list[str]:
    problems: list[str] = []
    for name, lines in sorted(parse_added(diff, is_test_file).items()):
        if not is_test_file(name):
            continue
        source = (root / name).read_text(encoding="utf-8")
        problems.extend(
            f"{name}:{number}: trap kills one variable; {ADVICE}"
            for number in scan(source, lines)
        )
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument(
        "--diff",
        required=True,
        help="unified -U0 diff to judge: a file, or - for stdin",
    )
    parser.add_argument("--root", type=Path, default=ROOT)
    arguments = parser.parse_args(argv)
    problems = check(arguments.root, read_diff(arguments.diff))
    print("\n".join(problems))
    return 1 if problems else 0

"""Reject an added line whose ``trap`` kills one ``"$var"`` (a script that can orphan its child).

A script that starts ``sleep N &``, stores ``nap=$!`` and traps TERM with ``kill "$nap"`` loses a
TERM that lands between the fork and the assignment: ``kill ""`` fails, the script exits (or a bare
``wait`` hangs) and the orphaned child holds the captured pipes until it ends (the Basalt launcher
flake, 2026-12-14). It covers test fakes and adapter shell launchers alike.

Only lines added by the diff given with ``--diff FILE|-`` are checked, in ``tests/**/*.py`` and in the
shell launchers under ``adapters/`` (files without an extension, and ``*.sh``). A hit is a line with a
``trap '...'`` (or ``"..."``) action containing ``kill`` of a single variable, with any options such as
``-TERM``, ``--`` or ``-s TERM`` before it. A file that ``vendored-upstream.json`` classifies as a
verbatim creator copy is not checked (a refresh cannot edit it). There is no count and no allowlist.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

from recipe_tooling.added_lines import parse_added, read_diff
from recipe_tooling.paths import REPO_ROOT
from recipe_tooling.verbatim_copies import verbatim_copy

ROOT = REPO_ROOT

TRAP_KILLS_VARIABLE = re.compile(
    r"""\btrap\s+(?:'[^']*|"[^"]*)\bkill\s+(?:(?:-\S+|[A-Z]+)\s+)*"?\$\{?[A-Za-z_]\w*"""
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


def is_judged_file(name: str) -> bool:
    """A test module, or a shell launcher under ``adapters/`` (no extension, or ``.sh``)."""
    if name.startswith("tests/"):
        return name.endswith(".py")
    if name.startswith("adapters/"):
        suffix = Path(name).suffix
        return suffix in ("", ".sh")
    return False


def check(root: Path, diff: str) -> list[str]:
    problems: list[str] = []
    for name, lines in sorted(parse_added(diff, is_judged_file).items()):
        if not is_judged_file(name) or verbatim_copy(root, name):
            continue
        source = (root / name).read_text(encoding="utf-8", errors="replace")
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

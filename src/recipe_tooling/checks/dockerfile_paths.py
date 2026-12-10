"""Reject an added ``<directory> / "Dockerfile"`` path in the tooling code.

A recipe builds from ``execution.build.dockerfile``, which may be a named file
(``Dockerfile.fp8-dflash2-c8``), and an adapter may hold several. Code that joins a
directory with the literal ``"Dockerfile"`` silently misses them: the refresh once lost
the kit of five recipes that way and would have left their labels on the old commit.
Take an adapter's Dockerfiles from ``recipe_tooling.build_context.adapter_dockerfiles``
(or the recipe's declared ``dockerfile``) instead.

Only lines added by the diff given with ``--diff FILE|-`` are checked, in
``src/recipe_tooling/**/*.py``; a hit is a ``/`` whose right operand is the string
``"Dockerfile"``. Docstrings, comments and other strings are not code. There is no
count and no allowlist.
"""

from __future__ import annotations

import argparse
import ast
from pathlib import Path

from recipe_tooling.added_lines import parse_added, read_diff
from recipe_tooling.paths import REPO_ROOT

ROOT = REPO_ROOT

ADVICE = (
    "an adapter may build from named Dockerfiles; use "
    "build_context.adapter_dockerfiles(directory) or the recipe's declared dockerfile"
)


def scan(source: str, added: set[int]) -> list[int]:
    """Lines of the ``… / "Dockerfile"`` joins that span an added line."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []  # ruff judges our own files
    hits = {
        node.lineno
        for node in ast.walk(tree)
        if isinstance(node, ast.BinOp)
        and isinstance(node.op, ast.Div)
        and isinstance(node.right, ast.Constant)
        and node.right.value == "Dockerfile"
        and added & set(range(node.lineno, (node.end_lineno or node.lineno) + 1))
    }
    return sorted(hits)


def judged(name: str) -> bool:
    return name.startswith("src/recipe_tooling/") and name.endswith(".py")


def check(root: Path, diff: str) -> list[str]:
    problems: list[str] = []
    for name, lines in sorted(parse_added(diff, judged).items()):
        if not judged(name):
            continue
        source = (root / name).read_text(encoding="utf-8")
        problems.extend(
            f'{name}:{number}: joins a path with "Dockerfile"; {ADVICE}'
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

"""Reject new serial Controller calls in a loop of the sweep (principle 21).

Independent reads fan out: ``spark_sweep.fanout.gather`` runs them at once (bounded by
``READ_LIMIT``) and the caller applies the results in order. A call that cannot fan out
(it writes, or each call depends on the one before) says why with a comment on the
call's own lines or the line directly above it:

    # sequential: every removal edits the one shared sweep profile

Only lines added by the diff given with ``--diff FILE|-`` are checked, in
``spark_sweep/**/*.py``. A hit is an added ``self.vk.run`` / ``self.vk.call`` (any
``<name>.vk.run`` or ``vk.run``) inside a loop (``for``, ``while`` or a comprehension) with
no such comment on the call or the line above it, so one reason never covers a later
call. There is no count and no allowlist.
"""

from __future__ import annotations

import argparse
import ast
import re
from pathlib import Path

from recipe_tooling.added_lines import parse_added, read_diff
from recipe_tooling.paths import REPO_ROOT

ROOT = REPO_ROOT

SEQUENTIAL = re.compile(r"#\s*sequential:\s*\S")
LOOPS = (
    ast.For,
    ast.AsyncFor,
    ast.While,
    ast.ListComp,
    ast.SetComp,
    ast.DictComp,
    ast.GeneratorExp,
)
ADVICE = (
    "read independent things with spark_sweep.fanout.gather and apply in order, "
    "or say why not with '# sequential: <reason>'"
)


def is_controller_call(node: ast.AST) -> bool:
    if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)):
        return False
    owner = node.func.value
    named_vk = (isinstance(owner, ast.Name) and owner.id == "vk") or (
        isinstance(owner, ast.Attribute) and owner.attr == "vk"
    )
    return named_vk and node.func.attr in ("run", "call")


def scan(source: str, added: set[int] | None) -> list[int]:
    """Lines of the Controller calls in loops that are added and not explained."""
    lines = source.splitlines()
    hits: set[int] = set()
    for loop in ast.walk(ast.parse(source)):
        if not isinstance(loop, LOOPS):
            continue
        for call in ast.walk(loop):
            if not is_controller_call(call):
                continue
            assert isinstance(call, ast.Call)
            # A loop wrapped around old calls is new work for them too: the
            # call line itself is unchanged, the loop line is the addition.
            if (
                added is not None
                and call.lineno not in added
                and loop.lineno not in added
            ):
                continue
            span = lines[max(call.lineno - 2, 0) : call.end_lineno]
            if not any(SEQUENTIAL.search(line) for line in span):
                hits.add(call.lineno)
    return sorted(hits)


def judged(name: str) -> bool:
    return name.startswith("spark_sweep/") and name.endswith(".py")


def check(root: Path, diff: str) -> list[str]:
    problems: list[str] = []
    for name, added in sorted(parse_added(diff, judged).items()):
        if not judged(name):
            continue
        source = (root / name).read_text(encoding="utf-8")
        problems.extend(
            f"{name}:{line}: a Controller call in a loop; {ADVICE}"
            for line in scan(source, added)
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

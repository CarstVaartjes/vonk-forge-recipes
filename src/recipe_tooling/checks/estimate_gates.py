"""Reject a new test that gates on a REAL recipe's declared memory.

The recipes are estimates until the hardware try measures them. A test that loads
a real recipe and asserts that an estimate rule does not warn
(``assert_not_warns(...)`` or ``assert <estimate call> == []``) fails the next
recipe PR that declares a higher but valid peak. Such a test must overwrite the
declaration it asserts on (``peak_bytes``) before the assertion, so it judges the
rule on a synthetic declaration, not on the catalog.

Only lines added by the diff given with ``--diff FILE|-`` are checked (``--all`` audits
whole files). There is no count and no allowlist. An estimate call is a call to a
function named ``*_warnings`` or to a local helper that returns one.
"""

from __future__ import annotations

import argparse
import ast
from pathlib import Path

from recipe_tooling.added_lines import git_diff, parse_added, read_diff
from recipe_tooling.paths import REPO_ROOT

ROOT = REPO_ROOT

PEAK = "peak_bytes"
PEAK_SETTERS = frozenset({"declare_peak"})


def call_name(call: ast.Call) -> str:
    func = call.func
    return func.id if isinstance(func, ast.Name) else getattr(func, "attr", "")


def local_calls(function: ast.AST) -> set[str]:
    return {call_name(n) for n in ast.walk(function) if isinstance(n, ast.Call)}


def closure(functions: dict[str, ast.FunctionDef], seed) -> set[str]:
    """Local functions that satisfy ``seed`` directly or by calling one that does."""
    found = {name for name, fn in functions.items() if seed(fn)}
    while True:
        more = {
            name
            for name, fn in functions.items()
            if name not in found and local_calls(fn) & found
        }
        if not more:
            return found
        found |= more


def assigns_peak(node: ast.AST) -> bool:
    for child in ast.walk(node):
        if isinstance(child, ast.keyword) and child.arg == PEAK:
            return True
        if isinstance(child, ast.Dict) and any(
            isinstance(k, ast.Constant) and k.value == PEAK for k in child.keys
        ):
            return True
        targets = (
            child.targets
            if isinstance(child, ast.Assign)
            else [child.target]
            if isinstance(child, ast.AugAssign)
            else []
        )
        for target in targets:
            if isinstance(target, ast.Attribute) and target.attr == PEAK:
                return True
            if (
                isinstance(target, ast.Subscript)
                and isinstance(target.slice, ast.Constant)
                and target.slice.value == PEAK
            ):
                return True
    return False


def is_estimate_call(node: ast.AST, estimate: set[str]) -> bool:
    return isinstance(node, ast.Call) and call_name(node) in estimate


ORDERINGS = frozenset(
    {"assertGreater", "assertGreaterEqual", "assertLess", "assertLessEqual"}
)
BOUND_OPS = (ast.Lt, ast.LtE, ast.Gt, ast.GtE)


def reads_estimate_bound(node: ast.AST) -> bool:
    """Whether the expression reads a declared peak or a declaration_problems call."""
    for child in ast.walk(node):
        if (
            isinstance(child, ast.Attribute)
            and child.attr == PEAK
            and (
                (isinstance(child.value, ast.Name) and child.value.id == "memory")
                or (
                    isinstance(child.value, ast.Attribute)
                    and child.value.attr == "memory"
                )
            )
        ):
            return True
        if (
            isinstance(child, ast.Subscript)
            and isinstance(child.slice, ast.Constant)
            and child.slice.value == PEAK
        ):
            return True
        if isinstance(child, ast.Call) and call_name(child) == "declaration_problems":
            return True
    return False


def is_bound_assertion(node: ast.AST) -> bool:
    """A lower or upper bound on a declared peak, or a clean declaration_problems."""
    if isinstance(node, ast.Call):
        return call_name(node) in ORDERINGS and reads_estimate_bound(node)
    if not isinstance(node, ast.Assert):
        return False
    test = node.test
    if isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
        return reads_estimate_bound(test.operand)
    return (
        isinstance(test, ast.Compare)
        and any(isinstance(op, BOUND_OPS) for op in test.ops)
        and reads_estimate_bound(test)
    )


def gate_lines(function: ast.FunctionDef, estimate: set[str]) -> list[int]:
    lines = []
    for node in ast.walk(function):
        if isinstance(node, ast.Assert | ast.Call) and is_bound_assertion(node):
            lines.append(node.lineno)
            continue
        if isinstance(node, ast.Call) and call_name(node) == "assert_not_warns":
            lines.append(node.lineno)
        elif isinstance(node, ast.Assert):
            test = node.test
            if (
                isinstance(test, ast.Compare)
                and len(test.ops) == 1
                and is_estimate_call(test.left, estimate)
                and (
                    (
                        isinstance(test.ops[0], ast.Eq)
                        and isinstance(test.comparators[0], ast.List)
                        and not test.comparators[0].elts
                    )
                    or (
                        isinstance(test.ops[0], ast.Is)
                        and isinstance(test.comparators[0], ast.Constant)
                        and test.comparators[0].value is None
                    )
                )
            ):
                lines.append(node.lineno)
    return lines


def scan(source: str, added: set[int] | None) -> list[tuple[int, str]]:
    tree = ast.parse(source)
    functions = {n.name: n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
    called = {call_name(n) for n in ast.walk(tree) if isinstance(n, ast.Call)}
    estimate = {n for n in called | set(functions) if n.endswith("_warnings")}
    estimate |= closure(functions, lambda fn: bool(local_calls(fn) & estimate))
    setters = (
        closure(
            functions,
            lambda fn: assigns_peak(fn) or bool(local_calls(fn) & PEAK_SETTERS),
        )
        | PEAK_SETTERS
    )
    hits = []
    for name, function in functions.items():
        if not name.startswith("test"):
            continue
        for line in gate_lines(function, estimate):
            # The verdict reads the assignments before the gate, so a gate whose
            # test function gained any line is judged again, a moved gate included.
            if added is not None and not (
                line in added
                or any(
                    function.lineno <= n <= (function.end_lineno or 0) for n in added
                )
            ):
                continue
            prior = [
                n
                for n in ast.walk(function)
                if isinstance(n, ast.stmt)
                and n is not function
                and (
                    n.end_lineno is not None
                    and (
                        n.end_lineno < line
                        if isinstance(n, ast.If | ast.For | ast.While | ast.With)
                        else n.lineno <= line
                    )
                )
                and (assigns_peak(n) or bool(local_calls(n) & setters))
            ]
            if not prior:
                hits.append(
                    (
                        line,
                        (
                            f"{name}: estimate gate on a real recipe without first "
                            f"assigning its {PEAK}; build the declaration synthetically"
                        ),
                    )
                )
    return hits


def check(root: Path, targets: dict[str, set[int] | None]) -> list[str]:
    return [
        f"{path}:{line}: {message}"
        for path, added in targets.items()
        for line, message in scan((root / path).read_text(encoding="utf-8"), added)
    ]


def judged(path: str) -> bool:
    return path.startswith("tests/") and path.endswith(".py")


def added_targets(diff: str) -> dict[str, set[int] | None]:
    return {
        path: lines for path, lines in parse_added(diff, judged).items() if judged(path)
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--diff", help="unified -U0 diff to judge: a file, or - for stdin"
    )
    group.add_argument(
        "--base", help="diff the working tree against the merge base with REV"
    )
    group.add_argument("--all", action="store_true", help="audit whole test files")
    arguments = parser.parse_args(argv)
    if arguments.all:
        targets: dict[str, set[int] | None] = {
            p.relative_to(ROOT).as_posix(): None
            for p in sorted((ROOT / "tests").rglob("test_*.py"))
        }
    else:
        diff = (
            read_diff(arguments.diff)
            if arguments.diff is not None
            else git_diff(ROOT, arguments.base)
        )
        targets = added_targets(diff)
    problems = check(ROOT, targets)
    print("\n".join(problems))
    return int(bool(problems))

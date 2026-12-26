"""Reject new raw reads of Recipe, Model or display JSON outside the contract package.

A Recipe, a Model and their display documents each have one typed contract
(``vonk_forge_contracts``: ``read_recipe``, ``read_model``, ``read_recipe_display``,
``read_model_display``; ``src/recipe_tooling/qualification/documents.py`` for qualification code).
Code that loads such a file with ``json.load`` and indexes the dict re-derives
the shape by hand and drifts from the contract.

Only lines added by the diff given with ``--diff FILE|-`` are checked; existing raw
readers are left alone. There is no count and no allowlist of offenders. The
exempt paths are the places that own the typed read.

A hit is an added line that holds either
  (a) a raw load (``json.load``/``json.loads``/``open``/``.read_text``/
      ``.read_bytes``) in a statement that names a document path: a ``recipes``,
      ``models`` or ``display`` directory of the repository, not an absolute path in a
      container (``/models/draft``) and not a longer name (``vonk-forge-recipes/``), or
  (b) a subscript or ``.get()`` with a document key on a raw document value: a
      name bound to an (a) load, or a ``dict``/``Mapping``/``Any`` variable named
      ``document``, ``recipe``, ``model``, ``doc`` or ``display``.
"""

from __future__ import annotations

import argparse
import ast
import re
from collections.abc import Iterator
from pathlib import Path

from recipe_tooling.added_lines import git_diff, names_python, parse_added, read_diff
from recipe_tooling.paths import REPO_ROOT

ROOT = REPO_ROOT

EXEMPT_PREFIXES = (
    "contracts/src/vonk_forge_contracts/",
    "adapters/",
    "src/recipe_tooling/qualification/documents.py",
    "src/recipe_tooling/qualification/recipe_source.py",
    "tests/documents.py",
    "src/recipe_tooling/checks/document_reads.py",
    "tests/tools/test_check_document_reads.py",
)
KEYS = frozenset(
    {
        # Execution documents (recipes/, models/).
        "identity",
        "metadata",
        "runtime",
        "topology",
        "execution",
        "models",
        "interfaces",
        "validation",
        "provenance",
        "settings",
        "release",
        "options",
        "files",
        "format",
        "source",
        "dependencies",
        "requires_token",
        # Display documents (display/recipes/, display/models/): text a person reads
        # and the Model facts (licence, capabilities, modalities) a filter reads.
        "title",
        "description",
        "tags",
        "alignment",
        "family_title",
        "model_title",
        "license",
        "capabilities",
        "modalities",
        "lineage",
    }
)
SEGMENTS = frozenset({"recipes", "models", "display"})
DOCUMENT_PATH = re.compile(r"(?:^|/)(?:(?:recipes|models|display)/|recipe\.json$)")
DOCUMENT_NAMES = frozenset({"document", "recipe", "model", "doc", "display"})
ANNOTATIONS = frozenset({"dict", "Mapping", "Any"})
READ_METHODS = frozenset({"read_text", "read_bytes"})
JSON_LOADS = frozenset({"load", "loads"})
ADVICE = (
    "use vonk_forge_contracts (read_recipe/read_model/read_recipe_display/"
    "read_model_display/read_recipe_api) or src/recipe_tooling/qualification/documents.py"
)


def walk_scope(scope: ast.AST) -> Iterator[ast.AST]:
    """Every node of a scope, not descending into nested function scopes."""
    stack = list(ast.iter_child_nodes(scope))
    while stack:
        node = stack.pop()
        yield node
        if not isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            stack.extend(ast.iter_child_nodes(node))


def names_document_path(node: ast.AST, tainted: set[str]) -> bool:
    """Whether ``node`` reads a repository document path or a name bound to one.

    A bare segment word used as a key (``catalog["recipes"]``,
    ``catalog.get("recipes")``) is no path; a path-valued key
    (``files["recipes/a.json"]``) still is. A name being assigned is not read here.
    """
    keys = {id(n.slice) for n in ast.walk(node) if isinstance(n, ast.Subscript)} | {
        id(n.args[0])
        for n in ast.walk(node)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Attribute)
        and n.func.attr == "get"
        and n.args
    }
    # Text after another value (f"{root}/recipes/", root + "/recipes/") is no absolute path.
    continued: set[int] = set()
    for n in ast.walk(node):
        if isinstance(n, ast.JoinedStr):
            continued |= {id(part) for part in n.values[1:]}
        elif isinstance(n, ast.BinOp) and isinstance(n.op, ast.Add):
            continued |= {id(part) for part in ast.walk(n.right)}
    for child in ast.walk(node):
        if isinstance(child, ast.Constant) and isinstance(child.value, str):
            if id(child) in keys and child.value in SEGMENTS:
                continue
            absolute = child.value.startswith("/") and id(child) not in continued
            if child.value in SEGMENTS or (
                not absolute and DOCUMENT_PATH.search(child.value)
            ):
                return True
        elif (
            isinstance(child, ast.Name)
            and not isinstance(child.ctx, ast.Store)
            and child.id in tainted
        ):
            return True
    return False


def is_raw_load(call: ast.Call) -> bool:
    func = call.func
    if isinstance(func, ast.Name):
        return func.id == "open"
    if isinstance(func, ast.Attribute):
        if func.attr in READ_METHODS:
            return True
        return (
            func.attr in JSON_LOADS
            and isinstance(func.value, ast.Name)
            and func.value.id == "json"
        )
    return False


def targets(node: ast.AST) -> Iterator[str]:
    for child in ast.walk(node):
        if isinstance(child, ast.Name) and isinstance(child.ctx, ast.Store):
            yield child.id


def annotated_documents(scope: ast.AST) -> set[str]:
    found: set[str] = set()
    if isinstance(scope, ast.FunctionDef | ast.AsyncFunctionDef):
        args = scope.args
        for arg in [*args.posonlyargs, *args.args, *args.kwonlyargs]:
            if arg.annotation and _loose_annotation(arg.annotation):
                found.add(arg.arg)
    for node in walk_scope(scope):
        if (
            isinstance(node, ast.AnnAssign)
            and isinstance(node.target, ast.Name)
            and _loose_annotation(node.annotation)
        ):
            found.add(node.target.id)
    return found & DOCUMENT_NAMES


def _loose_annotation(annotation: ast.AST) -> bool:
    return any(
        (isinstance(n, ast.Name) and n.id in ANNOTATIONS)
        or (isinstance(n, ast.Attribute) and n.attr in ANNOTATIONS)
        for n in ast.walk(annotation)
    )


def statement_of(parents: dict[ast.AST, ast.AST], node: ast.AST) -> ast.AST:
    while not isinstance(node, ast.stmt):
        node = parents[node]
    return node


def scan(source: str, added: set[int]) -> list[tuple[int, str]]:
    tree = ast.parse(source)
    parents = {c: p for p in ast.walk(tree) for c in ast.iter_child_nodes(p)}
    hits: set[tuple[int, str]] = set()
    scopes = [
        tree,
        *(
            n
            for n in ast.walk(tree)
            if isinstance(n, ast.FunctionDef | ast.AsyncFunctionDef)
        ),
    ]
    for scope in scopes:
        nodes = list(walk_scope(scope))
        # Names bound from an expression that names a document path.
        tainted: set[str] = set()
        for node in nodes:
            if isinstance(node, ast.Assign) and names_document_path(
                node.value, tainted
            ):
                tainted.update(targets(node.targets[0]))
            elif isinstance(node, ast.For | ast.AsyncFor) and names_document_path(
                node.iter, tainted
            ):
                tainted.update(targets(node.target))
        loads: dict[ast.Call, bool] = {}
        raw_names: set[str] = set()
        for node in nodes:
            if isinstance(node, ast.Call) and is_raw_load(node):
                statement = statement_of(parents, node)
                if names_document_path(statement, tainted):
                    loads[node] = True
                    if node.lineno in added:
                        hits.add((node.lineno, "load"))
        for node in nodes:
            if isinstance(node, ast.Assign) and any(
                c in loads for c in ast.walk(node.value)
            ):
                raw_names.update(targets(node.targets[0]))
        raw_names |= annotated_documents(scope)
        for node in nodes:
            access = document_access(node)
            if access is None:
                continue
            line, key, owner = access
            if key not in KEYS or line not in added:
                continue
            raw = (isinstance(owner, ast.Name) and owner.id in raw_names) or any(
                c in loads for c in ast.walk(owner)
            )
            if raw:
                hits.add((line, "subscript"))
    return sorted(hits)


def document_access(node: ast.AST) -> tuple[int, object, ast.expr] | None:
    """``(line, key, value)`` of ``value[key]`` or ``value.get(key)`` with a constant key."""
    if isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Constant):
        return node.lineno, node.slice.value, node.value
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "get"
        and node.args
        and isinstance(node.args[0], ast.Constant)
    ):
        return node.lineno, node.args[0].value, node.func.value
    return None


def check(root: Path, diff: str) -> list[str]:
    def judged(name: str) -> bool:
        if name.startswith(EXEMPT_PREFIXES):
            return False
        launcher = name.startswith("tools/") and "." not in Path(name).name
        return (name.endswith(".py") or launcher) and names_python(root, name)

    problems: list[str] = []
    for name, lines in sorted(parse_added(diff, judged).items()):
        if not judged(name):
            continue
        source = (root / name).read_text(encoding="utf-8")
        problems.extend(
            f"{name}:{line}: raw {kind} read; {ADVICE}"
            for line, kind in scan(source, lines)
        )
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--diff", help="unified -U0 diff to judge: a file, or - for stdin"
    )
    source.add_argument(
        "--base", help="diff the working tree against the merge base with REV"
    )
    parser.add_argument("--root", type=Path, default=ROOT)
    arguments = parser.parse_args(argv)
    diff = (
        read_diff(arguments.diff)
        if arguments.diff is not None
        else git_diff(arguments.root, arguments.base)
    )
    problems = check(arguments.root, diff)
    print("\n".join(problems))
    return 1 if problems else 0

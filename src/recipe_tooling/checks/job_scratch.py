"""Reject new job adapter code that leaves scratch in the output root or runs in the image.

* Scratch: a SIGKILL skips every cleanup, and scratch left in the output root is no plain
  output file, so it fails the signed collection of the next attempt. Create scratch with
  tempfile defaults: the platform sets TMPDIR to its collector-exempt ``/outputs/tmp``.
* Working directory: upstream code writes scratch relative to its ``cwd`` (moviepy's
  ``write_videofile`` puts its mux audio file there), so a stage started in the read-only
  image fails on hardware. Run it in the job's tempfile scratch.

Only lines added by the diff given with ``--diff FILE|-`` are checked, in the
adapter-authored Python of job entrypoints (a file that takes ``--output-dir``).
"""

from __future__ import annotations

import argparse
import ast
from pathlib import Path, PurePosixPath

from recipe_tooling.added_lines import read_diff
from recipe_tooling.checks.model_construction_device import added_lines
from recipe_tooling.paths import REPO_ROOT

ROOT = REPO_ROOT

# The job's writable mounts; the rest of the image is read-only.
WRITABLE = (PurePosixPath("/tmp"), PurePosixPath("/outputs"))
# Entries the platform's output collector leaves to the runtime: its scratch
# (TMPDIR=/outputs/tmp) and the cache mount. Everything else must be a file.
RUNTIME_OWNED = frozenset({"tmp", "cache"})
# Positional index of ``dir`` in each tempfile constructor.
TEMPFILE_DIR_ARGUMENT = {
    "TemporaryDirectory": 2,
    "mkdtemp": 2,
    "mkstemp": 2,
    "NamedTemporaryFile": 6,
    "TemporaryFile": 6,
    "SpooledTemporaryFile": 7,
}


def _scratch_sites(tree: ast.Module) -> list[tuple[int, set[int]]]:
    """(reported line, lines that make up the site) for output-root scratch."""
    assigned: dict[str, list[ast.Assign]] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    assigned.setdefault(target.id, []).append(node)
    sites: list[tuple[int, set[int]]] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        name = func.attr if isinstance(func, ast.Attribute) else ""
        if isinstance(func, ast.Name):
            name = func.id
        lines = set(range(node.lineno, (node.end_lineno or node.lineno) + 1))
        if name in TEMPFILE_DIR_ARGUMENT:
            position = TEMPFILE_DIR_ARGUMENT[name]
            directories = [k.value for k in node.keywords if k.arg == "dir"]
            directories += node.args[position : position + 1]
            if any(
                _mentions_output(directory)
                and not any(
                    isinstance(part, ast.Constant) and part.value == "tmp"
                    for part in ast.walk(directory)
                )
                for directory in directories
            ):
                sites.append((node.lineno, lines))
        elif name in {"mkdir", "makedirs"} and isinstance(func, ast.Attribute):
            # Path.mkdir() on the target, or os.mkdir/os.makedirs(target).
            os_call = isinstance(func.value, ast.Name) and func.value.id == "os"
            receiver = node.args[0] if os_call and node.args else func.value
            if _output_root_child(receiver):
                sites.append((node.lineno, lines))
            elif isinstance(receiver, ast.Name):
                sites.extend(
                    (node.lineno, lines | {assignment.lineno})
                    for assignment in assigned.get(receiver.id, [])
                    if _output_root_child(assignment.value)
                )
    return sites


def _mentions_output(node: ast.expr) -> bool:
    return "output" in ast.unparse(node).lower()


def _output_root_child(node: ast.expr) -> bool:
    """``<output dir> / "<name>"``: a fixed entry directly in the output root."""
    return (
        isinstance(node, ast.BinOp)
        and isinstance(node.op, ast.Div)
        and _mentions_output(node.left)
        # Only direct children: ``<output>/"tmp"/"work"`` sits under runtime scratch.
        and not (isinstance(node.left, ast.BinOp) and isinstance(node.left.op, ast.Div))
        and isinstance(node.right, ast.Constant)
        and node.right.value not in RUNTIME_OWNED
    )


def _names_image_path(node: ast.expr, image_names: set[str]) -> bool:
    """An absolute path outside the job's writable roots, the adapter's own
    location (``__file__``), or a module name already bound to either."""
    return any(
        (
            isinstance(item, ast.Constant)
            and isinstance(item.value, str)
            and item.value.startswith("/")
            and not any(
                PurePosixPath(item.value).is_relative_to(root) for root in WRITABLE
            )
        )
        or (isinstance(item, ast.Name) and item.id in image_names | {"__file__"})
        for item in ast.walk(node)
    )


def _image_cwd_sites(tree: ast.Module) -> list[tuple[int, set[int]]]:
    """``cwd=`` an image path, directly or through module-level names."""
    image_names: set[str] = set()
    for node in tree.body:
        targets = (
            node.targets
            if isinstance(node, ast.Assign)
            else [node.target]
            if isinstance(node, ast.AnnAssign) and node.value is not None
            else []
        )
        value = getattr(node, "value", None)
        if isinstance(value, ast.expr) and _names_image_path(value, image_names):
            image_names.update(t.id for t in targets if isinstance(t, ast.Name))
    sites: list[tuple[int, set[int]]] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        for keyword in node.keywords:
            value = keyword.value
            if keyword.arg == "cwd" and _names_image_path(value, image_names):
                lines = set(range(value.lineno, (value.end_lineno or value.lineno) + 1))
                sites.append((value.lineno, lines))
    return sites


def check(root: Path, diff: str) -> list[str]:
    problems: list[str] = []
    for name, added in sorted(added_lines(root, diff).items()):
        if "/tests/" in name:
            continue  # creator test suites are not job code
        source = (root / name).read_text(encoding="utf-8")
        if "--output-dir" not in source:
            continue
        tree = ast.parse(source)
        for sites, reason in (
            (_scratch_sites(tree), "creates scratch in the output root"),
            (_image_cwd_sites(tree), "runs a process in an image path"),
        ):
            problems.extend(
                f"{name}:{line}: {reason}; use the job's tempfile scratch"
                for line, lines in sites
                if lines & added
            )
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument(
        "--diff",
        required=True,
        help="unified -U0 diff to judge: a file, or - for stdin",
    )
    arguments = parser.parse_args(argv)
    problems = check(ROOT, read_diff(arguments.diff))
    print("\n".join(problems))
    return 1 if problems else 0

"""Reject a changed image that installs Rust from a moving URL or skips the sm_121 scan.

Only a Dockerfile that a recipe builds and the diff given with ``--diff FILE|-`` (or
``--base REV``) adds or changes is judged, so a proven image is left as it is.

* rustup, on the added lines: ``sh.rustup.rs`` and ``static.rust-lang.org/rustup/dist`` serve other bytes after
  each rustup release, so a digest breaks and no digest checks nothing. Fetch
  ``rustup/archive/<version>/<target>/rustup-init`` and check its published sha256.
* kernels, on the whole Dockerfile: an image that compiles against CUDA lists the device code of what it built
  (``adapters/_shared/scan-sm121.py``, or ``cuobjdump`` itself), so code a GB10 cannot load
  fails the build, not the start on a Spark.
"""

from __future__ import annotations

import argparse
import re
from collections.abc import Collection
from pathlib import Path

from recipe_tooling.added_lines import git_diff, parse_added, read_diff
from recipe_tooling.checks.writable_state_env import built_dockerfiles
from recipe_tooling.dockerfile import instructions
from recipe_tooling.paths import REPO_ROOT

ROOT = REPO_ROOT

MOVING_RUSTUP = re.compile(r"\bsh\.rustup\.rs\b|static\.rust-lang\.org/rustup/dist/")
CUDA = re.compile(
    r"CUDA_ARCH|CUDA_HOME|CUTE_DSL_ARCH|SM_ARCH|GGML_CUDA|\bnvcc\b|\bsm_1\d\d"
)
COMPILES = re.compile(
    r"\b(?:zig|cargo) build\b|\bcmake --build\b"
    r"|^\s*(?:--\S+\s+|(?:then|do|else|time|env)\s+|[({]\s*|\w+=(?:\"[^\"]*\"|\S*)\s+)*"
    r"(?:make|ninja)\s+-"
    r"|\bnvcc\s+-(?!-version)|CUDA_ARCH\w*=.*\bpip3?\s+(?:install|wheel)\b"
)
SCANS = re.compile(r"scan-sm121|\bcuobjdump\b")


def problems(dockerfile: str, added: Collection[int]) -> list[str]:
    lines = dockerfile.splitlines()
    new = [lines[number - 1] for number in added]
    code = instructions(dockerfile)
    found = []
    if any(MOVING_RUSTUP.search(x) for x in new if not x.lstrip().startswith("#")):
        found.append(
            "fetch rustup-init from static.rust-lang.org/rustup/archive/<version>/<target>/ "
            "and check its published sha256"
        )
    steps = [
        step
        for item in code
        if item.keyword == "RUN"
        for step in re.split(r"&&|\|\||;", item.argument)
        if "apt-get" not in step  # a package name is no build
    ]
    compiles = any(CUDA.search(item.argument) for item in code) and any(
        COMPILES.search(step) for step in steps
    )
    if compiles and not any(SCANS.search(step) for step in steps):
        found.append(
            "it compiles against CUDA: run adapters/_shared/scan-sm121.py on what it built"
        )
    return found


def check(root: Path, diff: str) -> list[str]:
    built = built_dockerfiles(root)
    return [
        f"{name}: {problem} (docs/recipe-authoring.md, guard repair map)"
        for name, added in sorted(parse_added(diff, built.__contains__).items())
        if added and name in built
        for problem in problems((root / name).read_text(encoding="utf-8"), added)
    ]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--diff", help="unified -U0 diff to judge: a file, or - for stdin"
    )
    source.add_argument(
        "--base", help="diff the working tree against the merge base with REV"
    )
    arguments = parser.parse_args(argv)
    diff = (
        read_diff(arguments.diff)
        if arguments.diff is not None
        else git_diff(ROOT, arguments.base)
    )
    found = check(ROOT, diff)
    print("\n".join(found))
    return 1 if found else 0

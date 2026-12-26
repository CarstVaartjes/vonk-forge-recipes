"""Reject a changed image that installs Rust from a moving URL or skips the sm_121 scan.

An adapter Dockerfile the diff given with ``--diff FILE|-`` (or ``--base REV``) adds or
changes is judged whole; untouched Dockerfiles are never judged, so a proven image takes
these steps the next time it is rebuilt anyway.

* rustup: ``sh.rustup.rs`` and ``static.rust-lang.org/rustup/dist`` serve other bytes after
  each rustup release, so a digest breaks and no digest checks nothing. Fetch
  ``rustup/archive/<version>/<target>/rustup-init`` and check its published sha256.
* kernels: an image that compiles against CUDA lists the device code of what it built
  (``adapters/_shared/scan-sm121.py``, or ``cuobjdump`` itself), so code a GB10 cannot load
  fails the build, not the start on a Spark. A build without device code passes the scan.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

from recipe_tooling.added_lines import git_diff, parse_added, read_diff
from recipe_tooling.paths import REPO_ROOT

ROOT = REPO_ROOT

MOVING_RUSTUP = re.compile(r"\bsh\.rustup\.rs\b|static\.rust-lang\.org/rustup/dist/")
CUDA = re.compile(
    r"CUDA_ARCH|CUDA_HOME|CUTE_DSL_ARCH|SM_ARCH|GGML_CUDA|\bnvcc\b|\bsm_1\d\d"
)
COMPILES = re.compile(
    r"\b(?:zig|cargo) build\b|\bcmake --build\b|\b(?:make|ninja)\s+-"
    r"|\bnvcc\s+-(?!-version)|CUDA_ARCH\w*=.*\bpip3?\s+(?:install|wheel)\b"
)
SCANS = re.compile(r"scan-sm121|\bcuobjdump\b")


def is_dockerfile(name: str) -> bool:
    return name.startswith("adapters/") and "Dockerfile" in Path(name).name


def problems(dockerfile: str) -> list[str]:
    code = re.sub(r"(?m)^\s*#.*\n?", "", dockerfile)
    code = re.sub(r"\\[ \t]*\n", " ", code)  # join continuations
    found = []
    if MOVING_RUSTUP.search(code):
        found.append(
            "fetch rustup-init from static.rust-lang.org/rustup/archive/<version>/<target>/ "
            "and check its published sha256"
        )
    steps = [
        step
        for line in code.splitlines()
        if line.startswith("RUN")
        for step in re.split(r"&&|\|\||;", line)
        if "apt-get" not in step  # a package name is no build
    ]
    compiles = CUDA.search(code) and any(COMPILES.search(step) for step in steps)
    if compiles and not any(SCANS.search(step) for step in steps):
        found.append(
            "it compiles against CUDA: run adapters/_shared/scan-sm121.py on what it built"
        )
    return found


def check(root: Path, diff: str) -> list[str]:
    return [
        f"{name}: {problem} (docs/recipe-authoring.md, guard repair map)"
        for name, added in sorted(parse_added(diff, is_dockerfile).items())
        if added and is_dockerfile(name) and (root / name).is_file()
        for problem in problems((root / name).read_text(encoding="utf-8"))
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

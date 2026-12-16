"""The catalog build outputs, generated once per test process, on first use.

Importing this module builds nothing: a targeted test run that never reads the
outputs never pays for the build. ``generated_root()`` builds on its first call
(under pytest-xdist the controller makes that call in ``pytest_configure``).

``catalog-index.json``, ``qualification/qualification-index.json`` and
``packages/`` are build outputs of the recipe sources and are not committed.
Tests read them from one temporary directory written by the same
``tools/build-catalog-index --output-dir`` command CI and publication use, so
no test depends on (or mutates) outputs a developer built in the checkout.

The build runs with a failing ``git`` first on ``PATH`` that leaves a marker:
the build takes its provenance as arguments and must never call git.
CI runs this module as a script beside its release builds and exports the
directory, so the suite reuses that build: ``generated_catalog.py <directory>``.
"""

from __future__ import annotations

import atexit
import os
import shutil
import subprocess
import sys
import tempfile
from functools import cache
from pathlib import Path

from repo_root import ROOT

# Provenance arguments are fixed: no test reads the checkout history.
SOURCE_COMMIT = "0" * 40
SOURCE_DATE_EPOCH = 0
SHARED_ENV = "VONK_RECIPES_GENERATED_DIR"
# The build normally takes a few minutes; a hung build fails loudly instead.
BUILD_TIMEOUT_SECONDS = 900


GIT_MARKER = "git-was-called"


def build_generated(directory: Path) -> None:
    """Build the outputs into ``directory`` with a failing git first on PATH."""
    directory.mkdir(parents=True, exist_ok=True)  # the marker's home exists first
    stub_dir = Path(tempfile.mkdtemp(prefix="vonk-recipes-no-git-"))
    try:
        stub = stub_dir / "git"
        stub.write_text(f"#!/bin/sh\ntouch '{directory / GIT_MARKER}'\nexit 1\n")
        stub.chmod(0o755)
        subprocess.run(
            [
                sys.executable,
                str(ROOT / "tools/build-catalog-index"),
                "--source-commit",
                SOURCE_COMMIT,
                "--source-date-epoch",
                str(SOURCE_DATE_EPOCH),
                "--output-dir",
                str(directory),
            ],
            cwd=ROOT,
            check=True,
            timeout=BUILD_TIMEOUT_SECONDS,
            stdout=subprocess.DEVNULL,
            env={**os.environ, "PATH": f"{stub_dir}{os.pathsep}{os.environ['PATH']}"},
        )
    finally:
        shutil.rmtree(stub_dir, ignore_errors=True)


_failures: list[BaseException] = []  # the first build failure, once


@cache
def generated_root() -> Path:
    """Build on first use, once per test run; a failed build fails once.

    A serial run builds when the first test reads the outputs. Under pytest-xdist
    the controller calls this in ``pytest_configure`` before it starts its
    workers, so the directory it exports is inherited by every worker. The first
    build failure or timeout is remembered and re-raised on every later call,
    never retried. Tests only read the result.
    """
    if _failures:
        raise _failures[0]
    shared = os.environ.get(SHARED_ENV)
    if shared and Path(shared).is_dir():
        return Path(shared)
    directory = Path(tempfile.mkdtemp(prefix="vonk-recipes-generated-"))
    atexit.register(shutil.rmtree, directory, ignore_errors=True)
    try:
        print(f"building the generated catalog into {directory}", file=sys.stderr)
        build_generated(directory)
    except BaseException as error:
        _failures.append(error)
        raise
    os.environ[SHARED_ENV] = str(directory)
    return directory


if __name__ == "__main__":
    build_generated(Path(sys.argv[1]))
    raise SystemExit(0)

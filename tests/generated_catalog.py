"""The catalog build outputs, generated once per test process, on first use.

Importing this module builds nothing: a targeted test run that never reads the
outputs never pays for the build. ``generated_root()`` builds on its first call.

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
import fcntl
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


XDIST_RUN_ENV = (
    "PYTEST_XDIST_TESTRUNUID"  # one value for the controller and its workers
)
COMPLETE_MARKER = "build-complete"


def xdist_shared_dir() -> Path | None:
    """The directory every worker of one xdist run shares, or None outside xdist."""
    run = os.environ.get(XDIST_RUN_ENV)
    return (
        Path(tempfile.gettempdir()) / f"vonk-recipes-generated-{run}" if run else None
    )


@cache
def generated_root() -> Path:
    """Build on first use, once per test run.

    Nothing builds at configure time. Under pytest-xdist the first worker that
    needs the outputs builds them into a directory shared by the run, under an
    exclusive file lock; the others wait on the lock and reuse the finished build
    (``COMPLETE_MARKER``). The controller removes the directory at session end.
    Tests only read it.
    """
    shared = os.environ.get(SHARED_ENV)
    if shared and Path(shared).is_dir():
        return Path(shared)
    directory = xdist_shared_dir()
    if directory is None:
        directory = Path(tempfile.mkdtemp(prefix="vonk-recipes-generated-"))
        atexit.register(shutil.rmtree, directory, ignore_errors=True)
        build_generated(directory)
        return directory
    directory.parent.mkdir(parents=True, exist_ok=True)
    with Path(f"{directory}.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)  # held while building; released on close
        if not (directory / COMPLETE_MARKER).exists():
            shutil.rmtree(directory, ignore_errors=True)  # a killed build's leftovers
            print(f"building the generated catalog into {directory}", file=sys.stderr)
            build_generated(directory)
            (directory / COMPLETE_MARKER).touch()
    return directory


if __name__ == "__main__":
    build_generated(Path(sys.argv[1]))
    raise SystemExit(0)

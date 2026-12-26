"""Applying edits and verifying the result."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Any

from recipe_tooling.checks import image_provenance, media_url_cap
from recipe_tooling.kit_pins import upstream as kit_upstream

APP_AUTH: Any = None


# ---------------------------------------------------------------------------
# Applying edits and verifying the result
# ---------------------------------------------------------------------------


def apply_edits(root: Path, edits: dict[str, bytes | None]) -> dict[str, bytes | None]:
    """Write edits, then give an edited vLLM or TensorRT-LLM image its media cap step
    (``media_url_cap.add_steps``) and correct a label about the image a changed recipe runs
    (``image_provenance.state_recorded_commits``); returns what is needed to undo the edits (the refresh
    resets the tree, which also drops these two)."""
    undo: dict[str, bytes | None] = {}
    for name, data in edits.items():
        path = root / name
        undo[name] = path.read_bytes() if path.is_file() else None
        if data is None:
            path.unlink(missing_ok=True)
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
    media_url_cap.add_steps(root, {name for name, data in edits.items() if data})
    image_provenance.state_recorded_commits(
        root, set(edits), kit_upstream.Registry(kit_upstream.fetch)
    )
    return undo


def run(
    command: list[str],
    *,
    cwd: Path,
    check: bool = True,
    env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    app_env = (
        APP_AUTH.environment()
        if APP_AUTH is not None and command[0] in {"gh", "git"}
        else {}
    )
    result = subprocess.run(
        command,
        cwd=cwd,
        text=True,
        capture_output=True,
        check=False,
        env={**os.environ, **(env or {}), **app_env},
    )
    if check and result.returncode != 0:
        raise RuntimeError(
            f"{' '.join(command[:3])} failed ({result.returncode}): "
            f"{(result.stderr or result.stdout)[-1500:]}"
        )
    return result


def verify_steps() -> list[tuple[str, list[str]]]:
    """The data checks of ``validate.yml`` (tests assert none is missing here)."""
    return [
        (
            "model references",
            [sys.executable, "tools/recipes-cli", "check-recipe-model-references"],
        ),
        (
            "model families",
            [sys.executable, "tools/recipes-cli", "check-model-families"],
        ),
        (
            "build context sources",
            [sys.executable, "tools/recipes-cli", "check-build-context-sources"],
        ),
        (
            "vendored upstream files",
            [sys.executable, "tools/recipes-cli", "check-vendored-upstream"],
        ),
        (
            "kit-declared pins",
            [sys.executable, "tools/recipes-cli", "kit-pins", "check"],
        ),
        (
            "model construction",
            [
                sys.executable,
                "tools/recipes-cli",
                "check-model-construction-device",
                "--base",
                "origin/main",
            ],
        ),
        (
            "model revision env",
            [
                sys.executable,
                "tools/recipes-cli",
                "check-model-revision-env",
                "--base",
                "origin/main",
            ],
        ),
        (
            "writable state paths",
            [
                sys.executable,
                "tools/recipes-cli",
                "check-writable-state-env",
                "--base",
                "origin/main",
            ],
        ),
        (
            "document reads",
            [
                sys.executable,
                "tools/recipes-cli",
                "check-document-reads",
                "--base",
                "origin/main",
            ],
        ),
        (
            "media download cap",
            [
                sys.executable,
                "tools/recipes-cli",
                "check-media-url-cap",
                "--base",
                "origin/main",
            ],
        ),
        (
            "source builds",
            [
                sys.executable,
                "tools/recipes-cli",
                "check-source-build",
                "--base",
                "origin/main",
            ],
        ),
        (
            "estimate gates",
            [
                sys.executable,
                "tools/recipes-cli",
                "check-estimate-gates",
                "--base",
                "origin/main",
            ],
        ),
        (
            "full test suite",
            [
                sys.executable,
                "-m",
                "pytest",
                "-q",
                "-x",
                "-m",
                "not lane",
                "-p",
                "no:cacheprovider",
            ],
        ),
    ]


def verify(root: Path) -> str | None:
    """Run the producer checks; returns a failure description."""
    steps = verify_steps()
    for name, command in steps:
        result = run(command, cwd=root, check=False)
        if result.returncode != 0:
            return f"{name} failed:\n{(result.stdout + result.stderr)[-2500:]}"
    return None

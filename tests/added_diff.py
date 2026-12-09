"""Unified ``-U0`` diff text for tests of the tools that judge added lines.

The tools take a diff as text; a test builds it here and needs no repository.
"""

from __future__ import annotations

from pathlib import Path


def added_diff(
    files: dict[str, str], *, old_lines: dict[str, int] | None = None
) -> str:
    """A diff that adds every line of each file after its first ``old_lines`` lines."""
    skipped = old_lines or {}
    parts: list[str] = []
    for name, text in files.items():
        total = len(text.splitlines())
        start = skipped.get(name, 0) + 1
        if start > total:
            continue
        count = total - start + 1
        parts.append(
            f"diff --git a/{name} b/{name}\n--- /dev/null\n+++ b/{name}\n"
            f"@@ -0,0 +{start},{count} @@\n"
            + "".join(f"+{row}\n" for row in text.splitlines()[start - 1 :])
        )
    return "".join(parts)


def moved_diff(root: Path, launcher: str, module: str, body: str) -> str:
    """A diff deleting the Python ``launcher`` whose ``body`` now lives in ``module``.

    ``module`` is written under ``root``; the launcher is gone, as after a ``git mv``.
    """
    lines = body.splitlines()
    (root / module).parent.mkdir(parents=True, exist_ok=True)
    (root / module).write_text(body)
    removed = ["#!/usr/bin/env python3", *lines]
    return "".join(
        [
            f"diff --git a/{launcher} b/{launcher}\n--- a/{launcher}\n+++ /dev/null\n",
            f"@@ -1,{len(removed)} +0,0 @@\n",
            *(f"-{line}\n" for line in removed),
            f"diff --git a/{module} b/{module}\n--- /dev/null\n+++ b/{module}\n",
            f"@@ -0,0 +1,{len(lines)} @@\n",
            *(f"+{line}\n" for line in lines),
        ]
    )

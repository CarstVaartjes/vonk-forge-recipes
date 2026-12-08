"""Which build-context files a recipe's Dockerfile installs where."""

from __future__ import annotations

import shlex
from pathlib import Path, PurePosixPath

from recipe_tooling.paths import REPO_ROOT


def copied_context_sources(
    context: str, dockerfile: str, destination: str, root: Path = REPO_ROOT
) -> list[str]:
    """Build-context files (repository paths) the Dockerfile COPY/ADDs to ``destination``."""
    text = (root / dockerfile).read_text(encoding="utf-8")
    sources: list[str] = []
    for line in text.replace("\\\n", " ").splitlines():
        instruction = line.split(maxsplit=1)
        if not instruction or instruction[0].upper() not in ("COPY", "ADD"):
            continue
        words = shlex.split(line, comments=True)
        if any(word.startswith("--from") for word in words[1:]):
            continue
        *items, target = [word for word in words[1:] if not word.startswith("--")]
        for item in items:
            installed = PurePosixPath(target)
            if target.endswith("/"):
                installed /= PurePosixPath(item).name
            if installed == PurePosixPath(destination):
                sources.append((PurePosixPath(context) / item).as_posix())
    return sources

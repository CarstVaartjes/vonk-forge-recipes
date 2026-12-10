"""Which build-context files a recipe's Dockerfile installs where."""

from __future__ import annotations

import shlex
from pathlib import Path, PurePosixPath

from recipe_tooling.paths import REPO_ROOT
from recipe_tooling.vendored_manifest import VendoredManifest
from recipe_tooling.vendored_upstream import MANIFEST


def adapter_dockerfiles(directory: Path) -> list[Path]:
    """The adapter's own Dockerfiles: ``Dockerfile`` and the named ones it lists in ``ours``.

    A recipe builds from ``execution.build.dockerfile``, which may be a named file
    (``Dockerfile.fp8-dflash2-c8``); an adapter may hold several, each listed under
    ``ours`` in its vendored-upstream.json. A ``Dockerfile.*`` that is not listed is a
    verbatim creator copy (``Dockerfile.upstream``) and is never edited. Code that edits
    or reads an adapter's Dockerfiles takes them from here, never
    ``directory / "Dockerfile"`` (``check-dockerfile-paths``). Empty for a directory that
    does not exist.
    """
    manifest = directory / MANIFEST
    ours = (
        VendoredManifest.model_validate_json(manifest.read_bytes()).ours
        if manifest.is_file()
        else []
    )
    names = {"Dockerfile", *(name for name in ours if name.startswith("Dockerfile"))}
    return sorted(path for name in names if (path := directory / name).is_file())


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

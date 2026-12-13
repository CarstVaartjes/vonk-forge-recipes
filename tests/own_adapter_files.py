"""The adapter files that are ours: what a guard about our own code judges.

A file an adapter mirrors unchanged from its creator
(``recipe_tooling.vendored_upstream.upstream_files``) is the creator's code, compared
byte for byte with its pinned upstream; a guard about how we write launchers must not
judge it, or a refresh that brings it fails on code we never wrote. Files under a
``vendor``, ``vendored`` or ``third_party`` folder are not ours either.
"""

from __future__ import annotations

from functools import cache
from pathlib import Path

from repo_root import ROOT

from recipe_tooling.vendored_upstream import upstream_files

ADAPTERS = ROOT / "adapters"
NOT_OURS = frozenset({"vendor", "vendored", "third_party"})


@cache
def own_adapter_files() -> tuple[Path, ...]:
    """Every file under ``adapters/`` that is ours, sorted."""
    creator = {
        manifest.parent / rel
        for manifest in ADAPTERS.rglob("vendored-upstream.json")
        for files in upstream_files(manifest.parent).values()
        for rel in files
    }
    return tuple(
        path
        for path in sorted(ADAPTERS.rglob("*"))
        if path.is_file()
        and path not in creator
        and NOT_OURS.isdisjoint(path.relative_to(ADAPTERS).parts)
    )

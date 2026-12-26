"""Which files of a Hugging Face snapshot a Model document is about.

A Model may catalogue only some files of its repository (one quant of several). The
refresh and ``kit-pins lock`` move such a Model by the same rule, so neither takes a
sibling checkpoint. A file record holds ``path``, ``roles`` and ``sha256``.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from typing import Any

from recipe_tooling.catalog_model import roles_for

SHARD_NUMBER = re.compile(r"-?\d+-of-\d+")


def is_metadata(path: str, stored_roles: list[str]) -> bool:
    """Whether a file is metadata: both its stored roles and ``roles_for`` say so.

    The one rule for "both classifiers say metadata". A disagreement makes the file
    payload, so it can neither hide a move nor fake one.
    """
    return set(stored_roles) == {"metadata"} and set(roles_for(path)) == {"metadata"}


def _checkpoint(path: str) -> str:
    """A weights file's name without its shard number: the shards of one checkpoint share it."""
    return SHARD_NUMBER.sub("", path)


def lost_weights(
    old: Mapping[str, Any], new_files: Iterable[Mapping[str, Any]]
) -> list[str]:
    """The Model's weights files that ``new_files`` no longer has."""
    present = {f["path"] for f in new_files}
    return sorted(
        f["path"]
        for f in old["files"]
        if f["path"] not in present
        and ("weights" in f["roles"] or "weights" in roles_for(f["path"]))
    )


def unreplaced_weights(
    old: Mapping[str, Any], new_files: Iterable[Mapping[str, Any]]
) -> list[str]:
    """The lost weights files that nothing ``curate`` took over can stand for."""
    new_files = list(new_files)
    known = {f["path"] for f in old["files"]}
    lost = lost_weights(old, new_files)
    added = {
        _checkpoint(f["path"])
        for f in new_files
        if f["path"] not in known and "weights" in roles_for(f["path"])
    }
    if added - {_checkpoint(path) for path in lost}:
        return []  # another name: the whole repository was exported anew
    return [path for path in lost if _checkpoint(path) not in added]


def leaves_out_weights(old: Mapping[str, Any], before: set[str]) -> bool:
    """Whether the Model leaves out weights its own revision (paths ``before``) has."""
    return any(
        "weights" in roles_for(path)
        for path in before - {f["path"] for f in old["files"]}
    )


def curate(
    old: Mapping[str, Any],
    before: set[str],
    new_files: list[dict[str, Any]],
    *,
    declared: bool,
) -> list[dict[str, Any]]:
    """The new snapshot's files the Model document is about.

    A file the document left out that its own revision (paths ``before``) already had is
    not part of it; a file the repository added since is, except for weights. While
    every weights file of the Model is still present, an added one is a sibling
    checkpoint (another quant or encoder), unless ``declared``: a kit that names the
    revision names the payload, and ``model_problems`` judges it. When the Model's own
    weights are gone, a Model of the whole repository takes the added ones, and a Model
    that leaves weights out takes only its own checkpoint's new shards.
    """
    known = {entry["path"] for entry in old["files"]}
    lost = {_checkpoint(path) for path in lost_weights(old, new_files)}
    partial = leaves_out_weights(old, before)

    def ours(path: str) -> bool:
        if path in known or path in before:
            return path in known
        if "weights" not in roles_for(path):
            return True
        if not lost:
            return declared
        return not partial or _checkpoint(path) in lost

    return [f for f in new_files if ours(f["path"])]


def payload_identical(
    old: Mapping[str, Any], new_files: Iterable[Mapping[str, Any]]
) -> bool:
    """Whether every payload file is the same bytes at the same path.

    A file is payload when either its stored role or ``roles_for`` says so, judged
    identically on both sides by path: a disagreement between the two classifiers can
    neither fake a move (README-only revisions) nor hide one (merges, .gguf, tokenizer
    files stored as metadata). A path the document does not know uses its own roles.
    """
    stored = {f["path"]: f["roles"] for f in old["files"]}

    def payload(files: Iterable[Mapping[str, Any]]) -> dict[str, str]:
        return {
            f["path"]: f["sha256"]
            for f in files
            if not is_metadata(f["path"], stored.get(f["path"], f["roles"]))
        }

    return payload(old["files"]) == payload(new_files)

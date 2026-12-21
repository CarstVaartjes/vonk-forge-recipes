"""Constants, records and the document of the kit lock."""

from __future__ import annotations

import http.client
import json
import re
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.error import HTTPError

from recipe_tooling.vendored_manifest import ManifestSuccessor

MANIFEST = "vendored-upstream.json"
ARCHIVE_ROUNDS = 3
LOCK = "kit-lock.json"
PUBLISHED_IMAGES = "policy/published-images.json"
SHA = re.compile(r"^[0-9a-f]{40}$")
ABBREVIATED_SHA = re.compile(r"^[0-9a-f]{7,40}$")
IMAGE_DIGEST = re.compile(r"^sha256:[0-9a-f]{64}$")
KINDS = {"tag", "branch", "commit", "digest"}
# The immutable value each datasource resolves to, and the lock key that holds it.
IMMUTABLE_KEYS = {
    "git-ref": "commit",
    "hf-revision": "revision",
    "oci-image": "digest",
}
DATASOURCES = set(IMMUTABLE_KEYS)
GITHUB_REFERENCE = re.compile(
    r"^https://github\.com/([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)"
    r"/(?:tree|blob)/([0-9a-f]{40})(?:/.*)?$"
)
MAX_ARCHIVE_BYTES = 400_000_000
# Everything a download can raise, including mid-stream resets, timeouts and short reads.
FETCH_ERRORS = (OSError, http.client.HTTPException)
MAX_METADATA_LAYER = 1_000_000  # a layer that only adds a build-metadata file
OVERRIDE_VALUES = ("ref", "commit", "revision", "digest")


NOT_SERVED = {404, 410, 422}  # a definitive "not there", never an outage


class KitError(RuntimeError):
    """A declaration cannot be read or derived; the message names what to fix."""


class NotServed(KitError):
    """The provider answered that a ref is not there (a removed tag, a deleted branch)."""


def _causes(error: BaseException) -> list[BaseException]:
    chain: list[BaseException] = []
    link: BaseException | None = error
    while link is not None and link not in chain:
        chain.append(link)
        link = link.__cause__
    return chain


def not_served(error: BaseException) -> bool:
    """Whether the provider definitively answered "not there" (never an outage)."""
    return any(
        isinstance(e, NotServed) or (isinstance(e, HTTPError) and e.code in NOT_SERVED)
        for e in _causes(error)
    )


def is_outage(error: BaseException) -> bool:
    """Whether ``error`` is a provider that could not be read (down, busy, timed out).

    A ``KitError`` is ours (a declaration or lock that is wrong) unless it wraps the read
    that failed.
    """
    if not_served(error):
        return False  # the provider answered: the commit or image is not there
    if isinstance(error, KitError):
        return isinstance(error.__cause__, RuntimeError | OSError)
    return isinstance(error, RuntimeError | OSError)


@dataclass(frozen=True, slots=True)
class Declaration:
    name: str
    repo: str
    datasource: str
    file: str
    pattern: str
    override: dict[str, str] | None = None
    repo_pattern: str | None = None  # the repo is declared by the kit too
    binds: str | None = None  # hf-revision: the recipe model (``models[].id``) it pins
    # The adapter's v2 selections of the declared model (``successor``): the pattern
    # reads their weights (``kindling_v2.pins_text``), not the file's text.
    selections: tuple[ManifestSuccessor, ...] = ()

    @property
    def repo_in_pattern(self) -> bool:
        return "(?P<repo>" in self.pattern


@dataclass(frozen=True, slots=True)
class Pin:
    """One derived dependency, resolved to an immutable value."""

    name: str
    repo: str
    ref: str
    immutable: str  # a Git commit, a Hugging Face revision or an image digest
    date: str  # committer date of a commit or revision (YYYY-MM-DD); "" for an image
    kind: str = "tag"  # what ``ref`` names: tag, branch, commit or digest
    overridden: str | None = None  # the reason, when the pin is an override
    datasource: str = "git-ref"
    # The provider no longer serves ``ref``; ``immutable`` is the value the lock holds.
    gone: bool = False

    @property
    def version(self) -> str:
        return self.ref.removeprefix("v")

    @property
    def key(self) -> str:
        return IMMUTABLE_KEYS[self.datasource]


# ---------------------------------------------------------------------------
# The lock
# ---------------------------------------------------------------------------


def lock_document(
    kit_repo: str, kit_commit: str, pins: Iterable[Pin]
) -> dict[str, Any]:
    dependencies: dict[str, Any] = {}
    for pin in pins:
        entry: dict[str, Any] = {
            "datasource": pin.datasource,
            "repo": pin.repo,
            "ref": pin.ref,
            "kind": pin.kind,
            pin.key: pin.immutable,
        }
        if pin.overridden:
            entry["overridden"] = pin.overridden
        dependencies[pin.name] = entry
    return {
        "dependencies": dependencies,
        "kit": {"commit": kit_commit, "repo": kit_repo},
    }


def lock_text(document: dict[str, Any]) -> str:
    return json.dumps(document, indent=2, sort_keys=True, ensure_ascii=False) + "\n"


def read_lock(adapter: Path) -> dict[str, Any] | None:
    path = adapter / LOCK
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def locked_base(adapter: Path) -> tuple[str, str] | None:
    """``(repo, commit)`` of the lock's ``base`` dependency, for readers of the old ``source``."""
    lock = read_lock(adapter)
    entry = None if lock is None else lock.get("dependencies", {}).get("base")
    return None if entry is None else (entry["repo"], entry["commit"])


def kit_of(recipe: dict[str, Any]) -> tuple[str, str] | None:
    reference = recipe.get("provenance", {}).get("source_reference")
    match = GITHUB_REFERENCE.match(reference) if isinstance(reference, str) else None
    return None if match is None else (match.group(1), match.group(2))


def adapter_of(root: Path, recipe: dict[str, Any]) -> Path | None:
    path = recipe.get("execution", {}).get("build", {}).get("context", {}).get("path")
    return None if not path else root / path


def manifest_of(adapter: Path) -> dict[str, Any]:
    path = adapter / MANIFEST
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}

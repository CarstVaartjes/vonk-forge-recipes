"""Constants and records of the upstream drift check."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import timedelta
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, field_validator, model_validator

from recipe_tooling.paths import REPO_ROOT
from vonk_forge_contracts.model import GitHubReleaseSource

ROOT = REPO_ROOT

DEFAULT_MANIFEST = ROOT / "policy/upstream-watch.json"
SHA = re.compile(r"^[0-9a-f]{40}$")
REPOSITORY_PART = re.compile(r"^[A-Za-z0-9_.-]+$")
ENTITY_DIRECTORIES = {
    "models": "model",
}
POLICIES = {"default-branch", "latest-release", "manual"}
MAX_RESPONSE_BYTES = 4 * 1024 * 1024
# Creator signals. The window covers creators followed late and scan outages, without
# any stored "last scan" state; the issue title lookup prevents repeats.
NEW_REPO_WINDOW = timedelta(days=30)
SIGNAL_WORKERS = 4
# A family name counts as a model name when a version or size token (5, v4, 95b)
# follows within this many tokens ("Mistral's NemoChonk Nano 95B").
MODEL_NAME_REACH = 4
VERSION_OR_SIZE = re.compile(r"[a-z]?\d")
NOTICE_HEAD_LINES = 60
# Supersession banners seen so far (Mia's AI Lab 2026-11-04) sit in the first
# README block as "superseded" next to a link to the successor repository.
NOTICE_WORDS = re.compile(
    r"supersed|deprecat|moved to|use the new|replaced by|no longer maintained",
    re.IGNORECASE,
)
# owner/name plus the next path segment, so issue and pull links can be refused.
GITHUB_REPO_LINK = re.compile(
    r"github\.com/([A-Za-z0-9_.-]+)/([A-Za-z0-9_.-]+?)(?:\.git)?(?:/([A-Za-z_-]+))?"
    r"(?=[\s)\]>\"'#?/]|$)"
)
# github.com/<first segment> values that are not repository owners.
NON_OWNER_SEGMENTS = frozenset(
    {
        "apps", "collections", "features", "login", "marketplace", "notifications",
        "orgs", "security", "settings", "sponsors", "topics", "user-attachments",
    }
)  # fmt: skip
NON_REPO_PAGES = frozenset({"pull", "pulls", "issues", "discussions"})
MAX_LISTING_PAGES = 5
LISTING_PAGE_SIZE = 100
LABELS = {
    "supersession": "upstream-superseded",
    "new-repo": "upstream-new-repo",
    "renamed": "upstream-renamed",
    "pin-gone": "upstream-pin-gone",
    "kit-moved": "upstream-kit-moved",
}
DEDUPE_MARKER = "<!-- dedupe-key: {key} -->"


class DriftInputError(RuntimeError):
    """The local watch configuration or a catalog source is invalid."""


class RemoteNotFound(RuntimeError):
    """The provider reports that a repository, revision, or release is absent."""


@dataclass(frozen=True, slots=True)
class SourceLocation:
    provider: str
    repository: str
    embedded_revision: str | None = None


@dataclass(frozen=True, slots=True)
class Watch:
    entity: str
    source_path: str
    provider: str
    repository: str
    # Git commit for tree sources; numeric release ID for release-asset sources.
    pinned_revision: str
    pinned_version: str | None
    policy: str
    ref: str | None
    release_source: GitHubReleaseSource | None = None
    # Catalog facts already validated while discovering watches, so the creator
    # signals never read a document again. family: a model's family slug;
    # models: the model entities a recipe uses.
    family: str | None = None
    models: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class Observation:
    entity: str
    source_path: str
    provider: str
    repository: str
    policy: str
    ref: str | None
    pinned_revision: str
    pinned_version: str | None
    observed_revision: str | None
    observed_version: str | None
    observed_at: str | None
    upstream_url: str | None
    status: str
    detail: str | None
    # Why a source is missing, when the provider said so: the repository's new name,
    # or a pinned revision, release or asset that no longer exists.
    renamed_to: str | None = None
    pin_gone: bool = False


class _Finding(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class CreatorFinding(_Finding):
    """One machine-actionable creator signal; a scheduled agent acts on it.

    supersession: source_repo's README head names linked_repo as its successor;
    recipe_slugs are the recipes pinned to source_repo.
    new-repo: linked_repo is a recent repository of a followed creator that names
    a carried model family in the repository name, or in the description with a
    version or size closely after it; recipe_slugs are the recipes whose model is in it.
    renamed: the provider answers a Model's source_repo under the name linked_repo
    (renamed or transferred); recipe_slugs are the recipes that use the Model.
    pin-gone: source_repo no longer has source_commit, the revision or release a Model
    pins; linked_commit is its head; recipe_slugs are the recipes that use the Model.
    kit-moved: the kit repository a recipe is built from differs at linked_commit (its
    default branch head) from source_commit (our pin) in deployment files or files an
    adapter uses; changed_files lists them, readme_added the README lines it added,
    judged one digest per flagged file, head blob and pin blob it differs from,
    uncapped (what closing judged).
    excludes_claude: the licence of source_repo or linked_repo excludes Claude, so the
    record holds no upstream text (``signals.own_facts``).
    """

    kind: Literal["supersession", "new-repo", "kit-moved", "renamed", "pin-gone"]
    label: Literal[
        "upstream-superseded",
        "upstream-new-repo",
        "upstream-kit-moved",
        "upstream-renamed",
        "upstream-pin-gone",
    ]
    dedupe_key: str
    source_repo: str | None
    source_commit: str | None
    linked_repo: str
    linked_commit: str | None
    recipe_slugs: list[str]
    matched_family: str | None
    detail: str
    changed_files: list[str] = []
    readme_added: list[str] = []
    judged: list[str] = []
    excludes_claude: bool = False

    @model_validator(mode="before")
    @classmethod
    def _label_from_kind(cls, data: Any) -> Any:
        if (
            isinstance(data, dict)
            and "label" not in data
            and data.get("kind") in LABELS
        ):
            return {**data, "label": LABELS[data["kind"]]}
        return data

    @model_validator(mode="after")
    def _label_matches_kind(self) -> CreatorFinding:
        if LABELS[self.kind] != self.label:
            raise ValueError("label does not match kind")
        return self

    @field_validator("detail")
    @classmethod
    def _no_fence(cls, value: str) -> str:
        # The record is embedded in a fenced issue body.
        return value.replace("`", "'")

    @field_validator("readme_added")
    @classmethod
    def _no_fences(cls, value: list[str]) -> list[str]:
        return [line.replace("`", "'") for line in value]


class SignalError(_Finding):
    subject: str
    detail: str


class CreatorSignals(_Finding):
    findings: list[CreatorFinding] = []
    signal_errors: list[SignalError] = []

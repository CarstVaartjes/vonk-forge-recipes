"""Constants and the blocking-file rules of the upstream refresh."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import PurePosixPath
from typing import Any

from recipe_tooling.creator_licence import CreatorLicence
from recipe_tooling.paths import REPO_ROOT

ROOT = REPO_ROOT

SHA = re.compile(r"^[0-9a-f]{40}$")
#: Every refresher branch is ``<BRANCH_PREFIX><recipe-id>``.
BRANCH_PREFIX = "refresh/"
LABEL_NEEDS_REVIEW = "refresh:needs-review"
LABEL_MECHANICAL = "refresh:mechanical"


@dataclass(frozen=True)
class ReportIssue:
    """One issue a report keeps current: opened, refreshed or reopened while the
    report has findings, closed with ``resolved`` when it is empty."""

    title: str
    label: str
    resolved: str


MEMORY_ESTIMATE_ISSUE = ReportIssue(
    "Memory estimate mismatches",
    "memory:estimate",
    "No memory estimate is missing a sourced input any more.",
)
NIGHTLY_CHECKS_ISSUE = ReportIssue(
    "Nightly whole-repository checks fail",
    "nightly-checks",
    "Every whole-repository check passes again.",
)
PUBLISHED_IMAGES_ISSUE = ReportIssue(
    "Published images with unreadable shared libraries",
    "published-images",
    "No checked published image holds a shared library its runtime user cannot read.",
)
FAILED_CONCLUSIONS = {"FAILURE", "TIMED_OUT", "STARTUP_FAILURE", "ERROR"}
# Full-suite verification takes minutes per recipe, so a run pushes (prepares) at most
# this many new or updated PRs; the rest wait for the next run, which the publish
# workflow chains. Arming is not bounded: every prepared PR is armed and GitHub merges
# each one when its required checks pass. Publication keeps up because publish.yml
# serialises on one concurrency group, a newer push replaces the queued run, and each
# run publishes its own commit unless the release already holds a newer one.
MAX_MECHANICAL_PER_RUN = 6
# A refresh chained from a finished publication is skipped when the last window already
# held this many successful refresh runs (a loop). A single recent run must never skip
# it: a run queued behind a long one always sees that one just finish.
CHAIN_WINDOW_MINUTES = 30
CHAIN_MAX_RUNS = 4
# A model revision that resizes the disk envelope by more than this needs a human.
MATERIAL_ENVELOPE_PERCENT = 1
# The proven recipes' exact bytes; a refresh that moves one rewrites its entry.
PROVEN_BYTES = "tests/fixtures/proven-recipe-bytes.json"
# What judges a refresh PR: a failed PR moves forward again when main changes these.
CHECK_PATHS = ("src/", "tools/", "tests/", ".github/", "api/recipes/")
# A PR in these check states is parked: it holds no file lane and waits for checks to move.
PARKED_CHECK_STATES = frozenset({"failed", "cancelled"})
MAX_BODY = 60000
VERSION_TAG = re.compile(r"^v?(\d+(?:\.\d+)*)$")
OWN_VERSION = re.compile(r"^(\d+)\.(\d+)\.(\d+)$")

# Files whose change a script cannot judge: launch scripts, images, configuration,
# dependency lists and patches. READMEs, docs and licence texts are not judged: a recipe
# carries its own launch commands. Everything else in an upstream repository is not mirrored by a
# recipe, unless an adapter vendors it (that is checked byte for byte separately).
HARMLESS_DIRS = {
    ".github",
    # Editor and coding-agent settings, skills and specs; no recipe runs from them.
    ".agents",
    ".claude",
    ".codex",
    ".cursor",
    ".gemini",
    ".specify",
    ".vscode",
    ".idea",
    "docs",
    "doc",
    "tests",
    "test",
    "assets",
    "images",
    "img",
    "bench",
    "benchmarks",
    # A kit's website: generated pages, assets and data no recipe builds or launches.
    "site",
    "sites",
    "website",
    "websites",
    "web",
    "www",
    "_site",
    "public",
}
# Never what a recipe runs, at any depth: tests, measurements and their logs, a creator's
# experiments, qualification runs, monitoring, receipts, host service units and Windows
# builds, and the tiers of other hardware (RTX, GeForce, DGX Station or Station, Mac,
# Strix Halo and V100 directories; RTX Spark is a GB10, so its Linux tiers count).
NEVER_RUNS_DIRS = frozenset(
    {
        "tests",
        "test",
        "results",
        "logs",
        "raw",
        "experiments",
        "qualification",
        "monitoring",
        "receipts",
        "systemd",
        "windows",
    }
)
OTHER_HARDWARE = re.compile(
    r"^(rtx(?!-spark)|geforce|dgx-station|station|mac|strix|v100|cpu)([-_]|$)",
    re.IGNORECASE,
)
# Nor a script that ports patches to a newer engine (scripts/port.sh), a measured
# performance record (performance.yaml) or a vectors.json test file at any depth
# (a Kindling model's regression vectors, which the launch never reads).
NEVER_RUNS_NAMES = re.compile(
    r"^(port([-_][\w-]*)?\.sh|performance\.ya?ml|vectors\.json)$", re.IGNORECASE
)
# A library the adapter pip-installs ships its examples and its own image recipes
# (docker/) for other users; the adapter runs neither.
LIBRARY_HARMLESS_DIRS = frozenset({"examples", "example", "docker"})
# Of the blocking files, the ones that alone leave a move a no-op when the adapter never runs them
# (catalog_view.unrun_build_files): a shell script no adapter file or recipe names, and a
# Makefile when no adapter file runs make.
SCRIPT_SUFFIXES = frozenset({".sh", ".bash"})
MAKEFILE = "makefile"
BLOCKING_SUFFIXES = {
    *SCRIPT_SUFFIXES,
    ".service",
    ".env",
    ".ini",
    ".cfg",
    ".conf",
    ".toml",
    ".yaml",
    ".yml",
    ".json",
    ".patch",
    ".diff",
    ".dockerfile",
    ".jinja",
}
BLOCKING_NAMES = re.compile(
    rf"^(dockerfile.*|docker-compose.*|compose.*|{MAKEFILE}|\.env(\.[\w-]+)?|"
    r"(requirements|constraints).*\.txt)$",
    re.IGNORECASE,
)
LAUNCH_WORDS = (
    r"(launch|serve|server|run|start|entry|entrypoint|wrapper|deploy|vllm|sglang)"
)
LAUNCH_SCRIPT = re.compile(rf"^{LAUNCH_WORDS}[-_a-z0-9]*\.py$", re.IGNORECASE)
# A launch word at a name-token boundary (start, or after - _ . or a digit) in a path
# part: a shell script so named, or inside such a directory, is a launch path.
LAUNCH_NAMED = re.compile(rf"(?:^|[-_.\d]){LAUNCH_WORDS}", re.IGNORECASE)
LOCK_FILES = {"package-lock.json", "composer.lock", "tsconfig.json"}
COMPARE_FILE_LIMIT = 300  # GitHub's compare lists at most this many files
# What a recipe never runs, wherever it sits: documentation, pictures and licence texts.
DOC_SUFFIXES = {".md", ".rst", ".png", ".jpg", ".jpeg", ".gif", ".svg", ".webp"}
DOC_NAMES = re.compile(
    r"^((licen[cs]e|notice|copying|authors|changelog)([.-].*)?|\.gitignore)$",
    re.IGNORECASE,
)


def never_runs_dir(name: str, *, top: bool = False) -> bool:
    """A directory no recipe runs anything from (``top``: at the repository root)."""
    return (
        (top and name.lower() in HARMLESS_DIRS)
        or name.lower() in NEVER_RUNS_DIRS
        or bool(OTHER_HARDWARE.match(name))
    )


def never_runs(path: str) -> bool:
    """The one noise rule of the refresh and the kit-moved signal.

    A path no recipe runs by where it sits or what it is: under a top-level docs, tests,
    bench, CI, pictures or website directory, under a ``never_runs_dir`` at any depth, a
    porting script, a performance record or a vectors.json test file.
    """
    pure = PurePosixPath(path)
    return (
        any(
            never_runs_dir(part, top=index == 0)
            for index, part in enumerate(pure.parts[:-1])
        )
        or NEVER_RUNS_NAMES.match(pure.name) is not None
    )


def is_blocking(path: str, harmless: frozenset[str] = frozenset()) -> bool:
    """Whether a changed upstream path can alter what a recipe launches."""
    pure = PurePosixPath(path)
    if never_runs(path) or (pure.parts and pure.parts[0].lower() in harmless):
        return False
    name = pure.name
    if name in LOCK_FILES:
        return False
    return bool(
        pure.suffix.lower() in BLOCKING_SUFFIXES
        or BLOCKING_NAMES.match(name)
        or LAUNCH_SCRIPT.match(name)
    )


def _in_dirs(path: str, directories: frozenset[str]) -> bool:
    parts = PurePosixPath(path).parts
    return bool(parts) and parts[0].lower() in directories


def runs(path: str) -> bool:
    """Whether a changed upstream file can change what a recipe runs.

    Documentation, benchmarks, tests, CI, pictures, licence texts and what ``never_runs``
    names cannot: a move that changes only those is not a refresh, however the adapter
    uses the repository.
    """
    return not (never_runs(path) or documentation(path))


def documentation(path: str) -> bool:
    """A README, licence or other text file, by its name."""
    pure = PurePosixPath(path)
    return pure.suffix.lower() in DOC_SUFFIXES or bool(DOC_NAMES.match(pure.name))


def runs_all(_name: str) -> bool:
    """No changed file is one the adapter never runs (nothing waived)."""
    return False


def nothing_runs(
    comparison: Comparison,
    mirrored: set[str] | frozenset[str],
    harmless: frozenset[str] = frozenset(),
    unrun: Callable[[str], bool] = runs_all,
) -> bool:
    """Whether a complete comparison changed only files no recipe runs.

    ``unrun`` names the scripts and Makefiles this adapter never runs
    (``catalog_view.unrun_build_files``).
    """
    names = {f["filename"] for f in comparison.files} | {
        f["previous_filename"] for f in comparison.files if "previous_filename" in f
    }
    return not comparison.truncated and not any(
        (runs(name) and not _in_dirs(name, harmless) and not unrun(name))
        or name in mirrored
        for name in names
    )


def content_digest(pairs: Iterable[tuple[str, str]]) -> str:
    """The content identity of judged files: sha256 over their sorted ``path\\0blob``.

    Never a head or a commit: an upstream move that leaves these blobs alone keeps the
    digest, as with the kit-moved signal's key. A review issue's finding keys on it.
    """
    text = "\n".join(f"{path}\0{blob}" for path, blob in sorted(pairs))
    return hashlib.sha256(text.encode()).hexdigest()


# ---------------------------------------------------------------------------
# The pinning rule
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Target:
    """What the pinning rule selects for one upstream repository."""

    provider: str
    repo: str
    sha: str
    date: str
    ref: str | None  # tag for a published version, None when following the head
    version: str | None  # upstream's version spelling (no leading "v")
    url: str
    notes: str | None = None
    access_status: str | None = None
    branch: str | None = None  # non-default branch the pin follows, when it does
    committed_at: str | None = None  # the commit's own timestamp (ISO 8601), when known
    archived: bool = False  # archived on GitHub (evidence)
    # False for a Hugging Face resolver answer: the commit only (public, no date); a
    # model that moved reads its date at that commit (pinning.detailed).
    detailed: bool = True


# ---------------------------------------------------------------------------
# Items: one drifted pin
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class Item:
    kind: str  # source | adapter | model
    provider: str
    repo: str
    current: str
    target: Target
    model_slug: str | None = None
    comparison: Comparison | None = None  # pin -> newest, GitHub items only
    noop: bool = False  # assessed as not worth a move (set while assessing)
    kit_pin: Any = (
        None  # a kit-declared dependency's pin: the target is the kit's, not the newest
    )
    image: tuple[str, str] | None = None  # (repository, digest) of a followed image
    # The image's build commit is not on GitHub: the move is prepared with this
    # provenance mark (vendored-upstream.json source.unverified) and goes to review.
    unverified: str | None = None
    unmark: bool = False  # the marked commit is on GitHub now: only the mark goes
    # Moving off a never-published pin to a published commit: nothing to compare with.
    uncompared: bool = False
    # An unchanged image's pin that only carries upstream's version for the recipe label:
    # it moves nothing and never has an image; it counts only when something else moves.
    version_only: bool = False
    # What the assessment judged, by content: upstream path -> blob at the target ("" when
    # gone), set by the assessment ({} when nothing judged changed). None: never judged
    # file by file, so the target itself is the content (a gated model, an image, a
    # comparison too large to list). The review issue's finding keys on it, never the head.
    judged: dict[str, str] | None = None

    @property
    def label(self) -> str:
        return f"{self.kind} {self.provider}:{self.repo}"


@dataclass(frozen=True, slots=True)
class Licence:
    """A creator repository's licence at the pin, at the new commit and at its head."""

    repo: str
    pinned: CreatorLicence
    moved: CreatorLicence
    head: CreatorLicence

    @property
    def excludes_claude(self) -> bool:
        return any(
            licence.excludes_claude for licence in (self.pinned, self.moved, self.head)
        )


@dataclass(slots=True)
class Assessment:
    recipe_id: str
    items: list[Item] = field(default_factory=list)
    unreachable: list[str] = field(default_factory=list)
    reasons: list[str] = field(default_factory=list)
    # Why a prepared move waits with its build-context group (shown in the issue, never a
    # reason: it leaves prepared/mechanical, and so the group's open pull request, alone).
    group_outcome: list[str] = field(default_factory=list)
    evidence: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)  # newer release lines: never a move
    # Why a prepared move still needs a person (an image whose build commit GitHub does
    # not serve): the edits are made, the pull request is not armed.
    held: list[str] = field(default_factory=list)
    pull_request: int | None = None  # the prepared pull request, when there is one
    edits: dict[str, bytes | None] = field(default_factory=dict)
    version: tuple[str, str] | None = None  # (version, released_at) after refresh
    members: list[str] = field(default_factory=list)  # recipes refreshed together
    # Pins a hold or a declined revision keeps where they are (labels), and whether the
    # move raised any role peak: the PR body claims only what happened.
    declined: list[str] = field(default_factory=list)
    peaks_raised: bool = False
    # The licences of the creator repositories the recipe comes from.
    licences: list[Licence] = field(default_factory=list)

    @property
    def excludes_claude(self) -> bool | None:
        """Whether only the Gemini agent may open an upstream of this recipe; None when
        no licence was read."""
        if not self.licences:
            return None
        return any(licence.excludes_claude for licence in self.licences)

    @property
    def label(self) -> str:
        return ", ".join(self.members) or self.recipe_id

    @property
    def drifted(self) -> bool:
        return bool(self.items or self.reasons)

    @property
    def mechanical(self) -> bool:
        return (
            self.drifted and not self.reasons and not self.unreachable and not self.held
        )

    @property
    def for_review(self) -> bool:
        """A move prepared as a pull request that a person merges (not armed)."""
        return bool(self.held) and not self.reasons and not self.unreachable

    @property
    def prepared(self) -> bool:
        return self.mechanical or self.for_review

    def fingerprint(self) -> str:
        text = "|".join(sorted(f"{i.kind}:{i.repo}:{i.target.sha}" for i in self.items))
        return hashlib.sha256(text.encode()).hexdigest()[:16]


# ---------------------------------------------------------------------------
# Classification
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Comparison:
    status: str
    commits: list[dict[str, Any]]
    files: list[dict[str, Any]]
    truncated: bool  # ``files`` is not every changed file
    url: str
    rewritten: str = ""  # the new head when GitHub finds no common ancestor


METADATA_ONLY = {"metadata"}

"""Creator signal: a kit we build from moved and added deployments we do not follow.

The refresh judges only the upstream files a recipe uses, so a new launch path in the
same kit (another engine tier, a changed default script) is invisible to it. This signal
compares our kit-lock pin with the observed head and lists the deployment files the move
added or changed that no adapter vendors or declares.
"""

from __future__ import annotations

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

from pydantic import BaseModel, ConfigDict

from recipe_tooling import vendored_upstream as vendored
from recipe_tooling.refresh_upstream import model as refresh_model
from recipe_tooling.upstream_drift.model import (
    SIGNAL_WORKERS,
    CreatorFinding,
    CreatorSignals,
    Observation,
    RemoteNotFound,
    SignalError,
    Watch,
)
from recipe_tooling.upstream_drift.observe import JsonClient
from recipe_tooling.vendored_manifest import VendoredManifest

MAX_LISTED_FILES = 60
README_LINES = 12
UNRELATED = "unrelated"  # GitHub's compare 404: no common ancestor with the head
# What deploys a model: scripts, units, compose and image files, patches and configs.
DEPLOYMENT_SUFFIXES = frozenset(
    refresh_model.BLOCKING_SUFFIXES - {".json", ".ini", ".cfg", ".conf"}
)
DEPLOYMENT_NAMES = refresh_model.BLOCKING_NAMES
# Measurements and their logs never deploy anything, at any depth.
NOT_DEPLOYMENT_DIRS = frozenset(
    refresh_model.HARMLESS_DIRS | {"results", "logs", "raw"}
)


def deployment_file(path: str) -> bool:
    """Whether a changed kit file can be (part of) a way to serve a model."""
    pure = PurePosixPath(path)
    if any(part.lower() in NOT_DEPLOYMENT_DIRS for part in pure.parts[:-1]):
        return False
    name = pure.name
    return bool(
        pure.suffix.lower() in DEPLOYMENT_SUFFIXES
        or DEPLOYMENT_NAMES.match(name)
        or ".env." in name.lower()
        or refresh_model.LAUNCH_SCRIPT.match(name)
    )


@dataclass(slots=True)
class KitPins:
    repo: str
    pins: set[str] = field(default_factory=set)
    used: set[str] = field(
        default_factory=set
    )  # upstream paths an adapter vendors or declares


def adapter_kits(root: Path) -> tuple[dict[str, KitPins], list[SignalError]]:
    """Kit repository (lowercase) -> its kit-lock pins and the paths our adapters use."""
    kits: dict[str, KitPins] = {}
    errors: list[SignalError] = []
    for adapter in vendored.adapter_dirs(root):
        lock = adapter / vendored.KIT_LOCK
        if not lock.is_file():
            continue
        try:
            kit = json.loads(lock.read_text(encoding="utf-8"))["kit"]
            repo, commit = str(kit["repo"]), str(kit["commit"])
            entry = kits.setdefault(repo.lower(), KitPins(repo))
            entry.pins.add(commit)
            manifest_path = adapter / vendored.MANIFEST
            if manifest_path.is_file():
                manifest = VendoredManifest.model_validate_json(
                    manifest_path.read_text(encoding="utf-8")
                )
                if manifest.kit is not None:
                    entry.used |= {d.file for d in manifest.kit.dependencies.values()}
                entry.used |= _vendored_paths(adapter, manifest, repo)
        except (OSError, ValueError, KeyError, TypeError) as error:
            errors.append(
                SignalError(
                    subject=adapter.relative_to(root).as_posix(),
                    detail=str(error)[:256],
                )
            )
    return kits, errors


class CompareFile(BaseModel):
    model_config = ConfigDict(extra="ignore", frozen=True)

    filename: str
    status: str
    sha: str | None = None  # absent for a submodule or an oversized file
    patch: str | None = None


class Compare(BaseModel):
    """The fields of a GitHub compare this signal reads."""

    model_config = ConfigDict(extra="ignore", frozen=True)

    status: str
    ahead_by: int = 0
    files: list[CompareFile] = []


def _vendored_paths(adapter: Path, manifest: VendoredManifest, repo: str) -> set[str]:
    """The upstream paths of ``repo`` that the adapter's files are copies of.

    An ``also`` file keeps its path; a source file maps through the manifest's renames
    (the mapping ``check-vendored-upstream`` verifies the bytes with).
    """
    paths: set[str] = set()
    for source, files in vendored.vendored_files(adapter, manifest).items():
        if source.lower() != repo.lower():
            continue
        for rel in files:
            if any(rel.startswith(tuple(e.files)) for e in manifest.also):
                paths.add(rel)
            else:
                paths.update(
                    vendored.candidates(rel, manifest.renamed, manifest.renamed_dirs)
                )
    return paths


def _readme_added(files: list[CompareFile]) -> list[str]:
    patch = next(
        (
            f.patch
            for f in files
            if "/" not in f.filename
            and PurePosixPath(f.filename).stem.lower() == "readme"
        ),
        None,
    )
    added = [
        line[1:].strip()[:200]
        for line in (patch or "").splitlines()
        if line.startswith("+") and not line.startswith("+++") and line[1:].strip()
    ]
    return added[:README_LINES]


def match_kit_move(
    kit: KitPins,
    head: str,
    compares: dict[str, Compare],
    recipe_slugs: list[str],
) -> CreatorFinding | None:
    """The finding for one moved kit, judged from its newest pin (fewest commits behind)."""
    usable = {
        pin: compare
        for pin, compare in compares.items()
        if compare.status in {"ahead", "diverged", UNRELATED}
    }
    if not usable:
        return None
    pin = min(
        usable, key=lambda p: (usable[p].status == UNRELATED, usable[p].ahead_by, p)
    )
    files = usable[pin].files
    rewritten = usable[pin].status == UNRELATED
    truncated = len(files) >= refresh_model.COMPARE_FILE_LIMIT
    flagged = sorted(
        (f.filename, f.status, f.sha or "")
        for f in files
        if f.status != "removed"
        and deployment_file(f.filename)
        and f.filename not in kit.used
    )
    # A cut list or a rewritten history may hide a new deployment: always a finding.
    if not flagged and not (truncated or rewritten):
        return None
    # Content identity, never the head (a noop move leaves our pin, so a head-keyed
    # issue would file again on every move): the flagged files' blobs, and for a
    # rewritten history the pin it lost. A closed issue stays closed while later moves
    # touch only docs or results; a changed or new deployment file files again.
    identity = "\n".join(f"{name}\0{sha}" for name, _, sha in flagged)
    if rewritten:
        identity = f"rewritten\0{pin}"
    digest = hashlib.sha256(identity.encode()).hexdigest()[:12]
    listed = [f"{status} {name}" for name, status, _ in flagged]
    if len(listed) > MAX_LISTED_FILES:
        more = f"... and {len(listed) - MAX_LISTED_FILES} more"
        listed = [*listed[:MAX_LISTED_FILES], more]
    detail = (
        f"{len(flagged)} deployment file(s) added or changed since our pin that no "
        "adapter vendors"
    )
    if rewritten:
        detail = "the kit's history no longer contains our pin; review it at the head"
    elif truncated:
        detail += (
            f"; the compare stopped at {refresh_model.COMPARE_FILE_LIMIT} files, "
            "more may be missing"
        )
    return CreatorFinding(
        kind="kit-moved",
        label="upstream-kit-moved",
        dedupe_key=f"kit-moved:{kit.repo}@{digest}".lower(),
        source_repo=kit.repo,
        source_commit=pin,
        linked_repo=kit.repo,
        linked_commit=head,
        recipe_slugs=recipe_slugs,
        matched_family=None,
        detail=detail,
        changed_files=listed,
        readme_added=_readme_added(files),
    )


def scan_kit_moves(
    root: Path,
    observations: list[Observation],
    watches: list[Watch],
    client: JsonClient,
) -> CreatorSignals:
    """One finding per moved kit; heads come from this run's default-branch observations."""
    kits, errors = adapter_kits(root)
    heads = {
        o.repository.lower(): o.observed_revision
        for o in observations
        if o.provider == "github"
        and o.policy == "default-branch"
        and o.observed_revision is not None
    }

    def compare(repo: str, pin: str, head: str) -> Compare:
        try:
            document = client.json(
                f"https://api.github.com/repos/{repo}/compare/{pin}...{head}?per_page=1",
                "github",
            )
        except RemoteNotFound:
            # A force-push or rewrite: the head shares no history with our pin.
            return Compare(status=UNRELATED)
        return Compare.model_validate(document)

    def scan(key: str) -> CreatorFinding | SignalError | None:
        kit, head = kits[key], heads[key]
        assert head is not None
        try:
            compares = {pin: compare(kit.repo, pin, head) for pin in sorted(kit.pins)}
        except (RuntimeError, ValueError) as error:
            return SignalError(subject=kit.repo, detail=str(error)[:256])
        slugs = sorted(
            w.entity.rsplit("/", 1)[1]
            for w in watches
            if w.entity.startswith("recipe/") and w.repository.lower() == key
        )
        return match_kit_move(kit, head, compares, slugs)

    moved = sorted(k for k in kits if heads.get(k) and heads[k] not in kits[k].pins)
    with ThreadPoolExecutor(max_workers=SIGNAL_WORKERS) as pool:
        outcomes = list(pool.map(scan, moved))
    return CreatorSignals(
        findings=[o for o in outcomes if isinstance(o, CreatorFinding)],
        signal_errors=errors + [o for o in outcomes if isinstance(o, SignalError)],
    )

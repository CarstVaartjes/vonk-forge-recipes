"""Creator signal: a kit we build from changed what it deploys since our pins.

The refresh judges a kit move only by what a recipe uses, so a new launch path in the
same kit (another engine tier, a changed default script) is invisible to it. This signal
compares the content of our kit-lock pins with the kit's default branch head (never a
release: a stale release would hide the head for good) and lists every deployment file
whose blob differs from a pin, unless a pin carries that blob inside a directory its own
adapters use or it is a shell script or Makefile no adapter names, with no launch word in
its path and away from every file an adapter uses (a creator's test and bisect scripts
are no tier), and every file an adapter vendors or declares that changed or went away.
"""

from __future__ import annotations

import base64
import hashlib
import json
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any

from pydantic import BaseModel, ConfigDict

from recipe_tooling import kindling_v2
from recipe_tooling import vendored_upstream as vendored
from recipe_tooling.refresh_upstream import model as refresh_model
from recipe_tooling.refresh_upstream.catalog_view import (
    adapter_texts,
    judges_whole_kit,
    kit_citation_scope,
    unnamed_build_files,
)
from recipe_tooling.upstream_clients import ProviderTooLarge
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
from recipe_tooling.vendored_manifest import ManifestSuccessor, VendoredManifest

API = "https://api.github.com/repos"
MAX_LISTED_FILES = 60
README_LINES = 12
# What deploys a model: scripts, units, compose and image files, patches and configs.
DEPLOYMENT_SUFFIXES = frozenset(
    refresh_model.BLOCKING_SUFFIXES - {".json", ".ini", ".cfg", ".conf"}
)
DEPLOYMENT_NAMES = refresh_model.BLOCKING_NAMES


def deployment_file(path: str) -> bool:
    """Whether a kit file can be (part of) a way to serve a model on a Spark.

    What never runs is the refresh's own rule (``refresh_model.never_runs``).
    """
    pure = PurePosixPath(path)
    if refresh_model.never_runs(path):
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
    # Each kit-lock pin -> the upstream paths its adapters vendor or declare.
    pins: dict[str, set[str]] = field(default_factory=dict)
    # The pins an adapter builds from whole: they cover the kit's whole tree.
    whole: set[str] = field(default_factory=set)
    # A shell script or Makefile none of the kit's adapters names (``unnamed_build_files``).
    unrun: Callable[[str], bool] = refresh_model.runs_all
    # Each pin -> the v2 selections (top-level ``successor``) its adapters run.
    successors: dict[str, list[ManifestSuccessor]] = field(default_factory=dict)


def adapter_kits(root: Path) -> tuple[dict[str, KitPins], list[SignalError]]:
    """Kit repository (lowercase) -> its kit-lock pins and the paths our adapters use."""
    kits: dict[str, KitPins] = {}
    texts: dict[str, dict[str, str]] = {}
    errors: list[SignalError] = []
    lockless: list[Path] = []
    for adapter in vendored.adapter_dirs(root):
        lock = adapter / vendored.KIT_LOCK
        if not lock.is_file():
            lockless.append(adapter)
            continue
        try:
            kit = json.loads(lock.read_text(encoding="utf-8"))["kit"]
            repo, commit = str(kit["repo"]), str(kit["commit"])
            used = kits.setdefault(repo.lower(), KitPins(repo)).pins.setdefault(
                commit, set()
            )
            manifest_path = adapter / vendored.MANIFEST
            if manifest_path.is_file():
                manifest = VendoredManifest.model_validate_json(
                    manifest_path.read_text(encoding="utf-8")
                )
                if manifest.kit is not None:
                    owns = (
                        manifest.source is not None
                        and manifest.source.repo.lower() == repo.lower()
                    )
                    if judges_whole_kit(
                        kit_citation_scope(adapter, repo),
                        owns_adapter=owns,
                        declared_whole=manifest.kit.whole is not False,
                    ):
                        kits[repo.lower()].whole.add(commit)
                    used |= {d.file for d in manifest.kit.dependencies.values()}
                used |= _vendored_paths(adapter, manifest, repo)
                _add_successor(kits[repo.lower()], commit, manifest)
            name = adapter.relative_to(root).as_posix()
            texts.setdefault(repo.lower(), {}).update(
                (f"{name}/{rel}", text)
                for rel, text in adapter_texts(adapter, {}).items()
            )
        except (OSError, ValueError, KeyError, TypeError) as error:
            errors.append(
                SignalError(
                    subject=adapter.relative_to(root).as_posix(),
                    detail=str(error)[:256],
                )
            )
    for adapter in lockless:
        _add_vendored_tiers(root, adapter, kits, errors)
    for key, found in texts.items():
        kits[key].unrun = unnamed_build_files(found)
    return kits, errors


def _add_successor(kit: KitPins, commit: str, manifest: VendoredManifest) -> None:
    """The adapter's v2 selections (``successor``) and their two files, used at ``commit``."""
    for selection in manifest.successor:
        kit.pins.setdefault(commit, set()).update(kindling_v2.files(selection.model))
        kit.successors.setdefault(commit, []).append(selection)


def _add_vendored_tiers(
    root: Path,
    adapter: Path,
    kits: dict[str, KitPins],
    errors: list[SignalError],
) -> None:
    """An adapter with no kit-lock that vendors tier dirs of a kit another adapter locks.

    One kit can serve several recipes from one adapter (a kit-lock binds one primary
    Model by repo and revision, so it cannot): the manifest's ``source`` is then the pin
    and its vendored files are the paths we carry at it. Only a repository a kit-lock
    already names counts, so no plain vendored upstream becomes a kit.
    """
    manifest_path = adapter / vendored.MANIFEST
    name = adapter.relative_to(root).as_posix()
    try:
        if not manifest_path.is_file():
            return
        manifest = VendoredManifest.model_validate_json(
            manifest_path.read_text(encoding="utf-8")
        )
        if manifest.source is None or manifest.source.repo.lower() not in kits:
            return
        repo = manifest.source.repo
        kits[repo.lower()].pins.setdefault(manifest.source.commit, set()).update(
            _vendored_paths(adapter, manifest, repo)
        )
        _add_successor(kits[repo.lower()], manifest.source.commit, manifest)
    except (OSError, ValueError, KeyError, TypeError) as error:
        errors.append(SignalError(subject=name, detail=str(error)[:256]))


class TreeEntry(BaseModel):
    model_config = ConfigDict(extra="ignore", frozen=True)

    path: str
    type: str
    sha: str


class Tree(BaseModel):
    """The fields of a recursive GitHub tree this signal reads."""

    model_config = ConfigDict(extra="ignore", frozen=True)

    tree: list[TreeEntry] = []
    truncated: bool = False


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


def readme_path(files: dict[str, str]) -> str | None:
    """The kit's top-level README, whatever its spelling."""
    return next(
        (
            path
            for path in sorted(files)
            if "/" not in path and PurePosixPath(path).stem.lower() == "readme"
        ),
        None,
    )


def readme_added(target: str, pins: list[str]) -> list[str]:
    """The first README lines at the target that no pin's README has."""
    known = {line.strip() for text in pins for line in text.splitlines()}
    added: list[str] = []
    for raw in target.splitlines():
        line = raw.strip()[:200]
        if line and raw.strip() not in known and line not in added:
            added.append(line)
    return added[:README_LINES]


def _file_identity(path: str, blob: str, *old: str) -> str:
    """One flagged file: its path and head blob, and in ``judged`` the blob of one pin
    it differs from (none in the issue key, which predates it)."""
    return "\0".join((path, blob, *old))


def match_kit_move(
    kit: KitPins,
    head: str,
    head_files: dict[str, str],
    pin_files: dict[str, dict[str, str] | None],
    recipe_slugs: list[str],
    readme: list[str] | None = None,
    unlisted: dict[str, str] | None = None,
    same: frozenset[tuple[str, str]] = frozenset(),
) -> CreatorFinding | None:
    """The finding for one kit: its files at ``head`` against each pin's.

    ``pin_files`` maps a pin to its path -> blob listing, None when GitHub no longer has
    the commit: it carries no file. A file an adapter vendors or declares is flagged when
    it differs from a pin that uses it (or went away); any other deployment file when it
    differs from any pin, unless a pin carries its head blob inside a directory that
    pin's adapters use (its scope): that recipe's author judged what sits beside the
    files they follow, so a tier added between two pins is not lost behind the newer
    one unless the newer pin's scope holds it; a pin an adapter builds from whole
    (manifest ``kit.whole``, the default) has the whole tree as its scope. A shell
    script or Makefile none of the kit's adapters names (``KitPins.unrun``) with no
    launch word (launch, serve, run, start, ...) at a name-token boundary in its path,
    and not in a directory holding a file an adapter uses, is the creator's own tooling,
    no tier. Blobs, not commits, decide: a mode change
    or a rewritten history with the same files is no change.
    ``unlisted`` maps a changed top-level directory GitHub cannot list (too large) to
    its tree at the head: always flagged, keyed on that tree. ``same`` holds each
    ``(pin, path)`` of a v2 model definition whose change leaves what every selection of
    that pin launches unchanged (``selections_unchanged``): no change for that pin.
    """
    lost = sorted(pin for pin, files in pin_files.items() if files is None)
    known = {pin: files or {} for pin, files in pin_files.items()}
    # path, status, blob, used, the blobs of the pins it differs from
    flagged: list[tuple[str, str, str, bool, tuple[str, ...]]] = []
    differs = dict.fromkeys(known, 0)
    # A pin's scope: the directories of the files its adapters use ("" is the root);
    # a whole-kit pin's scope is the root.
    scopes = {
        pin: {""} if pin in kit.whole else {p.rpartition("/")[0] for p in paths}
        for pin, paths in kit.pins.items()
    }

    # A script beside any file an adapter uses sits on a launch path.
    beside = {p.rpartition("/")[0] for paths in kit.pins.values() for p in paths}

    def tooling(path: str) -> bool:
        """A script or Makefile no adapter names, with no launch word in its path and
        away from every file an adapter uses: a creator's own test, bisect or
        upstreaming tooling, no tier."""
        return (
            kit.unrun(path)
            and path.rpartition("/")[0] not in beside
            and not any(
                refresh_model.LAUNCH_NAMED.search(part)
                for part in PurePosixPath(path).parts
            )
        )

    def covered(path: str, blob: str) -> bool:
        return any(
            known[pin].get(path) == blob
            and any(d == "" or path.startswith(f"{d}/") for d in scopes.get(pin, ()))
            for pin in known
        )

    for path, blob in sorted(head_files.items()):
        users = [pin for pin, paths in kit.pins.items() if path in paths]
        # A file an adapter uses is judged wherever it sits; only its docs are not. Any
        # other deployment file is, unless it is a creator's own tooling.
        if not (
            (users and not refresh_model.documentation(path))
            or (deployment_file(path) and not tooling(path))
        ):
            continue
        stale = [
            pin
            for pin in users or known
            if known[pin].get(path) != blob and (pin, path) not in same
        ]
        if not stale or (not users and covered(path, blob)):
            continue
        for pin in stale:
            differs[pin] += 1
        added = all(path not in known[pin] for pin in stale)
        status = "added" if added else "modified"
        olds = tuple(sorted(known[pin].get(path, "") for pin in stale))
        flagged.append((path, status, blob, bool(users), olds))
    gone: dict[str, set[str]] = {}  # a file we use went away -> its pins' blobs
    for pin, paths in kit.pins.items():
        for path in paths - head_files.keys():
            if path in known[pin] and not refresh_model.documentation(path):
                gone.setdefault(path, set()).add(known[pin][path])
    flagged.extend(
        (path, "removed", "", True, tuple(sorted(olds)))
        for path, olds in sorted(gone.items())
    )
    flagged.extend(
        (f"{name}/", "too large to list, review", tree, False, ())
        for name, tree in sorted((unlisted or {}).items())
    )
    if not flagged:
        return None
    # Content identity, never the head (a noop move leaves our pin, so a head-keyed
    # issue would file again on every move): the flagged files' blobs. A closed issue
    # stays closed while later moves touch only docs or results; a changed or new
    # deployment file files again. ``judged`` keeps each file with each pin blob it
    # differs from, so a finding whose every file the closed issues of the kit
    # together already judged (a narrower rule, a pin that caught up) files nothing
    # (``file_issues``), while a creator revert to a judged blob past a newer pin does.
    identity = "\n".join(_file_identity(f[0], f[2]) for f in sorted(flagged))
    digest = hashlib.sha256(identity.encode()).hexdigest()[:12]
    # One entry per stale pin blob, so a pin that catches up or a new pin with a judged
    # blob leaves a subset.
    judged = sorted(
        {
            hashlib.sha256(_file_identity(path, blob, *old).encode()).hexdigest()[:16]
            for path, _, blob, _, olds in flagged
            for old in ([(o,) for o in olds] or [()])
        }
    )
    # What an adapter uses first, so the cap never hides it.
    listed = [
        f"{status} {path}" + (" (an adapter uses it)" if used else "")
        for path, status, _, used, _ in sorted(flagged, key=lambda f: not f[3])
    ]
    if len(listed) > MAX_LISTED_FILES:
        more = f"... and {len(listed) - MAX_LISTED_FILES} more"
        listed = [*listed[:MAX_LISTED_FILES], more]
    detail = f"{len(flagged)} deployment file(s) at the default branch head differ from our pin"
    if lost:
        detail += (
            f"; the kit's history no longer has our pin {', '.join(p[:12] for p in lost)}"
            ", so it carries no file"
        )
    return CreatorFinding(
        kind="kit-moved",
        label="upstream-kit-moved",
        dedupe_key=f"kit-moved:{kit.repo}@{digest}".lower(),
        source_repo=kit.repo,
        # The pin the list is measured from: the one most flagged files differ from.
        source_commit=max(differs, key=lambda pin: (differs[pin], pin)),
        linked_repo=kit.repo,
        linked_commit=head,
        recipe_slugs=recipe_slugs,
        matched_family=None,
        detail=detail,
        changed_files=listed,
        readme_added=readme or [],
        judged=judged,
    )


def selections_unchanged(
    kit: KitPins,
    head_files: dict[str, str],
    pin_files: dict[str, dict[str, str] | None],
    read: Callable[[str], str],
) -> frozenset[tuple[str, str]]:
    """Each ``(pin, path)`` of a v2 model definition that changed since the pin while
    every selection of it at that pin launches the same (``kindling_v2.identities``).

    ``read`` returns a blob's text by its sha.
    """

    def reader(files: dict[str, str]) -> Callable[[str], Any]:
        return lambda path: json.loads(read(files[path])) if path in files else None

    # Sequential on purpose: each read is a GitHub API call, and parallel reads trip its
    # secondary rate limit.
    same: set[tuple[str, str]] = set()
    for pin, selections in kit.successors.items():
        old = pin_files.get(pin) or {}
        for model in sorted({s.model for s in selections}):
            paths = kindling_v2.files(model)
            if all(old.get(p) == head_files.get(p) for p in paths):
                continue
            chosen = [s for s in selections if s.model == model]
            try:
                unchanged = kindling_v2.identities(
                    chosen, reader(old)
                ) == kindling_v2.identities(chosen, reader(head_files))
            except (ValueError, KeyError, TypeError, AttributeError):
                continue  # a definition that does not read is judged, alone
            if unchanged:
                same |= {(pin, path) for path in paths}
    return frozenset(same)


def scan_kit_moves(
    root: Path,
    observations: list[Observation],
    watches: list[Watch],
    client: JsonClient,
) -> CreatorSignals:
    """One finding per kit that changed since a pin; heads come from this run's observations."""
    kits, errors = adapter_kits(root)
    heads = {
        o.repository.lower(): o.observed_revision
        for o in observations
        if o.provider == "github"
        and o.policy == "default-branch"
        and o.observed_revision is not None
    }

    def get(path: str) -> Any:
        return client.json(f"{API}/{path}", "github")

    class Unlisted(RuntimeError):
        """GitHub cannot list a tree whole (cut at its limit, or over our size bound).

        A RuntimeError, so an unlistable root tree is that kit's signal error."""

    def tree(repo: str, ref: str) -> list[TreeEntry] | None:
        """One tree's entries (``<sha>?recursive=1``: everything under it)."""
        try:
            document = get(f"{repo}/git/trees/{ref}")
        except RemoteNotFound:
            return None  # GitHub no longer has the commit
        except RuntimeError as error:
            if isinstance(error.__cause__, ProviderTooLarge):
                raise Unlisted from error
            raise
        listing = Tree.model_validate(document)
        if listing.truncated:
            raise Unlisted
        return listing.tree

    def listings(
        kit: KitPins, head: str
    ) -> tuple[dict[str, str], dict[str, dict[str, str] | None], dict[str, str]]:
        """Path -> blob of the head and of each pin (None: GitHub lost it), and the
        changed top-level directories GitHub cannot list (name -> tree at the head).

        Read top-level directory by directory: one whose tree is the same at the head
        and every pin cannot differ, and one that never runs (a creator's experiments
        can be tens of thousands of files) is not read unless an adapter uses a file in
        it. Calls are sequential on purpose: one rate-limited token serves the whole
        run and the kits already fan out over a pool of SIGNAL_WORKERS.
        """
        roots = {c: tree(kit.repo, c) for c in {head, *kit.pins}}
        if roots[head] is None:
            raise ValueError(f"GitHub has no tree for {head[:12]}")
        tops = {c: {e.path: e for e in r or []} for c, r in roots.items()}
        used = {p.split("/", 1)[0] for paths in kit.pins.values() for p in paths}
        names = {name for top in tops.values() for name in top}
        changed = {
            name
            for name in names
            if (name in used or not refresh_model.never_runs_dir(name, top=True))
            and len({e.sha if (e := tops[c].get(name)) else None for c in tops}) > 1
        }
        subtrees: dict[str, dict[str, str] | None] = {}  # tree sha -> path -> blob
        unlisted: dict[str, str] = {}

        def files(commit: str) -> dict[str, str]:
            found: dict[str, str] = {}
            for name, entry in tops[commit].items():
                if entry.type == "blob":
                    found[name] = entry.sha
                elif entry.type == "tree" and name in changed:
                    if entry.sha not in subtrees:
                        try:
                            listed = tree(kit.repo, f"{entry.sha}?recursive=1") or []
                            subtrees[entry.sha] = {
                                e.path: e.sha for e in listed if e.type == "blob"
                            }
                        except Unlisted:
                            subtrees[entry.sha] = None
                    within = subtrees[entry.sha]
                    if within is None:
                        head_tree = tops[head].get(name)
                        unlisted[name] = head_tree.sha if head_tree else ""
                        continue
                    found |= {f"{name}/{p}": b for p, b in within.items()}
            return found

        head_files = files(head)
        pin_files = {
            pin: None if roots[pin] is None else files(pin) for pin in sorted(kit.pins)
        }
        for name in unlisted:  # judged as a whole, never file by file on one side
            head_files = {
                p: b for p, b in head_files.items() if not p.startswith(f"{name}/")
            }
            pin_files = {
                pin: None
                if found is None
                else {p: b for p, b in found.items() if not p.startswith(f"{name}/")}
                for pin, found in pin_files.items()
            }
        return head_files, pin_files, unlisted

    def text(repo: str, blob: str) -> str:
        content = str(get(f"{repo}/git/blobs/{blob}")["content"])
        return base64.b64decode(content).decode("utf-8", "replace")

    def scan(key: str) -> CreatorFinding | SignalError | None:
        kit, head = kits[key], heads[key]
        assert head is not None
        try:
            head_files, pin_files, unlisted = listings(kit, head)
            readme: list[str] = []
            path = readme_path(head_files)
            olds = {(files or {}).get(path or "") for files in pin_files.values()}
            if path is not None and head_files[path] not in olds:
                readme = readme_added(
                    text(kit.repo, head_files[path]),
                    [text(kit.repo, blob) for blob in sorted(b for b in olds if b)],
                )
            same = selections_unchanged(
                kit, head_files, pin_files, lambda blob: text(kit.repo, blob)
            )
        except (RuntimeError, ValueError, KeyError, TypeError, AttributeError) as error:
            # One kit's unreadable answer is that kit's signal error, never the run's.
            return SignalError(subject=kit.repo, detail=str(error)[:256])
        slugs = sorted(
            w.entity.rsplit("/", 1)[1]
            for w in watches
            if w.entity.startswith("recipe/") and w.repository.lower() == key
        )
        return match_kit_move(
            kit, head, head_files, pin_files, slugs, readme, unlisted, same
        )

    moved = sorted(k for k in kits if heads.get(k) and set(kits[k].pins) != {heads[k]})
    with ThreadPoolExecutor(max_workers=SIGNAL_WORKERS) as pool:
        outcomes = list(pool.map(scan, moved))
    return CreatorSignals(
        findings=[o for o in outcomes if isinstance(o, CreatorFinding)],
        signal_errors=errors + [o for o in outcomes if isinstance(o, SignalError)],
    )

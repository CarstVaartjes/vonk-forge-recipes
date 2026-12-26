"""Checking a recipe against its lock; the upstream a command line run reads; withdrawn kits."""

from __future__ import annotations

import json
import os
import re
import sys
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from recipe_tooling import vendored_upstream
from recipe_tooling.kit_pins.consumers import consumers, kit_label
from recipe_tooling.kit_pins.declarations import declarations, read_declared
from recipe_tooling.kit_pins.image_scan import (
    EXCEPTIONS,
    image_problems,
    kit_images,
    kit_scope,
    read_exceptions,
    scan_download,
    unneeded_exception,
)
from recipe_tooling.kit_pins.model import (
    IMMUTABLE_KEYS,
    LOCK,
    MANIFEST,
    Declaration,
    KitError,
    Pin,
    adapter_of,
    is_outage,
    kit_of,
    lock_document,
    manifest_of,
    read_lock,
)
from recipe_tooling.kit_pins.upstream import (
    GitHub,
    HuggingFace,
    Registry,
    Upstream,
    _hub_api,
    _hub_inventory,
    fetch,
)
from recipe_tooling.paths import REPO_ROOT


class OutageError(KitError):
    """A kit scan that could not read its provider this run."""


def check_images(
    root: Path,
    recipes: dict[str, dict[str, Any]],
    source: Upstream,
    names: Iterable[str] | None = None,
    notice: Callable[[str], None] = lambda _message: None,
) -> list[str]:
    """The prebuilt-image rule over recipes built from a kit (one scan per kit commit).

    An exception the recipe no longer needs is reported to ``notice`` (to be removed), not
    failed: a recipe that switched to the kit's image in another change must not break the
    check on the exceptions file that change did not touch.
    """
    exceptions = read_exceptions(root)
    problems = [
        f"{EXCEPTIONS}: '{recipe_id}' is not a recipe"
        for recipe_id in sorted(set(exceptions) - set(recipes))
    ]
    wanted = {
        recipe_id: (*kit, kit_scope(recipes[recipe_id]))
        for recipe_id in sorted(names if names is not None else recipes)
        if (kit := kit_of(recipes[recipe_id])) is not None
    }
    for recipe_id in [r for r in wanted if withdrawn(root, recipes[r])]:
        notice(f"{recipe_id}: its kit is withdrawn (source.unverified); not rescanned")
        del wanted[recipe_id]

    def scan(key: tuple[str, str, str]) -> list[dict[str, Any]] | KitError:
        try:
            return kit_images(source, *key)
        except (KitError, RuntimeError, OSError) as error:  # incl. UpstreamUnanswered
            return OutageError(str(error)) if is_outage(error) else KitError(str(error))

    keys = sorted(set(wanted.values()))
    with ThreadPoolExecutor(max_workers=8) as pool:
        scans = dict(zip(keys, pool.map(scan, keys), strict=True))
    for recipe_id, key in wanted.items():
        found = scans[key]
        if isinstance(found, OutageError):
            notice(f"{recipe_id}: not checked this run: {found}")
            continue
        if isinstance(found, KitError):
            problems.append(f"{recipe_id}: {found}")
            continue
        problems.extend(
            image_problems(root, recipe_id, recipes[recipe_id], found, exceptions)
        )
        unneeded = unneeded_exception(
            recipe_id, recipes[recipe_id], root, found, exceptions
        )
        if unneeded:
            notice(f"remove the {EXCEPTIONS} entry of {unneeded}")
    return problems


# Checking that the lock is up to date


def declares_base(wanted: Iterable[Declaration]) -> bool:
    """Whether the kit declares the base the adapter's vendored files come from."""
    return any(d.name == "base" and d.datasource == "git-ref" for d in wanted)


def lock_difference(lock: dict[str, Any], expected: dict[str, Any]) -> str:
    """What differs between a committed lock and the one its kit declaration yields."""
    parts: list[str] = []
    if lock.get("kit") != expected["kit"]:
        parts.append(
            f"the lock is for kit {lock.get('kit', {}).get('commit', '?')[:12]}"
        )
    old, new = lock.get("dependencies", {}), expected["dependencies"]
    for name in sorted(set(old) | set(new)):
        if old.get(name) == new.get(name):
            continue
        fields = sorted(
            key
            for key in set(old.get(name) or {}) | set(new.get(name) or {})
            if (old.get(name) or {}).get(key) != (new.get(name) or {}).get(key)
        )
        parts.append(f"'{name}' differs in {', '.join(fields) or 'its presence'}")
    return "which declares otherwise: " + "; ".join(parts)


def check_recipe(
    root: Path,
    recipe_id: str,
    recipe: dict[str, Any],
    source: Upstream,
    notice: Callable[[str], None] = lambda _message: None,
) -> list[str]:
    """Reasons the recipe's committed lock is not what its kit declares ([] when current).

    A provider that cannot be read (registry or GitHub down, busy) is a ``notice`` (not
    checked this run), never a problem: only a mismatch we can see is one.
    """
    adapter = adapter_of(root, recipe)
    if adapter is None or not (adapter / MANIFEST).is_file():
        return []
    manifest = manifest_of(adapter)
    try:
        wanted = declarations(manifest)
    except KitError as error:
        return [f"{recipe_id}: {error}"]
    if not wanted:
        return []
    label = f"{recipe_id}"
    kit = kit_of(recipe)
    if kit is None:
        return [
            f"{label}: the recipe does not pin a kit commit (provenance.source_reference)"
        ]
    problems: list[str] = []
    if "source" in manifest and declares_base(wanted):
        problems.append(
            f"{label}: {MANIFEST} keeps a hand-authored 'source' pin beside the kit "
            "declaration; remove it (the lock derives it), or use an explicit override"
        )
    lock = read_lock(adapter)
    if lock is None:
        return [
            *problems,
            f"{label}: no {LOCK}; run tools/recipes-cli kit-pins lock {recipe_id}",
        ]
    # A withdrawn kit (GitHub no longer serves its commit) is not re-read: the lock's own
    # declaration stands, and everything below still checks it against the recipe.
    gone = withdrawn(root, recipe)
    # Offline in the resolving direction: the lock's own value is used for the pin, so
    # only the declaring file at the pinned kit commit is fetched. A provider that cannot
    # be read is a notice, and the lock's own values bind the rest, as for a withdrawn kit.
    pins = []
    for declaration in wanted:
        locked = lock.get("dependencies", {}).get(declaration.name)
        if locked is None:
            problems.append(f"{label}: {LOCK} lacks '{declaration.name}'")
            continue
        try:
            repo, ref, reason = (
                (locked["repo"], locked["ref"], locked.get("overridden"))
                if gone
                else read_declared(source, kit[0], kit[1], declaration)
            )
        except (KitError, RuntimeError, OSError) as error:
            if not is_outage(error):
                problems.append(f"{label}: {error}")
                return problems
            notice(f"{label}: lock not re-read this run: {error}")
            gone = True
            repo, ref, reason = locked["repo"], locked["ref"], locked.get("overridden")
        pins.append(
            Pin(
                declaration.name,
                repo,
                ref,
                locked.get(IMMUTABLE_KEYS[declaration.datasource], ""),
                "",
                locked.get("kind", ""),
                reason,
                declaration.datasource,
            )
        )
    expected = lock_document(kit[0], kit[1], pins)
    if lock != expected:
        problems.append(
            f"{label}: {LOCK} is stale: the recipe pins kit {kit[0]}@{kit[1][:12]}, "
            f"{lock_difference(lock, expected)}; run tools/recipes-cli kit-pins lock {recipe_id}"
        )
    problems.extend(f"{label}: {p}" for p in kit_label(adapter, *kit, pins))
    by_name = {d.name: d for d in wanted}
    for pin in pins:
        problems.extend(
            f"{label}: {p}"
            for p in consumers(root, adapter, recipe, by_name[pin.name], pin)
        )
    return problems


ROOT = REPO_ROOT


def withdrawn(root: Path, recipe: dict[str, Any]) -> bool:
    """GitHub no longer serves the recipe's kit commit, and the adapter says so.

    The manifest's ``source.unverified`` (tools/recipes-cli check-vendored-upstream) names the kit
    commit: its declaring files cannot be re-read, so the committed lock stands as the
    record instead of failing every check on a creator's deleted repository.
    """
    kit, adapter = kit_of(recipe), adapter_of(root, recipe)
    if kit is None or adapter is None:
        return False
    mark = (manifest_of(adapter).get("source") or {}).get("unverified")
    return mark is not None and mark == vendored_upstream.unverified_mark(*kit)


def cli_source() -> Upstream:
    sys.path.insert(0, str(ROOT / "tools"))
    vendored = vendored_upstream
    token = vendored._token()
    cache = Path(
        os.environ.get(
            "VONK_UPSTREAM_CACHE", Path.home() / ".cache" / "vonk-forge-upstream"
        )
    )

    def api(path: str) -> Any:
        # Commits are immutable, so a fetch by commit sha is cached; refs are not.
        match = re.match(
            r"^repos/([^/]+/[^/]+)/contents/(.+)\?ref=([0-9a-f]{40})$", path
        )
        file = None
        if match:
            file = (
                cache
                / "kit"
                / f"{match.group(1).replace('/', '__')}@{match.group(3)}"
                / (match.group(2).replace("/", "__") + ".json")
            )
            if file.is_file():
                return json.loads(file.read_text())
        document = vendored._api(path, token)
        if file is not None:
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_text(json.dumps(document, sort_keys=True))
        return document

    def images(repo: str, commit: str, scope: str) -> list[dict[str, Any]]:
        # A commit is immutable, so its scan is cached; the archive itself is not kept.
        name = f"{repo.replace('/', '__')}@{commit}{scope.replace('/', '__')}.json"
        file = cache / "kit-images" / name
        if file.is_file():
            return json.loads(file.read_text())
        found = scan_download(repo, commit, scope)
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(json.dumps(found, sort_keys=True))
        return found

    return Upstream(
        GitHub(api),
        HuggingFace(_hub_api, _hub_inventory),
        Registry(fetch),
        images,
    )

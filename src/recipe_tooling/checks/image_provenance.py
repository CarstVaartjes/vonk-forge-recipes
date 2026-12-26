"""Require a recipe that runs a published image to claim the commit the image records.

A recipe whose adapter builds ``FROM`` an image a repository publishes
(``policy/published-images.json``; ``kit_pins.consumers.followed_image``; the recipe's own
source may be another repository, a kit) runs that image, so the revision it states about
that repository (``provenance.source_reference``, the Dockerfile's
``org.opencontainers.image.revision`` label, ``vendored-upstream.json``'s
``source.commit``) must be the build commit the image records about itself
(``Registry.provenance``: its OCI revision label or its ``build-metadata.yaml``). An
image that records none, or whose registry cannot be read this run, is noted, not failed
(the digest pin is the security edge; provenance is skipped this run and re-checked when
the recipe next changes). A recipe that states no revision of the image's repository makes no
claim, and its registry is not read.

An image built from a commit GitHub does not serve is still followed by its digest (the
digest is the identity; the commit is provenance), but never silently: the recipe's
``vendored-upstream.json`` must then carry ``source.unverified`` naming that commit, and
must drop the mark once GitHub serves the commit. Whether GitHub serves it is read from
the API (404 or 422 is absent); an answer that cannot be had is noted, not failed.

An image no policy entry names (an engine's own, a creator's) is held to the same rule
through the Dockerfile's labels alone (``wrong_label``). The refresh corrects such a label
when it changes the recipe (``state_recorded_commits``).

Only recipes changed against ``--base`` (the published recipe document or a file of its
build context; an authoring-only rewrite is no change) are checked: the refresher rewrites a recipe from its image's provenance whenever the
image moves, so older claims heal on that move rather than in an unrelated change.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any, NamedTuple

from recipe_tooling import vendored_upstream as vendored
from recipe_tooling.adapter_sources import materialize_or_exit
from recipe_tooling.added_lines import ChangeError, merge_base
from recipe_tooling.build_context import adapter_dockerfiles
from recipe_tooling.dockerfile import base_images
from recipe_tooling.kit_pins import consumers as kit_consumers
from recipe_tooling.kit_pins import model as kit_lock
from recipe_tooling.kit_pins import model as kit_model
from recipe_tooling.kit_pins import upstream as kit_upstream
from recipe_tooling.paths import REPO_ROOT
from recipe_tooling.qualification.recipe_source import published_unchanged

ROOT = REPO_ROOT


def claims(
    root: Path, recipe: dict[str, Any], adapter: Path, source: str
) -> dict[str, str]:
    """Where the recipe states a revision of ``source`` -> the revision stated there.

    Only what is about ``source`` (the repository that publishes the image) is a claim
    about the image: a revision of another repository (the creator's recipe repository, a
    kit) is not what the image records.
    """
    found: dict[str, str] = {}
    kit = kit_lock.kit_of(recipe)
    if kit is not None and kit[0].lower() == source.lower():
        found["provenance.source_reference"] = kit[1]
    text = (adapter / "Dockerfile").read_text(encoding="utf-8")
    label = kit_consumers.LABEL_REVISION.search(text)
    labelled = kit_consumers.LABEL_SOURCE.search(text)
    if label is not None and (
        labelled is None or labelled.group(1).lower() == source.lower()
    ):
        found[f"{(adapter / 'Dockerfile').relative_to(root)} revision label"] = (
            label.group(1)
        )
    manifest = adapter / kit_model.MANIFEST
    if manifest.is_file():
        pinned = json.loads(manifest.read_text(encoding="utf-8")).get("source") or {}
        if (
            "commit" in pinned
            and str(pinned.get("repo", source)).lower() == source.lower()
        ):
            found[f"{manifest.relative_to(root)} source.commit"] = pinned["commit"]
    return found


class WrongLabel(NamedTuple):
    """A revision label that is not the commit the image it is about records."""

    image: str
    source: str
    stated: str
    recorded: str


def touched_recipes(
    root: Path, changed: set[str]
) -> Iterator[tuple[str, dict[str, Any], Path]]:
    """``(file name, recipe, adapter)`` of each recipe whose document or build context is
    among ``changed``."""
    for path in sorted((root / "recipes").glob("*.json")):
        recipe = json.loads(path.read_text(encoding="utf-8"))
        context = recipe["execution"]["build"]["context"]["path"].rstrip("/")
        if path.relative_to(root).as_posix() in changed or any(
            name.startswith(context + "/") for name in changed
        ):
            yield path.name, recipe, root / context


def wrong_label(
    recipe: dict[str, Any], dockerfile: Path, registry: Any
) -> WrongLabel | None:
    """The Dockerfile's source label about the image it builds ``FROM``, when it does not
    state the commit that image records.

    A label that names the recipe's own source is about the creator's files, not the
    image. An image whose own source label is another repository, or that records no
    commit, says nothing about this label.
    """
    text = dockerfile.read_text(encoding="utf-8")
    label = kit_consumers.LABEL_REVISION.search(text)
    source = kit_consumers.LABEL_SOURCE.search(text)
    kit = kit_lock.kit_of(recipe)
    if (
        label is None
        or "$" in label.group(1)  # an ARG: a build of a named commit, not the image's
        or source is None
        or (kit is not None and kit[0].lower() == source.group(1).lower())
    ):
        return None
    for base in base_images(text):
        repository, _, digest = kit_consumers.split_image(base.image)
        if digest is None:
            continue
        recorded = registry.labelled_revision(repository, digest, source.group(1))
        if recorded is not None and recorded != label.group(1):
            return WrongLabel(
                f"{repository}@{digest}", source.group(1), label.group(1), recorded
            )
    return None


def state_recorded_commits(root: Path, changed: set[str], registry: Any) -> None:
    """Correct each such label of the recipes among ``changed``. An image that cannot be
    read keeps its label: ``check`` only notes it then."""
    for _, recipe, adapter in touched_recipes(root, changed):
        if kit_consumers.followed_image(root, adapter) is not None:
            continue
        for dockerfile in adapter_dockerfiles(adapter):
            try:
                wrong = wrong_label(recipe, dockerfile, registry)
            except (RuntimeError, OSError):
                continue
            if wrong is not None:
                text = dockerfile.read_text(encoding="utf-8")
                label = f'org.opencontainers.image.revision="{wrong.stated}"'
                dockerfile.write_text(
                    text.replace(label, label.replace(wrong.stated, wrong.recorded), 1),
                    encoding="utf-8",
                )


def check(
    root: Path,
    changed: set[str],
    registry: Any,
    on_github: Callable[[str, str], bool | None] = vendored.commit_on_github,
) -> tuple[list[str], list[str]]:
    """``(problems, notes)`` for the changed recipes that run a published image."""
    problems: list[str] = []
    notes: list[str] = []
    for name, recipe, adapter in touched_recipes(root, changed):
        followed = kit_consumers.followed_image(root, adapter)
        if followed is None:
            for dockerfile in adapter_dockerfiles(adapter):
                try:
                    wrong = wrong_label(recipe, dockerfile, registry)
                except (RuntimeError, OSError) as error:  # KitError, UpstreamBusy, ...
                    notes.append(f"{name}: image not checked this run: {error}")
                    continue
                if wrong is not None:
                    problems.append(
                        f"{name} runs {wrong.image}, built from {wrong.source} "
                        f"`{wrong.recorded}`, but {dockerfile.name}'s revision label "
                        f"states `{wrong.stated[:12]}`; state the recorded commit"
                    )
            continue
        repository, _, digest, source = followed
        stated = claims(root, recipe, adapter, source)
        if (
            not stated
        ):  # nothing is claimed about the image's repository: nothing to pull
            continue
        try:
            found = registry.provenance(repository, digest, source)
        except (RuntimeError, OSError) as error:  # KitError, UpstreamBusy, timeouts
            notes.append(f"{name}: {repository}@{digest} not checked this run: {error}")
            continue
        if found is None:
            notes.append(
                f"{name}: {repository}@{digest} records no build commit of "
                f"{source}; its revision cannot be checked"
            )
            continue
        wrong = [
            f"{place} `{revision[:12]}`"
            for place, revision in stated.items()
            if revision != found[0]
        ]
        if wrong:
            problems.append(
                f"{name} runs {repository}@{digest}, built from {source} "
                f"`{found[0]}`, but states another revision: {', '.join(wrong)}"
            )
        if (
            stated
        ):  # the mark qualifies a claim; a recipe that makes none has nothing to mark
            problems += unverified_problems(
                name, adapter, source, found[0], notes, on_github
            )
    return problems, notes


def unverified_problems(
    name: str,
    adapter: Path,
    source: str,
    commit: str,
    notes: list[str],
    on_github: Callable[[str, str], bool | None],
) -> list[str]:
    """Whether the ``source.unverified`` mark says what GitHub says about ``commit``."""
    manifest = adapter / kit_model.MANIFEST
    document = (
        json.loads(manifest.read_text(encoding="utf-8")) if manifest.is_file() else {}
    )
    mark = (document.get("source") or {}).get("unverified")
    expected = vendored.unverified_mark(source, commit)
    if mark is not None and mark != expected:
        return [f"{name}: source.unverified must read '{expected}', not '{mark}'"]
    served = on_github(source, commit)
    if served is None:
        notes.append(
            f"{name}: could not tell whether GitHub serves {source} `{commit[:12]}`"
        )
        return []
    if not served and mark is None:
        return [
            (
                f"{name}: its image's build commit {source} `{commit[:12]}` is not on "
                f"GitHub; state it with source.unverified '{expected}' in "
                f"{kit_model.MANIFEST}"
            )
        ]
    if served and mark is not None:
        return [
            (
                f"{name}: {source} `{commit[:12]}` is on GitHub now; remove "
                f"source.unverified from {kit_model.MANIFEST}"
            )
        ]
    return []


def published_changes(root: Path, base: str, changed: set[str]) -> set[str]:
    """``changed`` without recipe files whose published document is unchanged.

    A recipe rewritten only in its authoring form (``file_selection``) runs what it ran:
    its claims are judged when what it runs next changes, like any untouched recipe.
    """

    commit = merge_base(root, base)
    kept: set[str] = set()
    for name in changed:
        path = root / name
        if name.startswith("recipes/") and name.endswith(".json") and path.is_file():
            earlier = subprocess.run(
                ["git", "-C", str(root), "show", f"{commit}:{name}"],
                capture_output=True,
                text=True,
                check=False,
            )
            if earlier.returncode == 0 and published_unchanged(path, earlier.stdout):
                continue
        kept.add(name)
    return kept


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--base", default="origin/main")
    arguments = parser.parse_args(argv)
    materialize_or_exit(arguments.root)  # changed_paths compares placed files with base
    try:
        changed = published_changes(
            arguments.root,
            arguments.base,
            vendored.changed_paths(arguments.root, arguments.base),
        )
        problems, notes = check(
            arguments.root, changed, kit_upstream.Registry(kit_upstream.fetch)
        )
    except (subprocess.CalledProcessError, ChangeError) as error:
        print(f"Cannot check image provenance: {error}", file=sys.stderr)
        return 2
    actions = os.environ.get("GITHUB_ACTIONS") == "true"
    for note in notes:
        print(f"::notice::{note}" if actions else note)
    for problem in problems:
        print(f"::error::{problem}" if actions else problem, file=sys.stderr)
    if problems:
        return 1
    print(
        "Every changed recipe that runs a published image claims the commit the image records."
    )
    return 0

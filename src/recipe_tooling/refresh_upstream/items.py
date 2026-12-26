"""The items a refresh collects and assesses."""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Any

from recipe_tooling import base_image_holds as base_holds
from recipe_tooling import kindling_v2, tensorfold, vendored_kit_recipe
from recipe_tooling import vendored_upstream as vendored
from recipe_tooling.kit_pins import consumers as kit_consumers
from recipe_tooling.kit_pins import declarations as kit_declarations
from recipe_tooling.kit_pins import model as kit_lock
from recipe_tooling.kit_pins import model as kit_model
from recipe_tooling.kit_pins import resolve as kit_resolve
from recipe_tooling.refresh_upstream import catalog_view as refresh_catalog_view
from recipe_tooling.refresh_upstream import classification as refresh_classification
from recipe_tooling.refresh_upstream import evidence as refresh_evidence
from recipe_tooling.refresh_upstream import http as refresh_http
from recipe_tooling.refresh_upstream import model as refresh_model
from recipe_tooling.refresh_upstream import pinning as refresh_pinning
from recipe_tooling.upstream_drift import inventory as drift_inventory
from recipe_tooling.upstream_http import UpstreamUnanswered
from vonk_forge_contracts import read_recipe


def kit_declared_models(
    recipe: dict[str, Any], directory: Path | None
) -> dict[str, Any]:
    """Slug of each Model a kit declaration pins -> that declaration (``tools/recipes-cli kit-pins``)."""
    if directory is None:
        return {}
    try:
        wanted = kit_declarations.declarations(
            refresh_catalog_view.adapter_manifest(directory)
        )
    except kit_model.KitError:
        return {}
    found: dict[str, Any] = {}
    for declaration in wanted:
        if declaration.datasource != "hf-revision":
            continue
        reference = next(
            (m for m in recipe["models"] if m["id"] == declaration.binds), None
        )
        if reference is not None:
            found[reference["model"]["slug"]] = declaration
    return found


def vendored_kit_models(
    root: Path, context: Path, document: dict[str, Any]
) -> dict[str, str]:
    """Slug of each Model a vendored creator recipe pins -> the revision it pins.

    The creator's kit is the newest the recipe may take (``vendored_kit_recipe``): a Model
    moves when the kit moves, never to the repository's head.
    """
    if not any(context.rglob("recipe.toml")) and not any(
        context.rglob(kindling_v2.MODEL)
    ):
        return {}
    typed = read_recipe(document)
    weights = vendored_kit_recipe.pinned_weights(root, typed)
    if weights is None:
        return {}
    found: dict[str, str] = {}
    for selection in typed.models:
        spec = weights.get(selection.files[0].mount.target)
        if spec is not None:
            found[selection.model.slug] = spec.split("@")[1]
    return found


KIT_MOVED_REVIEW = (
    "the kit changed its declared image or model; a whole:false kit's launch values are "
    "not judged, so review the tier's launch files, then move `source_reference` to the "
    "held kit commit and run `tools/recipes-cli kit-pins lock {slug}`"
)


def check_kit_dependencies(
    catalog_: refresh_catalog_view.Catalog,
    recipe: dict[str, Any],
    directory: Path,
    result: refresh_model.Assessment,
    kit_head: str,
    kit_source: Any,
) -> None:
    """What the kit declares at ``kit_head`` against what the recipe is locked to.

    A kit-built recipe pins only the kit; everything the kit declares (its base engine
    ref, its model revision, its image) is whatever the kit says at that commit
    (``tools/recipes-cli kit-pins``). The dependency's own newest release, revision or tag is
    information, never the proposed pin. A declaration that differs from the lock means
    the kit moved it: a review, except a revision of the same Hugging Face repository
    whose files are the catalogued ones (see ``Assessor._model``). ``tools/recipes-cli kit-pins lock``
    then derives the new pin.
    """
    kit = kit_lock.kit_of(recipe)
    if kit is None:
        return
    slug = recipe["identity"]["slug"]
    lock = kit_lock.read_lock(directory)
    try:
        wanted = kit_declarations.declarations(
            refresh_catalog_view.adapter_manifest(directory)
        )
        pins = kit_resolve.derive(
            kit[0], kit_head, wanted, kit_source, (lock or {}).get("dependencies")
        )
    except UpstreamUnanswered as error:
        result.unreachable.append(f"kit dependencies: {str(error)[:200]}")
        return
    except kit_model.KitError as error:
        result.reasons.append(
            f"the kit's declared dependencies cannot be read at {kit_head[:12]}: "
            f"{str(error)[:300]}"
        )
        return
    if lock is None:
        result.reasons.append(
            f"{vendored.KIT_LOCK} is missing; run `tools/recipes-cli kit-pins lock {slug}`"
        )
        return
    declared = {d.name: d for d in wanted}
    manifest = refresh_catalog_view.adapter_manifest(directory)
    owns = (manifest.get("source") or {}).get("repo", "").lower() == kit[0].lower()
    # a whole:false kit's launch values are not judged: a changed declaration is a review
    judged_whole = refresh_catalog_view.judges_whole_kit(
        refresh_catalog_view.kit_citation_scope(directory, kit[0]),
        owns_adapter=owns,
        declared_whole=refresh_catalog_view.whole_kit(directory),
    )
    for pin in pins:
        locked = lock.get("dependencies", {}).get(pin.name) or {}
        kit_moved = not judged_whole and locked.get("ref") != pin.ref
        try:
            newest = kit_resolve.newest_information(kit_source, pin)
        # information only: a provider that does not answer is not a failure
        except UpstreamUnanswered:
            info = f"{pin.repo}: release information unavailable (provider busy)"
        else:
            info = (
                f"{newest} is shown for information; the pin follows the kit's declaration"
                if newest
                else f"{pin.repo}: no release information"
            )
        if pin.overridden:
            result.evidence.append(
                f"### Kit dependency `{pin.name}` is overridden\n\n- {pin.repo} is "
                f"locked to `{pin.ref}` on purpose: {pin.overridden}\n- {info}\n"
            )
            continue
        if locked.get(pin.key) == pin.immutable:
            state = (
                "no longer served upstream; the locked value stays the pin"
                if pin.gone
                else "as locked"
            )
            result.evidence.append(
                f"### Kit dependency `{pin.name}`\n\n- the kit declares {pin.repo} "
                f"`{pin.ref}` (`{pin.immutable[:12]}`), {state}\n- {info}\n"
            )
            continue
        if pin.datasource == "hf-revision":
            kit_model_moved(
                catalog_,
                recipe,
                declared[pin.name],
                pin,
                locked,
                info,
                result,
                kit_moved=kit_moved,
            )
            continue
        if pin.datasource == "oci-image":
            kit_image_moved(recipe, pin, locked, info, result, kit_moved=kit_moved)
            continue
        if tensorfold.is_engine(pin.repo):
            # the move is a review below; say what the new version requires as well
            try:
                version = tensorfold.version_at(
                    kit_source.github, pin.repo, pin.immutable
                )
            except (UpstreamUnanswered, kit_model.KitError) as error:
                result.evidence.append(
                    f"- {pin.repo}: engine version not read: {str(error)[:200]}\n"
                )
            else:
                result.reasons.extend(tensorfold.missing(version, directory, recipe))
        if pin.kind == "branch" and locked.get("ref") == pin.ref:
            # the kit still names the same branch; its head moved since the lock
            result.reasons.append(
                f"the branch `{pin.ref}` of {pin.repo} that the kit declares moved from "
                f"`{str(locked.get('commit', '?'))[:12]}` to `{pin.immutable[:12]}` "
                f"({pin.date}): a kit dependency changed; review the branch's new "
                f"commits, then run `tools/recipes-cli kit-pins lock {slug}`"
            )
            result.evidence.append(
                f"### Kit dependency `{pin.name}` (branch `{pin.ref}`) moved\n\n"
                f"- locked: `{locked.get('commit', '?')}`\n- branch head now: "
                f"`{pin.immutable}` ({pin.date})\n- compare: "
                f"https://github.com/{pin.repo}/compare/{locked.get('commit', '?')}...{pin.immutable}\n"
                f"- {info}\n"
            )
            continue
        result.reasons.append(
            f"the kit declares {pin.repo} `{pin.ref}` (`{pin.immutable[:12]}`) at "
            f"{kit_head[:12]}, but the recipe is locked to {locked.get('repo', '?')} "
            f"`{locked.get('ref', '?')}` "
            f"(`{str(locked.get('commit', '?'))[:12]}`): the kit moved this dependency; "
            f"review any patches rebased on it, move the Dockerfile's commit ARG and "
            f"archive sha256 to it, then run `tools/recipes-cli kit-pins lock {slug}`"
        )
        result.evidence.append(
            f"### Kit dependency `{pin.name}` moved\n\n- locked: `{locked.get('ref', '?')}`"
            f"\n- declared now: `{pin.ref}` (`{pin.immutable}`)\n- {info}\n"
        )


def kit_image_moved(
    recipe: dict[str, Any],
    pin: Any,
    locked: dict[str, Any],
    info: str,
    result: refresh_model.Assessment,
    *,
    kit_moved: bool,
) -> None:
    """The image the kit declares is another digest than the lock holds.

    The recipe runs the kit's prebuilt image as published, so a creator who republishes
    it (a moved tag, or a kit that pins a newer digest) moves the recipe to the new digest
    of the same repository mechanically: the lock, the Dockerfile's ``FROM`` and the
    recipe's ``base_image`` follow, and the thin layer on top is rebuilt on it. Another
    repository is a review, and so is a changed declaration (not a re-resolved tag) of
    a ``whole: false`` kit: its launch values are not judged, so the image is not moved
    alone and the kit commit stays held.
    """
    slug = recipe["identity"]["slug"]
    result.evidence.append(
        f"### Kit dependency `{pin.name}` (image) moved\n\n- locked: "
        f"`{locked.get('ref', '?')}` `{locked.get('digest', '?')}`\n- declared now: "
        f"`{pin.ref}` `{pin.immutable}`\n- {info}\n"
    )
    if str(locked.get("repo", "")).lower() != pin.repo.lower():
        result.reasons.append(
            f"the kit now runs the image {pin.repo} instead of {locked.get('repo', '?')}: "
            f"another image repository is a review, then run `tools/recipes-cli kit-pins lock {slug}`"
        )
        return
    if kit_moved:
        result.reasons.append(KIT_MOVED_REVIEW.format(slug=slug))
        return
    result.items.append(
        refresh_model.Item(
            "image",
            "oci",
            pin.repo,
            str(locked.get("digest", "")),
            refresh_model.Target(
                provider="oci",
                repo=pin.repo,
                sha=pin.immutable,
                date=datetime.now(UTC).date().isoformat(),
                ref=None,
                version=None,
                url=f"https://{pin.repo}",
            ),
            kit_pin=pin,
        )
    )


def kit_model_moved(
    catalog_: refresh_catalog_view.Catalog,
    recipe: dict[str, Any],
    declaration: Any,
    pin: Any,
    locked: dict[str, Any],
    info: str,
    result: refresh_model.Assessment,
    *,
    kit_moved: bool,
) -> None:
    """The kit declares another model repository or revision than the lock holds.

    Another repository is a review. Another revision of the same repository becomes a
    model move at exactly the kit's revision (never the repository's newest), which
    ``Assessor._model`` makes mechanical only when every file but the metadata is the
    catalogued bytes.
    """
    slug = recipe["identity"]["slug"]
    was = f"{locked.get('repo', '?')}@{str(locked.get('revision', '?'))[:12]}"
    result.evidence.append(
        f"### Kit dependency `{pin.name}` (model) moved\n\n- locked: {was}\n- declared "
        f"now: {pin.repo}@{pin.immutable}{f' ({pin.date})' if pin.date else ''}\n- {info}\n"
    )
    if str(locked.get("repo", "")).lower() != pin.repo.lower():
        result.reasons.append(
            f"the kit now declares the model {pin.repo}@{pin.immutable[:12]} instead of "
            f"{was}: another model repository is a review; catalogue it with "
            f"`tools/recipes-cli catalog-hf-model`, then run `tools/recipes-cli kit-pins lock {slug}`"
        )
        return
    found = kit_consumers.bound_model(catalog_.root, recipe, declaration.binds)
    if found is None:
        result.reasons.append(
            f"the recipe's Model '{declaration.binds}' for the kit's {pin.name} is not catalogued"
        )
        return
    if kit_moved:
        result.reasons.append(KIT_MOVED_REVIEW.format(slug=slug))
        return
    document = found[1]
    result.items.append(
        refresh_model.Item(
            "model",
            "huggingface",
            pin.repo,
            document["source"]["revision"],
            refresh_model.Target(
                provider="huggingface",
                repo=pin.repo,
                sha=pin.immutable,
                date=pin.date or datetime.now(UTC).date().isoformat(),
                ref=None,
                version=None,
                url=f"https://huggingface.co/{pin.repo}/tree/{pin.immutable}",
            ),
            document["identity"]["slug"],
            kit_pin=pin,
        )
    )


def model_access_note(result: refresh_model.Assessment, repo: str, seen: str) -> None:
    """A pinned Model the provider no longer serves anonymously is evidence only.

    The pin is digest-verified and the Controller downloads with its configured token,
    so nothing here is an action for the refresh.
    """
    result.evidence.append(
        f"### Model access status: {repo}\n\n{seen} The pin and the catalog are "
        "unchanged: the revision is digest-verified and the Controller downloads with "
        "its configured token.\n"
    )


def follow_image(
    result: refresh_model.Assessment,
    http: refresh_http.Http,
    repo: str,
    current: str | None,
    image: tuple[str, str, str],
    source: Any,
    marked: str | None = None,
    kind: str = "source",
    hold: base_holds.BaseImageHold | None = None,
) -> None:
    """The pin of a recipe that runs a published image.

    What runs is the image, so the pin moves only when the tag upstream publishes as
    current names another digest, and then to the commit that image records (never the
    repository's newest commit or release, which the image may not contain). An image
    that records an older commit than the pin (behind it, or diverged and committed
    earlier) moves nothing: never downgrade. An image that records no build commit is
    a review: the recipe would claim a revision it does not run.

    An image built from a commit GitHub does not serve is still followed by its digest
    (the digest is the identity, the commit provenance): the move is prepared with the
    commit marked unverified (``marked``, the adapter's ``source.unverified``) and goes to
    review, since what changed in the files the recipe uses cannot be judged. Once GitHub
    serves the commit the mark goes, and a later move is judged as any other.

    ``kind`` is ``source`` when ``repo`` is the recipe's own source, else ``adapter``: the
    image's repository is then not the kit the recipe pins, so nothing kit-wide (the kit
    lock's commit, the kit head the declarations are read at) follows the move.

    ``current`` is the pinned commit of ``repo``; ``None`` when nothing but the image states
    it (a recipe whose source is another repository), then the pinned image's own record is
    the pin the tag is compared with.
    """
    repository, tag, pinned = image
    stated = current is not None  # else the pin is the pinned image's own record
    try:
        digest = source.oci().resolve(repository, tag)
        if digest != pinned and base_holds.moves_held_image(hold, repository):
            # A held image is not followed, so what the newer one records is no review.
            result.declined.append(f"{kind} github:{repo}")
            result.evidence.append(
                f"### Published image {repository}:{tag}\n\n- `{digest}` is not "
                f"followed: {base_holds.describe(hold)}\n"  # pyright: ignore[reportArgumentType]
            )
            return
        found = (
            None
            if digest == pinned
            else source.oci().provenance(repository, digest, repo)
        )
        if current is None and found is not None:
            recorded = source.oci().provenance(repository, pinned, repo)
            current = None if recorded is None else recorded[0]
    except (kit_model.KitError, RuntimeError, KeyError, ValueError) as error:
        result.unreachable.append(f"oci:{repository}:{tag}: {str(error)[:200]}")
        return
    if digest == pinned:
        result.evidence.append(
            f"### Published image {repository}:{tag}\n\n- unchanged at `{digest}`; the "
            f"recipe runs that image, so {repo} commits alone move nothing\n"
        )
        commit = current
        if commit is None:
            return
        unmark = marked is not None and commit_on_github(http, repo, commit) is True
        target = _commit_target(http, repo, commit, "")
        if unmark:
            result.items.append(
                refresh_model.Item(kind, "github", repo, commit, target, unmark=True)
            )
        if target.version is not None:
            # The image is unchanged but the recipe labels it with another version: the
            # item only carries the version, and is dropped unless something else moves
            # the recipe (judged when the assessment drops the no-ops).
            result.items.append(
                refresh_model.Item(
                    kind, "github", repo, commit, target, version_only=True
                )
            )
        return
    if found is None:
        result.reasons.append(
            f"{repository}:{tag} moved to `{digest}`, but that image records no build "
            f"commit of {repo} (no org.opencontainers.image.revision label, no "
            "build-metadata.yaml); review which revision it runs"
        )
        return
    commit, built = found
    if current is None:
        result.reasons.append(
            f"{repository}:{tag} moved to `{digest}`, but the pinned image "
            f"{repository}@{pinned} records no build commit of {repo} to compare it with; "
            "review which revision it runs"
        )
        return
    try:
        comparison = compare_commits(http, repo, current, commit)
    except (RuntimeError, KeyError, TypeError) as error:
        served = commit_on_github(http, repo, commit)
        if served is False or (served is True and marked is not None):
            # The new commit is unpublished, or the pin it moves from never was (its
            # mark says so): either way the changed files cannot be compared.
            unverified_image(
                result,
                http,
                repo,
                current,
                commit,
                built,
                repository,
                digest,
                source,
                published=served is True,
                kind=kind,
                claimed=stated,
            )
            return
        # GitHub could not be asked (rate limit, outage): retried on the next run.
        result.unreachable.append(
            f"{repository}@{digest} records {repo} `{commit[:12]}`, which cannot be "
            f"compared upstream: {str(error)[:200]}"
        )
        return
    if comparison.status == "behind" or (
        comparison.status == "diverged"
        and pin_is_newer_by_date(http, repo, current, commit)
    ):
        # Never downgrade: the tag names an older build (a promoted release behind a
        # pin taken from a newer main image); the pin stays until the tag passes it.
        result.evidence.append(
            f"### Published image {repository}:{tag}\n\n- `{digest}` records {repo} "
            f"`{commit[:12]}`, older than the pinned `{current[:12]}`; the pin stays\n"
        )
        return
    result.items.append(
        refresh_model.Item(
            kind,
            "github",
            repo,
            current,
            _commit_target(http, repo, commit, built),
            None,
            comparison,
            image=(repository, digest),
        )
    )


def _commit_target(
    http: refresh_http.Http, repo: str, commit: str, built: str
) -> refresh_model.Target:
    """The target of a followed image's build commit, with the version it is.

    The recipe labels what it runs with upstream's version and its date
    (docs/recipe-authoring.md section 4): the highest plain version tag GitHub knows at
    exactly that commit, dated by the tag's commit. A commit no version tag names has
    none, and the recipe's own version steps instead. GitHub not answering raises: an
    unknown answer is never read as "no version".
    """
    facts = http.repo_facts(repo)
    named = {name: tagged for name, tagged in facts.tags if tagged.oid == commit}
    tag = refresh_pinning.pick_version_tag({"name": name} for name in named)
    date = built or datetime.now(UTC).date().isoformat()
    if tag is not None:
        date = named[tag["name"]].committed_at[:10]
    return refresh_model.Target(
        provider="github",
        repo=repo,
        sha=commit,
        date=date,
        ref=None if tag is None else tag["name"],
        version=None if tag is None else tag["name"].removeprefix("v"),
        url=f"https://github.com/{repo}/commit/{commit}",
    )


def commit_on_github(http: refresh_http.Http, repo: str, commit: str) -> bool | None:
    """Whether GitHub serves the commit; ``None`` when it cannot be told (404/422: no).

    A provider that does not answer raises ``UpstreamUnanswered``: the item is not
    checked this run.
    """
    try:
        # Asked every run (never from the kept cache): a commit can vanish.
        http.github(f"repos/{repo}/commits/{commit}", stored=False)
    except refresh_http.NotFound:
        return False
    except UpstreamUnanswered:
        raise
    except RuntimeError as error:
        return False if str(error).startswith("HTTP 422") else None
    return True


def unverified_image(
    result: refresh_model.Assessment,
    http: refresh_http.Http,
    repo: str,
    current: str,
    commit: str,
    built: str,
    repository: str,
    digest: str,
    source: Any,
    *,
    published: bool = False,
    kind: str = "source",
    claimed: bool = True,
) -> None:
    """Follow an image for review when its commit cannot be compared with the pin.

    Either GitHub does not serve the image's build commit (the move carries the
    unverified mark) or the pin it moves from was never published (``published``: the
    new commit is served, so the mark goes, but there is no old side to compare).
    The mark qualifies a commit the recipe itself states (``claimed``); a recipe that
    states none of ``repo`` (its pin is the image's own record) gets no mark.
    """
    mark = None if published or not claimed else vendored.unverified_mark(repo, commit)
    result.items.append(
        refresh_model.Item(
            kind,
            "github",
            repo,
            current,
            _commit_target(http, repo, commit, built),
            image=(repository, digest),
            unverified=mark,
            uncompared=published or not claimed,
        )
    )
    if not claimed:
        result.held.append(
            f"{repository}@{digest} records {repo} `{commit[:12]}`, which is not on "
            "GitHub: the pull request follows the image by digest; the recipe states no "
            "commit of that repository, so no provenance mark is written, and what changed "
            "in the files the recipe uses cannot be compared"
        )
        return
    result.held.append(
        f"{repository}@{digest} records {repo} `{commit[:12]}`, but the pinned "
        f"`{current[:12]}` was never published on GitHub: the pull request follows the "
        "image by digest and drops the unverified mark; what changed in the files the "
        "recipe uses cannot be compared"
        if published
        else f"{repository}@{digest} records {repo} `{commit[:12]}`, which is not on "
        "GitHub: the pull request follows the image by digest with its provenance "
        f"marked unverified ({mark}); what changed in the files the recipe uses cannot "
        "be judged until upstream publishes that commit"
    )
    try:
        metadata = source.oci().build_metadata(repository, digest)
    except (kit_model.KitError, RuntimeError, KeyError, ValueError):
        metadata = None
    result.evidence.append(
        f"### What the image {repository}@{digest} shows\n\n"
        + (
            "Its `build-metadata.yaml` (image data, evidence only):\n\n"
            + refresh_evidence.fence(refresh_evidence.clip(metadata, 4000), "yaml")
            if metadata
            else "The image carries no readable `build-metadata.yaml` beyond its build commit."
        )
        + "\n"
    )


#: The reminder a moved image's Dockerfile header gets when it cannot be rewritten.
REVIEW_HEADER = "Review the Dockerfile's header comment."

#: The comment lines between a published image's LABEL block and the "Upstream recipes
#: start it with" line describe the image; FROM and LABEL own its identity, so they name none.
IMAGE_NOTE = re.compile(
    r"(?P<head>^FROM[^\n]*\n\n?LABEL[^\n]*(?:\\\n[^\n]*)*\n\n?)"
    r"(?:#[^\n]*\n)+?(?=# Upstream recipes start it with)",
    re.MULTILINE,
)


def _pinned(written: str, digest: str) -> str:
    """``written`` (``repo[:tag]@digest``) at another digest, keeping any tag it names."""
    repository, tag, _ = kit_consumers.split_image(written)
    return f"{repository}{'' if tag is None else ':' + tag}@{digest}"


def collect_items(
    catalog_: refresh_catalog_view.Catalog,
    recipe_id: str,
    http: refresh_http.Http,
    targets: Callable[[str, str], refresh_model.Target],
    kit_source: Any = None,
) -> refresh_model.Assessment:
    """Compare every pin a recipe carries with what the pinning rule selects."""
    recipe = catalog_.recipes[recipe_id]
    result = refresh_model.Assessment(recipe_id)
    seen: set[tuple[str, str]] = set()

    def consider(
        kind: str,
        provider: str,
        repo: str,
        current: str,
        slug: str | None = None,
        line: str | None = None,
        pinned: str | None = None,
    ) -> None:
        try:
            _consider(kind, provider, repo, current, slug, line, pinned)
        # not checked this run, asked again next run
        except UpstreamUnanswered as error:
            result.unreachable.append(f"{provider}:{repo}: {str(error)[:200]}")

    def _consider(
        kind: str,
        provider: str,
        repo: str,
        current: str,
        slug: str | None,
        line: str | None,
        pinned: str | None = None,
    ) -> None:
        key = (provider, repo.lower())
        if (kind != "model" and key in seen) or not refresh_model.SHA.match(current):
            return
        seen.add(key) if kind != "model" else None
        try:
            target = targets(provider, repo)
            if pinned is not None:
                # The vendored kit's pin is the newest the Model may take, not the head.
                target = replace(
                    target,
                    sha=pinned,
                    detailed=False,
                    url=f"https://huggingface.co/{repo}/tree/{pinned}",
                )
            target = refresh_pinning.detailed(http, target, current)
            if line is not None:
                note = refresh_pinning.newer_line_note(repo, line, target)
                if note is not None:
                    result.notes.append(note)
                target = refresh_pinning.resolve_github_line(http, repo, line)
        except refresh_http.NotFound:
            if kind == "model":
                model_access_note(
                    result,
                    repo,
                    "The anonymous check no longer finds the repository.",
                )
                return
            result.unreachable.append(f"{provider}:{repo} was not found upstream")
            return
        except refresh_http.AccessRestricted as error:
            if kind == "model":
                model_access_note(
                    result, repo, f"The anonymous check was restricted ({error!s})."
                )
            else:
                result.unreachable.append(
                    f"{provider}:{repo}: anonymous access status could not be verified ({error!s}); no credentials were requested"
                )
            return
        except (RuntimeError, KeyError, TypeError) as error:
            result.unreachable.append(f"{provider}:{repo}: {str(error)[:200]}")
            return
        if kind == "model" and target.access_status is not None:
            if target.access_status in {"private", "disabled"}:
                result.reasons.append(
                    f"model {repo} provider access is {target.access_status}; review or withdraw this Model. The updater will not retrieve access credentials or author a replacement."
                )
            elif target.access_status == "unknown":
                model_access_note(
                    result,
                    repo,
                    "The anonymous metadata did not say whether the repository is gated or private.",
                )
        if target.sha == current:
            return
        compared: refresh_model.Comparison | None = None
        if provider == "huggingface" and pinned is None:
            followed = refresh_pinning.follow_huggingface_branch(
                http, repo, current, target
            )
            if followed is not None:
                target = followed
                if target.sha == current:
                    return  # at the head of the branch it follows
        if provider == "github":
            try:
                compared = compare_commits(http, repo, current, target.sha)
            except (RuntimeError, KeyError, TypeError):
                compared = None  # assessed (and reported) later
            if compared is not None and compared.status == "diverged" and line is None:
                followed = refresh_pinning.follow_github_branch(http, repo, current)
                if followed is not None:
                    target = followed
                    if target.sha == current:
                        return  # at the head of the branch it follows
                    try:
                        compared = compare_commits(http, repo, current, target.sha)
                    except (RuntimeError, KeyError, TypeError):
                        compared = None
            if (
                compared is not None
                and target.ref is not None
                and line is None
                and (
                    compared.status == "behind"
                    or (
                        compared.status == "diverged"
                        and pin_is_newer_by_date(http, repo, current, target.sha)
                    )
                )
            ):
                # The pin is past the newest release or tag (a stale one, or one cut
                # from a release branch before the pin): it follows its branch, so that
                # branch's head is the newest, not the pin.
                try:
                    target = refresh_pinning.github_head(http, repo, target.branch)
                except (RuntimeError, KeyError, TypeError) as error:
                    result.unreachable.append(f"github:{repo}: {str(error)[:200]}")
                    return
                if target.sha == current:
                    return
                try:
                    compared = compare_commits(http, repo, current, target.sha)
                except (RuntimeError, KeyError, TypeError):
                    compared = None  # assessed (and reported) later
            if compared is not None and (
                pin_is_current(compared)
                or (
                    compared.status == "diverged"
                    and pin_is_newer_by_date(http, repo, current, target.sha)
                )
            ):
                return  # never downgrade: the pin is at or ahead of the newest
        result.items.append(
            refresh_model.Item(kind, provider, repo, current, target, slug, compared)
        )

    source = refresh_catalog_view.source_pin(recipe)
    context = catalog_.root / recipe["execution"]["build"]["context"]["path"]
    pin = refresh_catalog_view.adapter_pin(catalog_.root, recipe)
    line = (
        None
        if pin is None or pin.derived
        else refresh_pinning.release_line(pin.directory)
    )
    followed = kit_consumers.followed_image(catalog_.root, context)
    if followed is not None and kit_consumers.kit_declares_image(
        refresh_catalog_view.adapter_manifest(context), followed.repository
    ):
        followed = None  # the kit declares this image: it moves with the kit's lock
    if followed is not None:
        image_repo = followed.source.lower()
        # The image is the pin of the repository that publishes it: the recipe's source
        # (when it is that repository), else the adapter's pin of it, else what the pinned
        # image itself records. A kit or creator repository the recipe cites moves on its own.
        seen.add(("github", image_repo))
        current: str | None
        is_source = (
            source is not None
            and source[0] == "github"
            and source[1].lower() == image_repo
        )
        if source is not None and is_source:
            current = source[2]
        elif pin is not None and pin.repo.lower() == image_repo:
            current = pin.commit
        else:
            current = None
        try:
            follow_image(
                result,
                http,
                followed.source,
                current,
                (followed.repository, followed.tag, followed.digest),
                kit_source or refresh_http.kit_upstream(http),
                (
                    None
                    if current is None
                    else (
                        refresh_catalog_view.adapter_manifest(context).get("source")
                        or {}
                    ).get("unverified")
                ),
                "source" if is_source else "adapter",
                base_holds.holds(catalog_.root).get(recipe_id),
            )
        except (
            RuntimeError
        ) as error:  # includes UpstreamUnanswered: asked again next run
            result.unreachable.append(f"github:{followed.source}: {str(error)[:200]}")
    if source is not None and not (
        followed is not None
        and source[0] == "github"
        and source[1].lower() == followed.source.lower()
    ):
        same = pin is not None and pin.repo.lower() == source[1].lower()
        consider("source", *source, line=line if same else None)
    kit_dir = refresh_catalog_view.kit_directory(catalog_.root, recipe)
    if kit_dir is not None:
        # What the kit declares follows the kit commit this run proposes (or keeps); the
        # dependency's own newest release, revision or tag is not a pin candidate.
        kit_head = next(
            (i.target.sha for i in result.items if i.kind == "source"),
            source[2] if source is not None else None,
        )
        if kit_head is not None:
            check_kit_dependencies(
                catalog_,
                recipe,
                kit_dir,
                result,
                kit_head,
                kit_source or refresh_http.kit_upstream(http),
            )
    if (
        pin is not None
        and ("github", pin.repo.lower()) not in seen
        and refresh_catalog_view.image_label_claim(context, pin)
    ):
        result.evidence.append(
            f"### Image label {pin.repo}\n\n- the adapter's `org.opencontainers.image."
            f"revision` `{pin.commit[:12]}` describes the digest-pinned image it runs "
            "FROM; upstream releases do not move it, only a new image digest does\n"
        )
    elif pin is not None and not refresh_catalog_view.declares_adapter_source(kit_dir):
        consider("adapter", "github", pin.repo, pin.commit, line=line)
    kit_models = kit_declared_models(recipe, kit_dir)
    vendored_pins = vendored_kit_models(catalog_.root, context, recipe)
    for reference in recipe["models"]:
        slug = reference["model"]["slug"]
        document = catalog_.models.get(slug)
        model_source = (document or {}).get("source")
        if not model_source:
            continue
        location = drift_inventory.parse_source(model_source["repository"])
        if slug in kit_models and location.provider == "huggingface":
            # The kit pins this model: the repository's newest revision is information,
            # never an independent proposal (the kit's own declaration is checked above).
            try:
                newest = refresh_pinning.detailed(
                    http,
                    targets("huggingface", location.repository),
                    model_source["revision"],
                )
                result.evidence.append(
                    f"### Model {location.repository} follows the kit\n\n- catalogued "
                    f"revision `{model_source['revision']}`\n- the repository's newest "
                    f"revision `{newest.sha}`{f' ({newest.date})' if newest.date else ''}"
                    " is shown for information; the "
                    "pin follows the kit's declaration\n"
                )
            except (RuntimeError, KeyError, TypeError):
                pass
            continue
        if location.provider == "huggingface":
            consider(
                "model",
                "huggingface",
                location.repository,
                model_source["revision"],
                slug,
                pinned=vendored_pins.get(slug),
            )
    return result


def compare_commits(
    http: refresh_http.Http, repo: str, old: str, new: str
) -> refresh_model.Comparison:
    commits: list[dict[str, Any]] = []
    files: list[dict[str, Any]] = []
    status = "unknown"
    url = f"https://github.com/{repo}/compare/{old[:12]}...{new[:12]}"
    for page in range(1, 4):
        try:
            document = http.github(
                f"repos/{repo}/compare/{old}...{new}?per_page=100&page={page}"
            )
        except refresh_http.NotFound as error:
            if "no common ancestor" not in error.message.lower():
                raise
            # History was rewritten (a force push, a squashed mirror): the pin is not
            # in the new history. That is a pin move to review, not an unassessable one.
            return refresh_model.Comparison(
                "diverged", [], [], False, url, rewritten=new
            )
        status = document.get("status", status)
        commits.extend(document.get("commits", []))
        files.extend(document.get("files", []))
        url = document.get("html_url", url)
        if len(document.get("commits", [])) < 100:
            break
    # GitHub lists every changed file on the first page, up to 300; the commit pages
    # only feed the evidence, so a long range with few files is complete.
    truncated = len(files) >= refresh_model.COMPARE_FILE_LIMIT
    return refresh_model.Comparison(status, commits, files, truncated, url)


def tree_entry(
    http: refresh_http.Http, repo: str, commit: str, path: str
) -> str | None:
    """The git object SHA of ``path`` at ``commit``; None when GitHub lists no such entry.

    Walks the non-recursive trees one component at a time: every URL names a full SHA, so
    each answer is cached for good. Equal SHAs at two commits mean identical content.
    """
    sha, kind = commit, "tree"
    for part in PurePosixPath(path).parts:
        if kind != "tree":
            return None  # a file where the path needs a directory (GitHub: HTTP 422)
        try:
            listing = http.github(f"repos/{repo}/git/trees/{sha}")
        except refresh_http.NotFound:
            return None
        entry = next(
            (e for e in listing.get("tree", []) if e.get("path") == part), None
        )
        if entry is None:
            return None
        sha, kind = entry["sha"], entry.get("type")
    return sha


# A kit's lock of what it builds from; its ``references`` is a watch list of other
# projects that nothing builds or launches.
UPSTREAMS_LOCK = "upstreams.lock.json"


def only_references_moved(
    http: refresh_http.Http, repo: str, old: str, new: str
) -> bool:
    """Whether the kit's lock differs between ``old`` and ``new`` in ``references`` only."""
    documents = []
    for commit in (old, new):
        sha = tree_entry(http, repo, commit, UPSTREAMS_LOCK)
        if sha is None:
            return False
        try:
            document = json.loads(refresh_classification.upstream_blob(http, repo, sha))
        except ValueError:  # not JSON: judged like any changed file
            return False
        if not isinstance(document, dict):
            return False
        document.pop("references", None)
        documents.append(document)
    return documents[0] == documents[1]


def moves_nothing_that_runs(
    http: refresh_http.Http,
    repo: str,
    old: str,
    new: str,
    mirrored: set[str] | frozenset[str],
) -> Callable[[str], bool]:
    """Whether a directory differs between ``old`` and ``new`` only in files nothing runs.

    The same answer an untruncated comparison gives: a changed file counts when
    ``refresh_model.needs_look`` says so. Only the subtrees whose SHA
    differs are listed, each answer cached for good.
    """

    class Unknown(Exception):
        """A tree GitHub does not list: not known to be harmless."""

    def trees(sha: str | None) -> dict[str, dict[str, str]]:
        if sha is None:
            return {}
        try:
            listing = http.github(f"repos/{repo}/git/trees/{sha}")
        except refresh_http.NotFound:
            raise Unknown from None
        return {e["path"]: e for e in listing.get("tree", [])}

    def runs_between(before: str | None, after: str | None, prefix: str) -> bool:
        left, right = trees(before), trees(after)
        for name in sorted(left.keys() | right.keys()):
            old_entry, new_entry = left.get(name), right.get(name)
            if old_entry and new_entry and old_entry["sha"] == new_entry["sha"]:
                continue
            path = f"{prefix}/{name}"
            if any(e and e.get("type") != "tree" for e in (old_entry, new_entry)) and (
                refresh_model.needs_look(path, mirrored)
            ):
                return True
            subtrees = [
                e["sha"] if e and e.get("type") == "tree" else None
                for e in (old_entry, new_entry)
            ]
            if any(subtrees) and runs_between(subtrees[0], subtrees[1], path):
                return True
        return False

    def same(path: str) -> bool:
        # Serial on purpose: asked only for a truncated comparison, every answer is cached
        # for good, one rate-limited token serves the run, and recipes already fan out.
        before = tree_entry(http, repo, old, path)
        after = tree_entry(http, repo, new, path)
        if before is None:
            return False
        try:
            return before == after or not runs_between(before, after, path)
        except Unknown:
            return False

    return same


def pin_is_current(comparison: refresh_model.Comparison) -> bool:
    """The pin is the target or already ahead of it (never downgrade).

    A pin ahead of a release or tag target is re-judged against its branch head first
    (``collect_items``): past a stale release, the head is the newest.
    """
    return comparison.status in {"behind", "identical"}


def pin_is_newer_by_date(
    http: refresh_http.Http, repo: str, pin: str, release: str
) -> bool:
    """Diverged histories (a release branch against a main pin): the newer commit wins.

    Moving from a pin committed after the release commit to that release would be a
    downgrade in everything except Git ancestry.
    """
    try:
        dates = [
            http.github(f"repos/{repo}/commits/{sha}")["commit"]["committer"]["date"]
            for sha in (pin, release)
        ]
    except UpstreamUnanswered:
        raise  # not checked this run: the item is unreachable, not a decision
    except (RuntimeError, KeyError, TypeError, AttributeError):
        return False
    return dates[0] >= dates[1]

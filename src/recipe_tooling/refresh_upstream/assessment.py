"""Assessing one recipe against its upstream."""

from __future__ import annotations

import difflib
import json
import re
import threading
from collections.abc import Callable
from functools import cached_property
from pathlib import Path
from typing import Any
from urllib.parse import quote

from recipe_tooling import (
    adapter_mirror,
    creator_licence,
    kindling_v2,
    tensorfold,
    tessera_wrapper,
    upstream_licences,
)
from recipe_tooling import base_image_holds as base_holds
from recipe_tooling import catalog_hf_model as catalog
from recipe_tooling import model_revision_holds as model_holds
from recipe_tooling import vendored_upstream as vendored
from recipe_tooling.adapter_sources import MANIFEST as ADAPTER_SOURCES
from recipe_tooling.adapter_sources import AdapterSources
from recipe_tooling.build_context import adapter_dockerfiles
from recipe_tooling.kit_pins import consumers as kit_consumers
from recipe_tooling.kit_pins import model as kit_lock
from recipe_tooling.kit_pins import write as kit_write
from recipe_tooling.kit_pins.archive import archive_url
from recipe_tooling.kit_pins.image_scan import find_in_kit
from recipe_tooling.model_files import curate, is_metadata, payload_identical
from recipe_tooling.qualification.recipe_source import (
    authored_recipe,
    models_with_edits,
)
from recipe_tooling.refresh_upstream import catalog_view as refresh_catalog_view
from recipe_tooling.refresh_upstream import classification as refresh_classification
from recipe_tooling.refresh_upstream import evidence as refresh_evidence
from recipe_tooling.refresh_upstream import http as refresh_http
from recipe_tooling.refresh_upstream import items as refresh_items
from recipe_tooling.refresh_upstream import model as refresh_model
from recipe_tooling.refresh_upstream import pinning as refresh_pinning
from recipe_tooling.upstream_http import UpstreamUnanswered, UpstreamUnavailable
from recipe_tooling.vendored_manifest import ManifestSuccessor, VendoredManifest
from vonk_forge_contracts import RecipeDefinition, document_sha256

IMAGE_VERSION_LABEL = re.compile(
    # A label may name the project first: ``"vllm-omni 0.34.0"``.
    r"org\.opencontainers\.image\.version[=\s]+\"?(?:[^\"\s]+ )*v?([^\"\s\\]+)"
)

# ---------------------------------------------------------------------------
# Assessment: decide, and prepare the edits for a mechanical refresh
# ---------------------------------------------------------------------------


class Assessor:
    def __init__(
        self,
        catalog_: refresh_catalog_view.Catalog,
        http: refresh_http.Http,
        cache_dir: Path | None,
        embedded: dict[str, Any],
    ) -> None:
        self.catalog = catalog_
        self.http = http
        self.cache_dir = cache_dir
        self.targets: dict[tuple[str, str], refresh_model.Target] = {}
        self.trees: dict[tuple[str, str], list[Any]] = {}
        self.target_lock = threading.Lock()
        self.embedded_candidates: dict[str, list[dict[str, Any]]] = {}
        for record in embedded.get("recipes", []):
            if not isinstance(record, dict) or not isinstance(
                record.get("recipe_id"), str
            ):
                continue
            for item in record.get("inputs", []):
                if (
                    isinstance(item, dict)
                    and item.get("candidate_status") == "advanced"
                ):
                    self.embedded_candidates.setdefault(record["recipe_id"], []).append(
                        item
                    )

    def target(self, provider: str, repo: str) -> refresh_model.Target:
        key = (provider, repo.lower())
        with self.target_lock:
            found = self.targets.get(key)
        if found is None:
            found = refresh_pinning.resolve(self.http, provider, repo)
            with self.target_lock:
                self.targets[key] = found
        return found

    @cached_property
    def excluding(self) -> frozenset[str]:
        return upstream_licences.excluding_claude(self.catalog.root)

    def read_licences(self, result: refresh_model.Assessment) -> None:
        """The licence of every GitHub repository the recipe comes from, at the pin and at
        the commit the assessment names; what the head says now counts too, because an
        agent that takes the issue opens the head."""
        if not (result.drifted or result.unreachable):
            return
        recipe = self.catalog.recipes[result.recipe_id]
        taken = [
            (item.repo, item.current, item.target.sha)
            for item in result.items
            if item.provider == "github"
        ]
        source = refresh_catalog_view.source_pin(recipe)
        if source is not None and source[0] == "github":
            taken.append((source[1], source[2], source[2]))
        pin = refresh_catalog_view.adapter_pin(self.catalog.root, recipe)
        if pin is not None:
            manifest = VendoredManifest.model_validate(
                refresh_catalog_view.adapter_manifest(pin.directory)
            )
            taken.append((pin.repo, pin.commit, pin.commit))
            taken.extend((e.repo, e.commit, e.commit) for e in manifest.also)
        repos: dict[str, tuple[str, str, str]] = {}
        for repo, current, target in taken:  # what moves comes first
            repos.setdefault(repo.lower(), (repo, current, target))

        def get(path: str) -> Any:
            try:
                return self.http.github(path)
            except refresh_http.NotFound:
                return None

        for _, (repo, current, target) in sorted(repos.items()):
            pinned, moved, head = (
                creator_licence.read(get, repo, commit, recorded=self.excluding)
                for commit in (current, target, None)
            )
            result.licences.append(refresh_model.Licence(repo, pinned, moved, head))

    def assess(self, recipe_id: str) -> refresh_model.Assessment:
        result = refresh_items.collect_items(
            self.catalog, recipe_id, self.http, self.target
        )
        for item in self.embedded_candidates.get(recipe_id, []):
            repository = item.get("repository")
            pinned = item.get("revision")
            candidate = item.get("candidate_revision")
            candidate_url = item.get("candidate_url")
            result.evidence.append(
                f"### Embedded Git source candidate: {repository}\n\n"
                f"- embedded commit: `{pinned}`\n"
                f"- advertised default-branch candidate: `{candidate}` - {candidate_url}\n"
                f"- candidate observed at: {item.get('candidate_observed_at')}\n"
                "- this is review evidence, not a configured upgrade channel or compatibility recommendation; no pin was changed.\n"
            )
        if not result.drifted or result.unreachable:
            return result
        recipe = self.catalog.recipes[recipe_id]
        hold = base_holds.holds(self.catalog.root).get(recipe_id)
        model_hold = model_holds.holds(self.catalog.root).get(recipe_id)
        # Recognise a hold before any review reason: a held pin's newer upstream is not
        # a review, whatever its image records (policy/base-image-holds.json,
        # policy/model-revision-holds.json).
        for item in result.items:
            moved = item.image[0] if item.image else item.repo
            if (
                (item.image or item.kind == "image")
                and base_holds.moves_held_image(hold, moved)
            ) or (
                item.provider == "github"
                and base_holds.follows_held_source(hold, item.repo)
            ):
                # A held base image stays (policy/base-image-holds.json): no move, no review.
                item.noop = True
                result.declined.append(item.label)
                result.evidence.append(
                    f"### {item.label}\n\n- newest `{item.target.sha}` is not followed: "
                    f"{base_holds.describe(hold)}\n"  # pyright: ignore[reportArgumentType]
                )
                continue
            if item.provider == "huggingface" and model_holds.declines(
                model_hold, item.repo, item.target.sha
            ):
                # The declined revision stays declined (policy/model-revision-holds.json); a
                # newer one is assessed again.
                item.noop = True
                result.declined.append(item.label)
                result.evidence.append(
                    f"### {item.label}\n\n- newest `{item.target.sha}` is not followed: "
                    f"{model_holds.describe(model_hold)}\n"  # pyright: ignore[reportArgumentType]
                )
        result.items = [item for item in result.items if not item.noop]
        if result.reasons:
            for item in result.items:
                if item.version_only:
                    continue
                result.evidence.append(
                    f"### Held source candidate: {item.label}\n\n"
                    f"- current pin: `{item.current}`\n"
                    f"- proposed upstream pin: `{item.target.sha}` - {item.target.url}\n"
                    "- no automatic retarget was prepared because this recipe has another review blocker.\n"
                )
            return result
        edits: dict[str, bytes | None] = {}
        new_recipe = json.loads(json.dumps(recipe))
        for item in result.items:
            if item.version_only:
                continue  # nothing is retargeted: only the release label below
            try:
                if item.unverified is not None or item.unmark or item.uncompared:
                    self._mark(item, recipe, new_recipe, result, edits)
                elif item.kind == "model":
                    self._model(item, recipe, new_recipe, result, edits)
                elif item.kind == "image":
                    self._image(item, recipe, new_recipe, result, edits)
                elif item.provider == "github":
                    self._github(item, recipe, new_recipe, result, edits)
                else:
                    # A Hugging Face source reference is a label: what runs is the Model,
                    # judged as its own item. It rides along with a move that runs.
                    item.noop = True
                    result.evidence.append(
                        f"### {item.label}\n\n- pinned `{item.current}`\n- newest `{item.target.sha}`"
                        f" ({item.target.date}) - {item.target.url}\n"
                        "- the source reference alone is not a refresh.\n"
                    )
                    self._retarget_reference(new_recipe, item)
            except UpstreamUnanswered as error:
                result.unreachable.append(f"{item.label}: {str(error)[:200]}")
            except (RuntimeError, SystemExit, KeyError, ValueError, OSError) as error:
                result.reasons.append(
                    f"{item.label}: could not be assessed: {str(error)[:300]}"
                )
        result.items = [item for item in result.items if not item.noop]
        if all(i.version_only or i.unmark for i in result.items):
            # Nothing else moves the recipe: an image's version alone is no move.
            result.items = [i for i in result.items if not i.version_only]
        if result.prepared:
            moves = [item for item in result.items if not item.unmark]
            if moves:  # dropping a provenance mark alone is no new release
                version, date = refresh_classification.released(
                    recipe,
                    moves,
                    upstream_is_numbered=self._upstream_is_numbered(recipe),
                )
                new_recipe["release"] = {"version": version, "released_at": date}
                result.version = (version, date)
                self._move_tessera_wrapper(new_recipe, moves, result, edits)
            if new_recipe != recipe:
                if new_recipe.get("runtime", {}).get("engine") == "vllm":
                    # A moved document meets today's margins (never lowered), unless
                    # hardware measured its peaks under no smaller budget: evidence
                    # rows, or the proven document it replaces.
                    try:
                        result.peaks_raised = refresh_evidence.raise_role_peaks(
                            new_recipe["topology"]["roles"],
                            RecipeDefinition.model_validate(new_recipe),
                            RecipeDefinition.model_validate(recipe),
                            document_sha256(recipe),
                        )
                    except (KeyError, TypeError, ValueError) as error:
                        result.reasons.append(
                            f"memory envelope: peaks could not be raised: {str(error)[:300]}"
                        )
                try:
                    # Every engine: a content change keeps the measured peak of
                    # the content it replaces.
                    result.peaks_raised |= refresh_evidence.carry_role_peaks(new_recipe)
                except (KeyError, TypeError, ValueError) as error:
                    result.reasons.append(
                        f"memory carry: peaks could not be raised: {str(error)[:300]}"
                    )
                edits[f"recipes/{recipe_id}.json"] = self.written_recipe(
                    new_recipe, edits
                )
            result.edits = edits
        return result

    def _upstream_is_numbered(self, recipe: dict[str, Any]) -> bool:
        """Whether an upstream of the recipe publishes version numbers: as tags of its
        source, adapter or image repository, or as the version its Dockerfile states."""
        directory, _ = refresh_catalog_view.adapter(self.catalog.root, recipe)
        source = refresh_catalog_view.source_pin(recipe)
        pin = refresh_catalog_view.adapter_pin(self.catalog.root, recipe)
        image = kit_consumers.followed_image(self.catalog.root, directory)
        repos = {
            *([source[1]] if source is not None and source[0] == "github" else []),
            *([pin.repo] if pin is not None else []),
            *([image.source] if image is not None else []),
        }
        versions: set[str] = set()
        for repo in repos:
            try:
                versions |= {name for name, _ in self.http.repo_facts(repo).tags}
            except refresh_http.NotFound:
                continue
            except RuntimeError as error:  # answered in part, or not at all
                raise UpstreamUnavailable(str(error)) from error
        for dockerfile in adapter_dockerfiles(directory):
            versions |= set(
                IMAGE_VERSION_LABEL.findall(dockerfile.read_text(encoding="utf-8"))
            )
        return any(refresh_model.VERSION_TAG.match(version) for version in versions)

    def _move_tessera_wrapper(
        self,
        new_recipe: dict[str, Any],
        moves: list[refresh_model.Item],
        result: refresh_model.Assessment,
        edits: dict[str, bytes | None],
    ) -> None:
        """Give an adapter whose image moves to Tessera 0.8.21 or later the wrapper that
        reads its render, and its Dockerfile the check step (``tessera_wrapper``); an
        adapter that cannot be edited safely is a review. The image says the release: the
        recipe's own label also steps for a move that leaves the image alone."""
        image = next((i for i in moves if i.image or i.kind == "image"), None)
        if image is None:
            return
        build = new_recipe["execution"]["build"]
        context = build["context"]["path"]
        sources = self._adapter_sources(edits)
        if sources is None or not tessera_wrapper.ships_toml_wrapper(sources, context):
            return
        try:
            if image.target.version is None:
                raise tessera_wrapper.WrapperError(
                    "the new image names no Tessera release, so which wrapper reads its "
                    "render is unknown"
                )
            if not tessera_wrapper.prints_json(image.target.version):
                return
            dockerfile = build["dockerfile"]
            sources, text = tessera_wrapper.moved(
                self.catalog.root,
                context,
                dockerfile,
                sources,
                self._pending(self.catalog.root / dockerfile, edits),
            )
        except (ValueError, KeyError, OSError) as error:
            result.reasons.append(
                f"tessera-serve: {str(error)[:300]}; move the wrapper to "
                f"`{tessera_wrapper.JSON_WRAPPER}` in `{ADAPTER_SOURCES}` and add its "
                "`--check` step by hand if the image is Tessera 0.8.21 or later"
            )
            return
        edits[dockerfile] = text.encode()
        # The path stays declared, so the .gitignore block is unchanged.
        edits[ADAPTER_SOURCES] = adapter_mirror.documents(sources, "")[0].encode()
        result.evidence.append(
            f"Tessera {image.target.version} prints a selection as a "
            f"`model.json`, so `{context}/{tessera_wrapper.WRAPPER}` is now "
            f"`{tessera_wrapper.JSON_WRAPPER}`, and the image build runs it with `--check` "
            "for each declared selection.\n"
        )

    def written_recipe(
        self, new_recipe: dict[str, Any], edits: dict[str, bytes | None]
    ) -> bytes:
        """The recipe file text: the refreshed Recipe authored against its new Models."""
        return refresh_pinning.canonical(
            authored_recipe(new_recipe, models_with_edits(self.catalog.models, edits))
        )

    def _mark(
        self,
        item: refresh_model.Item,
        recipe: dict[str, Any],
        new_recipe: dict[str, Any],
        result: refresh_model.Assessment,
        edits: dict[str, bytes | None],
    ) -> None:
        """Follow an image whose build commit is not on GitHub, or drop that mark.

        The image moves by digest and every place that states the commit states the
        recorded one, with ``source.unverified`` beside it in ``vendored-upstream.json``.
        No changed file is judged: the commit cannot be read (the move goes to review).
        """
        pin = refresh_catalog_view.adapter_pin(self.catalog.root, recipe)
        if pin is None or not (pin.directory / vendored.MANIFEST).is_file():
            raise RuntimeError(f"no {vendored.MANIFEST} source to carry the mark")
        if not item.unmark:
            assert item.image is not None
            repository, digest = item.image
            self._retarget_reference(new_recipe, item)
            self._retarget_adapter(
                pin, item, edits, result, self._adapter_sources(edits)
            )
            self._move_image(
                pin.directory,
                repository,
                digest,
                lambda written: refresh_items._pinned(written, digest),
                new_recipe,
                edits,
                published=True,
                result=result,
            )
            result.evidence.append(
                f"The recipe runs {repository} as published; it moves to `{digest}`, "
                f"which records {item.repo} at `{item.target.sha}`"
                + (
                    " (not on GitHub: provenance marked unverified).\n"
                    if item.unverified
                    else " (on GitHub; the unpublished pin it leaves is not compared).\n"
                )
            )
        else:
            result.evidence.append(
                f"- {item.repo} `{item.current[:12]}` is on GitHub now: the "
                "`source.unverified` mark goes; the image is unchanged.\n"
            )
        self._set_mark(pin.directory, item.unverified, edits)

    def _set_mark(
        self, directory: Path, mark: str | None, edits: dict[str, bytes | None]
    ) -> None:
        """Write (or, with ``None``, drop) ``source.unverified`` in the adapter manifest."""
        path = directory / vendored.MANIFEST
        if not path.is_file():
            return
        document = json.loads(self._pending(path, edits))
        source = document.get("source")
        if not isinstance(source, dict) or source.get("unverified") == mark:
            return
        if mark is None:
            del source["unverified"]
        else:
            source["unverified"] = mark
        edits[path.relative_to(self.catalog.root).as_posix()] = (
            json.dumps(document, indent=2) + "\n"
        ).encode()

    # A source_reference names "<repo>/tree/<sha>"; move only the commit.
    @staticmethod
    def _retarget_reference(
        new_recipe: dict[str, Any], item: refresh_model.Item
    ) -> None:
        provenance = new_recipe["provenance"]
        reference = provenance.get("source_reference")
        if isinstance(reference, str) and item.current in reference:
            provenance["source_reference"] = reference.replace(
                item.current, item.target.sha
            )

    def _github(
        self,
        item: refresh_model.Item,
        recipe: dict[str, Any],
        new_recipe: dict[str, Any],
        result: refresh_model.Assessment,
        edits: dict[str, bytes | None],
    ) -> None:
        comparison = item.comparison or refresh_items.compare_commits(
            self.http, item.repo, item.current, item.target.sha
        )
        pin = refresh_catalog_view.adapter_pin(self.catalog.root, recipe)
        owns_adapter = pin is not None and pin.repo.lower() == item.repo.lower()
        patched: set[str] = set()
        problems: list[str] = []
        stale_docs: list[str] = []  # vendored copies of files no recipe runs (a README)
        vendored_blobs: dict[
            str, str
        ] = {}  # stale vendored upstream path -> its new blob
        # A v2 model definition whose change leaves what the selection launches unchanged
        # moves nothing this recipe runs (``kindling_v2.unchanged``).
        same: frozenset[str] = frozenset()
        if owns_adapter:
            assert pin is not None
            patched = refresh_classification.patch_targets(pin.directory)
            # Every tree is fetched before the check: an upstream that does not answer
            # reaches the handlers in assess, not check_adapter's "not checked" note. An
            # `also` source is read at its own pin; only the creator's tree moves.
            trees = {
                (pin.repo, pin.commit): vendored.fetch_tree(item.repo, item.target.sha)
            }
            manifest = VendoredManifest.model_validate(
                refresh_catalog_view.adapter_manifest(pin.directory)
            )
            for extra in manifest.also:
                trees[(extra.repo, extra.commit)] = vendored.fetch_tree(
                    extra.repo, extra.commit
                )
            same = self._same_selection(
                pin, item, manifest.successor, trees[(pin.repo, pin.commit)].blobs
            )
            report = vendored.check_adapter(
                pin.directory,
                self.catalog.root,
                lambda repo, commit: trees[(repo, commit)],
                at=item.target.sha,
            )
            tree = trees[(pin.repo, pin.commit)]
            stale = {problem: (local, up) for problem, local, up in report.stale}
            for p in report.problems:
                why = None
                if p in stale:
                    local, upstream = stale[p]
                    vendored_blobs[upstream] = tree.blobs[upstream]
                    why = self._review_vendored(
                        pin,
                        item,
                        local,
                        upstream,
                        tree.blobs[upstream],
                        patched,
                        result,
                    )
                    upstream_runs = (
                        refresh_model.runs(upstream) and upstream not in same
                    )
                else:
                    upstream_runs = True
                (problems if upstream_runs else stale_docs).append(
                    f"vendored file check at the new commit: {p}"
                    + ("" if why is None else f" ({why})")
                )
        context = self.catalog.root / recipe["execution"]["build"]["context"]["path"]
        declared_kit = refresh_catalog_view.kit_directory(self.catalog.root, recipe)
        # A citation naming a subdirectory scopes the kit to it, declared or not: a
        # declared kit inside a monorepo judges every change there and nothing outside.
        # A declared kit may own its adapter (the pinned repository is the kit
        # repository); its vendored files are still byte-checked above.
        cited = (
            None
            if owns_adapter and declared_kit is None
            else refresh_catalog_view.kit_citation_scope(context, item.repo)
        )
        scope = cited or ()
        # Only a citation naming a subdirectory widens an owning kit's judging.
        whole_kit = refresh_catalog_view.whole_kit(declared_kit)
        is_kit = item.kind == "source" and (
            bool(cited)
            or refresh_catalog_view.judges_whole_kit(
                cited,
                owns_adapter=owns_adapter,
                declared_whole=refresh_catalog_view.whole_kit(declared_kit)
                if declared_kit is not None
                else None,
            )
        )
        mirrored: set[str] = set()
        judged = comparison
        used: dict[str, str] | None = (
            None  # used upstream path -> its blob at the target
        )
        release_only = (
            owns_adapter
            and pin is not None
            and not patched
            and not refresh_catalog_view.active_mods(pin.directory)
            and refresh_catalog_view.release_asset_only(pin.directory, item.repo)
        )
        # What the adapter and recipe say, read once for the questions below.
        texts = refresh_catalog_view.adapter_texts(context, recipe)
        if is_kit:
            # The adapter is built from this repository's patches and scripts, so a
            # change to what runs is a reason even though no file is named by URL.
            used_changes = None
            mirrored = refresh_catalog_view.mirrored_paths(context, item.repo, scope)
            judged = refresh_catalog_view.scoped(
                refresh_items.completed(
                    comparison, item.repo, item.current, item.target.sha
                ),
                scope,
            )
            result.evidence.append(
                f"- {item.label}: the adapter is built from this kit"
                + (
                    f"'s `{'`, `'.join(scope)}`; only changes there are judged"
                    if scope
                    else "; every changed file is judged"
                )
                + " (docs, tests and client-side helper scripts are not runtime; "
                "patches, launch scripts, configuration and files the adapter copies are).\n"
            )
        elif release_only:
            # The adapter runs the creator's published release asset, not the source:
            # the release (its asset and verified digest) is what moves.
            used_changes = []
            result.evidence.append(
                f"- {item.label}: the adapter uses this repository only through its "
                "release downloads; the move is judged by the release, not by source "
                "changes.\n"
            )
            if tensorfold.is_engine(item.repo):
                result.reasons.extend(
                    f"{item.label}: {need}; add it, then move the release"
                    for need in tensorfold.missing(item.target.version, context, recipe)
                )
        else:
            used = self._used_changes(item, recipe, pin, patched, result)
            used_changes = None if used is None else sorted(used)
            if used is None:
                judged = refresh_items.completed(
                    comparison, item.repo, item.current, item.target.sha
                )
        if used_changes is not None:
            named = refresh_catalog_view.named_changes(
                refresh_items.completed(
                    comparison, item.repo, item.current, item.target.sha
                ),
                texts,
                context,
                item.repo,
            )
            used = (used or {}) | named
            used_changes = sorted(used)
        library = (
            refresh_model.LIBRARY_HARMLESS_DIRS
            if refresh_catalog_view.installs_library(texts, item.repo)
            else frozenset()
        )
        # Not for a kit, declared or cited, owned or not: its scripts are what the
        # recipe mirrors.
        unrun = (
            refresh_catalog_view.unrun_build_files(texts)
            if used_changes is None
            and declared_kit is None
            and not refresh_catalog_view.cites_kit(context, item.repo)
            else refresh_model.runs_all
        )

        # A changed lock that builds and launches the same is no reason at all.
        unbuilt: frozenset[str] = (
            frozenset({refresh_items.UPSTREAMS_LOCK})
            if refresh_items.UPSTREAMS_LOCK
            in refresh_classification.changed_paths(judged)
            and refresh_items.only_references_moved(
                self.http, item.repo, item.current, item.target.sha
            )
            else frozenset()
        )

        # What a reviewer judges, by content (the review issue's finding): the used
        # files, else the judged comparison's files, and every stale vendored copy. A
        # release-only move is judged by its release (the target).
        content: dict[str, str] | None
        if release_only:
            content = None
        elif used is not None:
            content = used
        else:
            content = refresh_catalog_view.judged_content(judged, mirrored)
        if content is not None and used_changes is None:
            # Only what needs review is in the finding: a changed runtime file that
            # blocks nothing (a source file) must not reopen a closed review. A
            # patch's target file is a reason of its own, so it stays.
            blocking = set(
                refresh_classification.blocking_paths(judged, mirrored, library)
            )
            content = {
                path: blob
                for path, blob in content.items()
                if (path in blocking and path not in unbuilt) or path in patched
            }
        item.judged = None if content is None else content | vendored_blobs

        def classify(
            waived: Callable[[str], bool] = refresh_model.runs_all,
            quiet: frozenset[str] = frozenset(),
        ) -> list[str]:
            return refresh_classification.classify_changes(
                judged,
                patched=patched,
                vendor_problems=problems,
                used_changes=used_changes,
                mirrored=mirrored - quiet - unbuilt,
                harmless=library,
                unrun=lambda name: waived(name) or name in quiet or name in unbuilt,
            )

        # The waiver decides only whether the move is a no-op: a move that does
        # happen judges every changed file, waived scripts included.
        reasons = classify(unrun, same)
        result.evidence.append(
            refresh_evidence.github_evidence(item, comparison, patched)
        )
        if (
            not reasons
            and item.image is None
            and not release_only
            and (
                used_changes == []
                or (
                    used_changes is None
                    and refresh_model.nothing_runs(
                        judged,
                        mirrored - same - unbuilt,
                        library,
                        lambda name: unrun(name) or name in same or name in unbuilt,
                    )
                )
            )
        ):
            # Nothing the recipe runs changed (only docs, benchmarks, tests or a vendored
            # README copy): the move would only rewrite commit references (a new build
            # for identical content). It rides along with a change that does run, and is
            # never proposed on its own.
            item.noop = True
            result.evidence.append(
                f"- {item.label}: no file this recipe runs changed, so this move alone "
                "is not a refresh.\n"
            )
        else:
            # A move that does happen judges every changed file: a waived script's
            # change is never lost, only delayed while nothing else runs (the pin
            # stays, so the next real move's comparison still holds it).
            reasons = classify()
            # A move that does happen must keep every vendored copy byte-identical.
            reasons += stale_docs
        if item.target.archived and (is_kit or declared_kit is not None):
            # Evidence only: an archived repository stays readable, so whether it needs
            # review is decided by what changed in it, like any other kit.
            result.evidence.append(
                f"- {item.label}: the kit repository is archived upstream.\n"
            )
        sources = self._adapter_sources(edits) if owns_adapter else None
        unmovable = (
            self._unmovable_archives(pin, item, sources)
            if owns_adapter and pin is not None
            else []
        )
        if (
            item.noop
            and item.kind == "source"
            and declared_kit is not None
            and not is_kit
            and not whole_kit
        ):
            # A whole:false kit's launch values (its tier files) are not judged here, so
            # a commit move that touched none of the used files is not mirrored alone.
            return
        if item.noop and (unmovable or stale_docs or classify()):
            # Nothing it runs changed, but riding along would lose or break something:
            # the pin stays with the archive it names, with the vendored copies it
            # matches (the refresh rewrites none), or with a waived script's change,
            # which the next real move's comparison then still holds.
            return
        # An owning no-op item's ride-along is tried once on a copy: any reason it adds
        # (a release asset or archive label that cannot move) keeps the pin with no
        # reason; the next real move raises the review again.
        ridden: dict[str, bytes | None] | None = None
        if item.noop and owns_adapter:
            assert pin is not None
            ridden = dict(edits)
            scratch = refresh_model.Assessment(result.recipe_id)
            self._retarget_adapter(pin, item, ridden, scratch, sources)
            if scratch.reasons:
                return
        if unmovable:
            reasons.append(
                ", ".join(f"`{path}`" for path in unmovable)
                + " is named after the pinned commit but is not GitHub's pristine "
                "archive declared with its codeload origin, so the refresh cannot move "
                "it; re-vendor it by hand"
            )
        result.reasons.extend(reasons)
        self._retarget_reference(new_recipe, item)
        if ridden is not None:
            edits.update(ridden)
        elif owns_adapter:
            assert pin is not None
            self._retarget_adapter(pin, item, edits, result, sources)
        elif is_kit:
            self._retarget_kit(context, item, edits)
        if declared_kit is not None and item.kind == "source":
            self._retarget_lock(declared_kit, item, edits)
        if item.image is not None:
            repository, digest = item.image
            self._move_image(
                context,
                repository,
                digest,
                lambda written: refresh_items._pinned(written, digest),
                new_recipe,
                edits,
                published=True,
                result=result,
            )
            result.evidence.append(
                f"The recipe runs {repository} as published; it moves to `{digest}`, "
                f"which records {item.repo} at `{item.target.sha}`.\n"
            )

    def _used_changes(
        self,
        item: refresh_model.Item,
        recipe: dict[str, Any],
        pin: refresh_catalog_view.AdapterPin | None,
        patched: set[str],
        result: refresh_model.Assessment,
    ) -> dict[str, str] | None:
        """Used upstream files that differ between the pin and the target, each with its
        blob at the target ("" when gone).

        ``None`` means the whole repository is used (or a tree is unavailable) and the
        caller falls back to judging every changed file.
        """
        context = recipe.get("execution", {}).get("build", {}).get("context", {})
        directory = (
            pin.directory
            if pin is not None
            else (self.catalog.root / context["path"] if "path" in context else None)
        )
        named, whole = refresh_catalog_view.adapter_usage(
            directory, item.repo, item.current
        )
        if whole:
            result.evidence.append(
                f"- {item.label}: the adapter uses the whole upstream repository "
                "(clone, archive or commit-named file); every changed file is judged.\n"
            )
            return None
        mods = refresh_catalog_view.active_mods(directory)
        used = named | patched | mods
        changed: dict[str, str] = {}
        if used:  # nothing named needs no upstream tree to know nothing changed
            try:
                old = vendored.fetch_tree(item.repo, item.current)
                new = vendored.fetch_tree(item.repo, item.target.sha)
            except UpstreamUnanswered:
                raise
            except RuntimeError:
                return None
            if not (old.complete and new.complete):
                return None
            under = [m + "/" for m in mods]
            names = set(old.blobs) | set(new.blobs)
            changed = {
                p: new.blobs.get(p, "")
                for p in sorted(names)
                if (p in used or p.startswith(tuple(under)))
                and old.blobs.get(p) != new.blobs.get(p)
            }
        result.evidence.append(
            f"- {item.label}: {len(used)} referenced upstream file(s) checked by blob, "
            f"{len(changed)} changed; vendored files are compared byte for byte; other "
            "upstream changes are not mirrored by this recipe.\n"
        )
        return changed

    def _same_selection(
        self,
        pin: refresh_catalog_view.AdapterPin,
        item: refresh_model.Item,
        selections: list[ManifestSuccessor],
        blobs: dict[str, str],
    ) -> frozenset[str]:
        """The kit paths of the adapter's v2 model definitions (``successor``) whose
        move leaves what each of their selections launches unchanged.

        The vendored copies are the pinned commit's (``check-vendored-upstream``); the new
        commit's are read from GitHub.
        """
        if not selections:
            return frozenset()

        def local(path: str) -> Any:
            copy = pin.directory / path
            return json.loads(copy.read_bytes()) if copy.is_file() else None

        def upstream(path: str) -> Any:
            if path not in blobs:
                return None
            copy = pin.directory / path
            if (
                copy.is_file()
                and vendored.git_blob_sha(copy.read_bytes()) == blobs[path]
            ):
                return local(path)  # unchanged: no read
            return json.loads(
                refresh_classification.upstream_blob(self.http, item.repo, blobs[path])
            )

        try:
            unchanged = kindling_v2.unchanged(selections, local, upstream)
        except (ValueError, KeyError, TypeError, AttributeError):
            return frozenset()  # a definition that does not read is judged
        return frozenset(
            path for model in unchanged for path in kindling_v2.files(model)
        )

    def _review_vendored(
        self,
        pin: refresh_catalog_view.AdapterPin,
        item: refresh_model.Item,
        local: str,
        upstream: str,
        blob: str,
        patched: set[str],
        result: refresh_model.Assessment,
    ) -> str:
        """Why a vendored creator file that changed upstream needs a person.

        No byte difference is judged harmless: the diff goes into the evidence and the
        copy is not rewritten by the refresh.
        """
        edited = refresh_classification.edited_locally(
            pin.directory, local, upstream, patched
        )
        if edited is not None:
            return f"not vendored verbatim: {edited}"
        old = (pin.directory / local).read_bytes()
        data = refresh_classification.upstream_blob(self.http, item.repo, blob)
        diff = "".join(
            difflib.unified_diff(
                old.decode("utf-8", "replace").splitlines(keepends=True),
                data.decode("utf-8", "replace").splitlines(keepends=True),
                f"a/{upstream}",
                f"b/{upstream}",
            )
        )
        result.evidence.append(
            f"### Vendored `{local}` changed upstream\n\n`{upstream}` changed "
            f"({item.repo} `{item.current[:12]}` -> `{item.target.sha[:12]}`). A reviewer "
            "judges what it now launches.\n\n"
            + refresh_evidence.fence(refresh_evidence.clip(diff, 4000), "diff")
            + "\n"
        )
        return f"the creator's `{upstream}` changed"

    def _retarget_adapter(
        self,
        pin: refresh_catalog_view.AdapterPin,
        item: refresh_model.Item,
        edits: dict[str, bytes | None],
        result: refresh_model.Assessment,
        sources: AdapterSources | None,
    ) -> None:
        root = self.catalog.root
        dockerfiles = adapter_dockerfiles(pin.directory)
        for path in (
            pin.directory / vendored.MANIFEST,
            *dockerfiles,
            pin.directory / "NOTICE",
        ):
            if not path.is_file():
                continue
            text = self._pending(path, edits)
            changed = item.current in text
            if changed:
                text = text.replace(item.current, item.target.sha)
            if path in dockerfiles:
                try:
                    text, relabelled = self._retarget_archives(
                        pin, item, text, edits, sources
                    )
                    if not relabelled:
                        text, relabelled = (
                            refresh_classification.retarget_archive_labels(text, item)
                        )
                except UpstreamUnanswered:
                    raise
                except (RuntimeError, OSError) as error:
                    result.reasons.append(
                        f"{item.label}: could not refresh the archive digest label: "
                        f"{str(error)[:200]}"
                    )
                    continue
                try:
                    text, released_asset = (
                        refresh_classification.retarget_release_assets(
                            text, item, self.http
                        )
                    )
                except refresh_classification.ReleaseAssetError as error:
                    result.reasons.append(
                        f"{item.label}: {refresh_classification.RELEASE_ASSET_REVIEW} ({str(error)[:200]})"
                    )
                    continue
                changed = changed or relabelled or released_asset
            if changed:
                edits[path.relative_to(root).as_posix()] = text.encode()
        if item.unverified is None:
            self._set_mark(pin.directory, None, edits)

    def _adapter_sources(self, edits: dict[str, bytes | None]) -> AdapterSources | None:
        """adapter-sources.json with the edits already prepared for it, parsed once per
        move; ``None`` in a tree that declares nothing."""
        path = self.catalog.root / ADAPTER_SOURCES
        if not path.is_file():
            return None
        return AdapterSources.model_validate_json(self._pending(path, edits))

    def _unmovable_archives(
        self,
        pin: refresh_catalog_view.AdapterPin,
        item: refresh_model.Item,
        sources: AdapterSources | None,
    ) -> list[str]:
        """The adapter's files named after the pinned commit that no rule moves with it.

        Only GitHub's pristine archive, declared with its codeload URL as ``origin``,
        moves (``_retarget_archives``). A trimmed or re-packed one would keep its path
        and digest while the Dockerfile's commit moves: the moved tree would not build.
        """
        if not pin.directory.is_dir():
            return []
        root = self.catalog.root
        prefix = pin.directory.relative_to(root).as_posix() + "/"
        named = {
            path.relative_to(root).as_posix()
            for path in pin.directory.rglob(f"*{item.current}*")
            if path.is_file()
        }
        if sources is not None:
            origin = archive_url(item.repo, item.current).lower()
            for source in sources.sources.values():
                for path in source.paths:
                    if path.startswith(prefix) and item.current in path[len(prefix) :]:
                        if (source.origin or "").lower() == origin:
                            named.discard(path)
                        else:
                            named.add(path)
        return sorted(named)

    def _retarget_archives(
        self,
        pin: refresh_catalog_view.AdapterPin,
        item: refresh_model.Item,
        dockerfile: str,
        edits: dict[str, bytes | None],
        sources: AdapterSources | None,
    ) -> tuple[str, bool]:
        """Declare GitHub's archive of the new commit where the adapter vendors the old one.

        A path of this adapter declared in adapter-sources.json with the old commit's
        codeload URL as ``origin`` is GitHub's pristine archive. Its path (named after
        the commit) moves to the new commit's archive, declared with its codeload URL;
        the old path is undeclared and every Dockerfile statement of the old digest
        moves. Nothing is uploaded: a build fetches from the origin until the main
        run's ``adapter-sources reconcile`` mirrors the blob.
        """
        root = self.catalog.root
        if sources is None:  # a tree that declares nothing
            return dockerfile, False
        old_origin = archive_url(item.repo, item.current)
        prefix = pin.directory.relative_to(root).as_posix() + "/"
        moving = [
            (sha256, path)
            for sha256, source in sources.sources.items()
            if (source.origin or "").lower() == old_origin.lower()
            for path in source.paths
            if path.startswith(prefix)
        ]
        if not moving:
            return dockerfile, False
        new_sha256, size = refresh_classification.archive_digest(
            item.repo, item.target.sha
        )
        for old_sha256, path in moving:
            moved = path.replace(item.current, item.target.sha)
            sources = adapter_mirror.declared(
                adapter_mirror.without(sources, [path]),
                {new_sha256: (size, [moved])},
                archive_url(item.repo, item.target.sha),
            )
            edits[path] = None  # placed, never committed: drop the superseded bytes
            dockerfile = dockerfile.replace(old_sha256, new_sha256)
        manifest, ignore = adapter_mirror.documents(
            sources, self._pending(root / ".gitignore", edits)
        )
        edits[ADAPTER_SOURCES] = manifest.encode()
        edits[".gitignore"] = ignore.encode()
        return dockerfile, True

    def _retarget_kit(
        self, directory: Path, item: refresh_model.Item, edits: dict[str, bytes | None]
    ) -> None:
        """Move the kit's own commit where the adapter cites it (labels, the lock)."""
        for dockerfile in adapter_dockerfiles(directory):
            text = self._pending(dockerfile, edits)
            moved = refresh_catalog_view.kit_citation(item.repo).sub(
                lambda m: m.group(1) + item.target.sha, text
            )
            if moved != text:
                edits[dockerfile.relative_to(self.catalog.root).as_posix()] = (
                    moved.encode()
                )
        self._retarget_lock(directory, item, edits)

    def _retarget_lock(
        self, directory: Path, item: refresh_model.Item, edits: dict[str, bytes | None]
    ) -> None:
        """Move the kit commit the adapter's lock was derived from."""
        lock = self._lock(directory, edits)
        if lock is not None:
            lock["kit"]["commit"] = item.target.sha
            self._write_lock(directory, lock, edits)

    def _lock(self, directory: Path, edits: dict[str, bytes | None]) -> Any:
        """The adapter's kit lock with the edits already prepared for it."""
        pending = edits.get(self._lock_path(directory))
        if pending is not None:
            return json.loads(pending)
        return kit_lock.read_lock(directory)

    def _lock_path(self, directory: Path) -> str:
        return (directory / vendored.KIT_LOCK).relative_to(self.catalog.root).as_posix()

    def _write_lock(
        self, directory: Path, lock: Any, edits: dict[str, bytes | None]
    ) -> None:
        edits[self._lock_path(directory)] = kit_lock.lock_text(lock).encode()

    def _image(
        self,
        item: refresh_model.Item,
        recipe: dict[str, Any],
        new_recipe: dict[str, Any],
        result: refresh_model.Assessment,
        edits: dict[str, bytes | None],
    ) -> None:
        """Move the lock, the Dockerfile's FROM and the recorded base to the new digest."""
        pin = item.kit_pin
        directory = self.catalog.root / recipe["execution"]["build"]["context"]["path"]
        if (
            new_recipe.get("runtime", {}).get("engine") == tensorfold.ENGINE
            and new_recipe.get("topology", {}).get("node_count", 1) >= 2
            and not tensorfold.passes_rank_key(directory)
        ):
            result.reasons.append(
                f"the republished image {pin.repo} may carry TensorFold 1.3.8 or later, "
                "which refuses a multi-host group without a shared rank key "
                "(`TF_RANK_SECRET_FILE` / `--rank-secret`), and this recipe's launcher "
                "does not pass one: add the key, then move the image"
            )
        lock = self._lock(directory, edits)
        if lock is not None:
            lock["dependencies"][pin.name] = kit_lock.lock_document(
                lock["kit"]["repo"], lock["kit"]["commit"], [pin]
            )["dependencies"][pin.name]
            self._write_lock(directory, lock, edits)
        self._move_image(
            directory,
            pin.repo,
            pin.immutable,
            lambda written: kit_consumers.image_reference(pin, written),
            new_recipe,
            edits,
            result=result,
        )
        result.evidence.append(
            f"The recipe runs the kit's published image {pin.repo}; it moves to "
            f"`{pin.immutable}` (the kit's declaration), and the thin layer on top is "
            f"rebuilt on it. {refresh_items.REVIEW_HEADER}\n"
        )

    def _move_image(
        self,
        directory: Path,
        repository: str,
        digest: str,
        reference: Callable[[str], str],
        new_recipe: dict[str, Any],
        edits: dict[str, bytes | None],
        *,
        published: bool = False,
        result: refresh_model.Assessment,
    ) -> None:
        """Move the Dockerfile's FROM of ``repository`` and the recorded base image.

        A ``published`` image (the recipe runs it as the creator pushed it) also gets
        its header prose replaced by a note that names no version; a header the note
        cannot replace is named in ``result`` for review, as the kit path does.
        """
        for dockerfile in adapter_dockerfiles(directory):
            text = self._pending(dockerfile, edits)

            def move(match: re.Match[str]) -> str:
                image = match["image"]
                if (
                    "$" in image
                    or kit_consumers.split_image(image)[0].lower() != repository.lower()
                ):
                    return match[0]
                return match["lead"] + reference(image)

            moved = kit_consumers.FROM_LINE.sub(move, text)
            if moved != text:
                if published:
                    moved, noted = refresh_items.IMAGE_NOTE.subn(
                        lambda m: (
                            m["head"]
                            + f"# The published {repository} image, built from the revision "
                            "above; the digest is what runs.\n"
                        ),
                        moved,
                        count=1,
                    )
                    if not noted:
                        result.evidence.append(f"{refresh_items.REVIEW_HEADER}\n")
                edits[dockerfile.relative_to(self.catalog.root).as_posix()] = (
                    moved.encode()
                )
        base = new_recipe["execution"]["build"].get("base_image")
        if base and str(base.get("repository", "")).lower() == repository.lower():
            base["digest"] = digest.removeprefix("sha256:")

    def _pending(self, path: Path, edits: dict[str, bytes | None]) -> str:
        """A file's text with the edits already prepared for it."""
        pending = edits.get(path.relative_to(self.catalog.root).as_posix())
        return path.read_text(encoding="utf-8") if pending is None else pending.decode()

    def _model(
        self,
        item: refresh_model.Item,
        recipe: dict[str, Any],
        new_recipe: dict[str, Any],
        result: refresh_model.Assessment,
        edits: dict[str, bytes | None],
    ) -> None:
        old = self.catalog.models[str(item.model_slug)]
        declared = item.kit_pin is not None
        mounted = (
            None if declared else refresh_classification.mounted_paths(recipe, old)
        )
        try:
            inventory = self._inventory(item.repo, item.target.sha)
            # What a reviewer judges, a file curation leaves out included: a head that
            # changes only a README keeps the finding.
            item.judged = {
                f["path"]: f["sha256"]
                for f in inventory
                if not is_metadata(f["path"], f["roles"])
            }
            new_files = self._curated(old, item, inventory)
        except catalog.AccessDenied:
            if declared or not refresh_classification.gated_payload_identical(
                old,
                self._tree(item.repo, item.current),
                self._tree(item.repo, item.target.sha),
            ):
                raise
            item.noop = True
            result.evidence.append(
                f"### {item.label}\n\nThe repository is gated: its tree shows every "
                "catalogued non-metadata file with the same git id and size at "
                f"`{item.target.sha[:12]}`, so the catalogued revision keeps serving "
                "identical weights; no move is proposed.\n"
            )
            return
        if mounted is not None and refresh_classification.mounted_unchanged(
            old, new_files, mounted
        ):
            self._mounted_noop(item, result)
            return
        identical = payload_identical(old, new_files)
        if (
            not declared
            and not identical
            and self._keeps_checkpoint(item, recipe, new_recipe, old, new_files, result)
        ):
            return
        problems = refresh_classification.model_problems(
            old, new_files, mounted, declared=declared
        )
        result.reasons.extend(f"{item.label}: {p}" for p in problems)
        result.evidence.append(refresh_evidence.model_evidence(item, old, new_files))
        if problems:
            return
        if identical and not declared:
            # Same bytes in every file that is not metadata (a README edit): a
            # second catalogued revision would only duplicate the payload.
            item.noop = True
            result.evidence.append(
                "The newest revision differs only in metadata files; the catalogued "
                "revision keeps serving identical weights, so no move is proposed.\n"
            )
            return
        try:
            fresh = kit_write.successor(
                self.catalog.models.values(), old, item.repo, item.target.sha, new_files
            )
        except kit_lock.KitError as error:
            result.reasons.append(f"{item.label}: {error}")
            return
        if fresh is not None:
            result.evidence.append(
                "The newest revision is already catalogued; reusing it.\n"
            )
        else:
            fresh = refresh_classification.refreshed_model(old, new_files, item.target)
            edits[f"models/{fresh['identity']['slug']}.json"] = (
                refresh_pinning.canonical(fresh)
            )
            edits[f"display/models/{fresh['identity']['slug']}.json"] = (
                kit_write.moved_model_display(
                    self.catalog.root,
                    old["identity"]["slug"],
                    fresh["identity"]["slug"],
                )
            )
        self._retarget_model(new_recipe, old, fresh, result)
        if declared:
            directory = (
                self.catalog.root / recipe["execution"]["build"]["context"]["path"]
            )
            lock = self._lock(directory, edits)
            if lock is not None:
                lock["dependencies"][item.kit_pin.name] = kit_lock.lock_document(
                    lock["kit"]["repo"], lock["kit"]["commit"], [item.kit_pin]
                )["dependencies"][item.kit_pin.name]
                self._write_lock(directory, lock, edits)
        remaining = [
            rid
            for rid in self.catalog.model_references(old["identity"]["slug"])
            if rid != recipe["identity"]["slug"]
        ]
        if not remaining:
            edits[f"models/{old['identity']['slug']}.json"] = None
            edits[f"display/models/{old['identity']['slug']}.json"] = None

    def _keeps_checkpoint(
        self,
        item: refresh_model.Item,
        recipe: dict[str, Any],
        new_recipe: dict[str, Any],
        old: dict[str, Any],
        new_files: list[dict[str, Any]],
        result: refresh_model.Assessment,
    ) -> bool:
        """Whether the Model stays while the kit and image move (a no-op, no review).

        Only when the kit commit the refreshed recipe cites still names the current
        revision: the Model then moves with the kit. What a person must settle is a
        reason: a kit that left the revision without naming the newest one, or an
        adapter file made for the current files.
        """
        pinned, cited = kit_lock.kit_of(recipe), kit_lock.kit_of(new_recipe)
        if pinned is not None and cited is not None:
            where = self._named_in_kit(*cited, item.current)
            if where is not None:
                item.noop = True
                result.declined.append(item.label)
                result.evidence.append(
                    f"### {item.label}\n\n- newest `{item.target.sha}` is not followed: "
                    f"the creator's kit still names the current one (`{where}`)\n"
                )
                return True
            if (
                cited != pinned
                and self._named_in_kit(*pinned, item.current)
                and not self._named_in_kit(*cited, item.target.sha)
            ):
                result.reasons.append(
                    f"{item.label}: the creator's kit at `{cited[1][:12]}` names neither "
                    f"the current revision nor the newest `{item.target.sha[:12]}`; "
                    "choose the revision the new kit is for"
                )
        directory = kit_lock.adapter_of(self.catalog.root, recipe)
        result.reasons.extend(
            f"{item.label}: {tie}"
            for tie in refresh_classification.checkpoint_values(
                refresh_catalog_view.adapter_texts(directory, recipe), old, new_files
            )
        )
        return False

    def _named_in_kit(self, repo: str, commit: str, revision: str) -> str | None:
        """Where a file of the kit that can run names ``revision``.

        One answer forever (both are commits), kept with the upstream trees.
        """
        cache = (
            None
            if self.cache_dir is None
            else self.cache_dir
            / "kit-revisions"
            / f"{repo.replace('/', '__')}@{commit}@{revision}.json"
        )
        if cache is not None and cache.is_file():
            return json.loads(cache.read_text(encoding="utf-8"))
        where = find_in_kit(repo, commit, revision, refresh_model.runs)
        if cache is not None:
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_text(json.dumps(where), encoding="utf-8")
        return where

    def _curated(
        self,
        old: dict[str, Any],
        item: refresh_model.Item,
        new_files: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """The new snapshot's files the Model document is about.

        ``model_files.curate`` against the catalogued revision's own files. When those
        cannot be read the item is a review: nothing tells a sibling from a new file.
        """
        before = {f["path"] for f in self._inventory(item.repo, item.current)}
        return curate(old, before, new_files, declared=item.kit_pin is not None)

    @staticmethod
    def _mounted_noop(
        item: refresh_model.Item, result: refresh_model.Assessment
    ) -> None:
        # The recipe mounts some files of the Model and none of them changed: the move
        # would only relabel identical inputs (other files concern other recipes).
        item.noop = True
        result.evidence.append(
            f"- {item.label}: every file this recipe mounts is the same bytes at "
            f"`{item.target.sha[:12]}`, so this move alone is not a refresh.\n"
        )

    def _tree(self, repo: str, revision: str) -> list[Any]:
        """One snapshot's recursive tree, fetched once per run."""
        key = (repo, revision)
        if key not in self.trees:
            self.trees[key] = catalog._get_tree(
                f"https://huggingface.co/api/models/{quote(repo, safe='/')}"
                f"/tree/{revision}?recursive=true&expand=true&limit=100"
            )
        return self.trees[key]

    def _inventory(self, repo: str, revision: str) -> list[dict[str, Any]]:
        cache = (
            None
            if self.cache_dir is None
            else self.cache_dir / "hf" / f"{repo.replace('/', '__')}@{revision}.json"
        )
        if cache is not None and cache.is_file():
            return json.loads(cache.read_text(encoding="utf-8"))
        artifacts = catalog.inventory(repo, revision, self._tree(repo, revision))
        if cache is not None:
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_text(json.dumps(artifacts), encoding="utf-8")
        return artifacts

    def _retarget_model(
        self,
        new_recipe: dict[str, Any],
        old: dict[str, Any],
        fresh: dict[str, Any],
        result: refresh_model.Assessment,
    ) -> None:
        old_ids = {f["path"]: f for f in old["files"]}
        new_ids = {f["path"]: f for f in fresh["files"]}
        by_old_id = {
            f["id"]: new_ids[path] for path, f in old_ids.items() if path in new_ids
        }
        new_ids_by_id = {f["id"] for f in fresh["files"]} - {
            f["id"] for f in old["files"]
        }
        content = document_sha256(fresh)
        # A revision a launcher is told, under whatever name, moves with its Model.
        replaced = old["source"].get("revision")
        for variable in new_recipe.get("runtime", {}).get("environment", []):
            if replaced and variable["value"] == replaced:
                variable["value"] = fresh["source"]["revision"]
        old_total = new_total = 0
        for reference in new_recipe["models"]:
            model = reference["model"]
            if model["slug"] != old["identity"]["slug"]:
                continue
            model["slug"] = fresh["identity"]["slug"]
            model["content_sha256"] = content
            # A recipe that mounts every file of the Model mounts every file of the new
            # one: a file the revision adds (a chat template) reaches it, one it drops
            # (a README) leaves it.
            everything = {s["file_id"] for s in reference["files"]} == {
                f["id"] for f in old["files"]
            }
            if everything:
                template = reference["files"][0]
                shapes = {
                    json.dumps([s.get("mount"), s.get("roles")], sort_keys=True)
                    for s in reference["files"]
                }
                if len(shapes) != 1:
                    result.reasons.append(
                        "the recipe mounts every file of the Model, but not all the "
                        "same way; rebind it by hand"
                    )
                    return
                for selected in list(reference["files"]):
                    if selected["file_id"] not in by_old_id:
                        reference["files"].remove(selected)
                        old_total += next(
                            f["size_bytes"]
                            for f in old["files"]
                            if f["id"] == selected["file_id"]
                        )
                kept = {f["path"] for f in old["files"]}
                for entry in fresh["files"]:
                    if entry["path"] in kept:
                        continue
                    reference["files"].append(
                        {
                            "file_id": entry["id"],
                            "id": kit_write.selection_id(
                                reference["id"], template, entry["id"]
                            ),
                            "mount": template["mount"],
                            "roles": template["roles"],
                        }
                    )
                    new_total += entry["size_bytes"]
            for selected in reference["files"]:
                before = selected["file_id"]
                if before in new_ids_by_id:
                    continue  # added above for a recipe that mounts everything
                if before not in by_old_id:
                    result.reasons.append(
                        f"the recipe selects a file the newest revision no longer has "
                        f"(id `{before}`)"
                    )
                    return
                replacement = by_old_id[before]
                old_entry = next(f for f in old["files"] if f["id"] == before)
                old_total += old_entry["size_bytes"]
                new_total += replacement["size_bytes"]
                selected["id"] = kit_write.selection_id(
                    reference["id"], selected, replacement["id"]
                )
                selected["file_id"] = replacement["id"]
            if everything:
                # Every file in the Model's order: the list a file_selection expands to.
                order = {
                    entry["id"]: index for index, entry in enumerate(fresh["files"])
                }
                reference["files"].sort(key=lambda selected: order[selected["file_id"]])
            if len({s["id"] for s in reference["files"]}) != len(reference["files"]):
                result.reasons.append(
                    f"selected file ids of Model '{reference['id']}' collide once cut "
                    "to 64 characters; rebind it by hand"
                )
                return
        if old_total != new_total:
            delta = new_total - old_total
            roles = new_recipe["topology"]["roles"]
            if any(
                abs(delta) * 100 > role["resources"]["disk"]["artifact_bytes"]
                for role in roles
            ):
                result.reasons.append(
                    f"model sizes changed ({old_total} -> {new_total} bytes) and the recipe's "
                    f"disk envelope would change by more than {refresh_model.MATERIAL_ENVELOPE_PERCENT}%"
                )
                return
            # The artifact envelope follows the selected files' sizes (the sum over
            # the recipe's models, or that sum plus a declared allowance), so shift
            # it by the size difference.
            for role in roles:
                role["resources"]["disk"]["artifact_bytes"] += delta

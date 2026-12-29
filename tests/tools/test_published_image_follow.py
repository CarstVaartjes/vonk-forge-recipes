"""A recipe that runs its source's published image follows the image, not the commits.

#1297 moved eugr's nemotron recipes to a newer eugr/spark-vllm-docker commit while the
Dockerfile kept building FROM the same eugr/spark-vllm digest: a new build and a claim of
a revision the image does not contain. The refresher now moves such a recipe only when
the published tag names another digest, to the build commit that image records; a pin
move that changes no file the recipe uses is never a refresh on its own; and
``tools/recipes-cli check-image-provenance`` holds a changed recipe to its image's recorded commit.
"""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import os
import tarfile
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import patch

from documents import json_document

from recipe_tooling import base_image_holds as base_holds
from recipe_tooling import github_facts, vendored_upstream
from recipe_tooling.checks import image_provenance
from recipe_tooling.kit_pins import consumers as kit_consumers
from recipe_tooling.kit_pins import model as kit_model
from recipe_tooling.kit_pins import upstream as kit_upstream
from recipe_tooling.refresh_upstream import apply as refresh_apply
from recipe_tooling.refresh_upstream import assessment as refresh_assessment
from recipe_tooling.refresh_upstream import catalog_view as refresh_catalog_view
from recipe_tooling.refresh_upstream import classification as refresh_classification
from recipe_tooling.refresh_upstream import github as refresh
from recipe_tooling.refresh_upstream import github as refresh_github
from recipe_tooling.refresh_upstream import http as refresh_http
from recipe_tooling.refresh_upstream import items as refresh_items
from recipe_tooling.refresh_upstream import model as refresh_model
from recipe_tooling.refresh_upstream import publish as refresh_publish
from recipe_tooling.refresh_upstream import render as refresh_render
from recipe_tooling.upstream_http import UpstreamBusy

guard: Any = image_provenance

SOURCE = "eugr/spark-vllm-docker"
IMAGE = "docker.io/eugr/spark-vllm"
OLD = "a" * 40
BUILT = "b" * 40
PINNED = "sha256:" + "1" * 64


def sha(body: bytes) -> str:
    return "sha256:" + hashlib.sha256(body).hexdigest()


def metadata_layer(text: str) -> bytes:
    data = text.encode()
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as archive:
        member = tarfile.TarInfo("workspace/build-metadata.yaml")
        member.size = len(data)
        archive.addfile(member, io.BytesIO(data))
    return gzip.compress(buffer.getvalue())


class FakeRegistry:
    """Anonymous registry: ``latest`` and every manifest and blob by digest."""

    def __init__(
        self, labels: dict[str, str], layer: bytes | None, later: tuple[bytes, ...] = ()
    ) -> None:
        config = json.dumps({"config": {"Labels": labels}}).encode()
        blobs = [*([] if layer is None else [layer]), *later]
        layers = [{"digest": sha(blob), "size": len(blob)} for blob in blobs]
        manifest = json.dumps(
            {"schemaVersion": 2, "config": {"digest": sha(config)}, "layers": layers}
        ).encode()
        self.digest = sha(manifest)
        self.calls = 0
        self.objects = {
            "latest": manifest,
            self.digest: manifest,
            sha(config): config,
        }
        self.objects |= {sha(blob): blob for blob in blobs}

    def __call__(self, url: str, _headers: dict[str, str]):
        self.calls += 1
        body = self.objects.get(url.rsplit("/", 1)[1])
        if body is None:
            return 404, {}, b""
        return 200, {"docker-content-digest": sha(body)}, body


def eugr_registry(commit: str = BUILT) -> FakeRegistry:
    return FakeRegistry(
        {"org.opencontainers.image.version": "24.04"},
        metadata_layer(
            f"build_date: 2026-10-13T00:40:45Z\nbuild_script_commit: {commit}\n"
            "vllm_version: 0.31.1rc1.dev380+g6202d0fb1.d20261013\n"
            "vllm_commit: 6202d0fb148b1f639c0d3e809d0012ed42af54bf\n"
        ),
    )


class ProvenanceTests(unittest.TestCase):
    def test_build_metadata_of_the_last_layer_names_the_commit(self) -> None:
        fake = eugr_registry()
        registry = kit_upstream.Registry(fake)
        found = registry.provenance(IMAGE, fake.digest, SOURCE)
        assert found == (BUILT, "2026-10-13")
        # Recipes sharing an image read it once a run (anonymous pulls are limited).
        calls = fake.calls
        registry.provenance(IMAGE, fake.digest, SOURCE)
        registry.resolve(IMAGE, fake.digest)
        assert fake.calls == calls

    def test_build_metadata_is_found_below_later_layers(self) -> None:
        # eugr's Dockerfile refreshes the system packages after it adds the file.
        upgrade = b"\0" * (kit_model.MAX_METADATA_LAYER + 1)
        fake = FakeRegistry(
            {},
            metadata_layer(
                f"build_date: 2026-12-23T13:23:55Z\nbuild_script_commit: {BUILT}\n"
            ),
            later=(b"not a metadata layer", upgrade),
        )
        found = kit_upstream.Registry(fake).provenance(IMAGE, fake.digest, SOURCE)
        assert found == (BUILT, "2026-12-23")

    def test_an_oci_revision_label_of_the_source_names_the_commit(self) -> None:
        fake = FakeRegistry(
            {
                "org.opencontainers.image.revision": BUILT,
                "org.opencontainers.image.source": f"https://github.com/{SOURCE}.git",
                "org.opencontainers.image.created": "2026-10-01T00:00:00Z",
            },
            None,
        )
        found = kit_upstream.Registry(fake).provenance(IMAGE, fake.digest, SOURCE)
        assert found == (BUILT, "2026-10-01")

    def test_another_repository_or_no_record_is_never_guessed(self) -> None:
        other = FakeRegistry(
            {
                "org.opencontainers.image.revision": BUILT,
                "org.opencontainers.image.source": "https://github.com/vllm-project/vllm",
            },
            None,
        )
        registry = kit_upstream.Registry(other)
        assert registry.provenance(IMAGE, other.digest, SOURCE) is None
        bare = FakeRegistry({}, metadata_layer("build_date: 2026-10-13\n"))
        assert (
            kit_upstream.Registry(bare).provenance(IMAGE, bare.digest, SOURCE) is None
        )


def write_recipe(
    root: Path,
    source: str,
    digest: str = PINNED,
    pinned: str = OLD,
    mark: str | None = None,
) -> dict[str, Any]:
    root.joinpath("policy").mkdir(exist_ok=True)
    (root / "policy/published-images.json").write_text(
        json.dumps({"images": {IMAGE: {"source": SOURCE, "tag": "latest"}}})
    )
    adapter = root / "adapters/eugr/x"
    adapter.mkdir(parents=True)
    (adapter / "Dockerfile").write_text(
        f"FROM {IMAGE}@{digest}\n\n"
        f'LABEL org.opencontainers.image.source="https://github.com/{source}" \\\n'
        f'      org.opencontainers.image.revision="{pinned}"\n'
    )
    manifest_source = {"commit": pinned, "repo": source}
    if mark is not None:
        manifest_source["unverified"] = mark
    (adapter / "vendored-upstream.json").write_text(
        json.dumps({"ours": [], "source": manifest_source}, indent=2) + "\n"
    )
    recipe = {
        "identity": {"slug": "recipe"},
        "provenance": {
            "attribution": ["eugr"],
            "source_reference": f"https://github.com/{source}/tree/{pinned}",
        },
        "release": {"version": "prebuilt-vllm-current", "released_at": "2026-10-01"},
        "models": [],
        "execution": {
            "build": {
                "base_image": {
                    "repository": IMAGE,
                    "digest": digest.removeprefix("sha256:"),
                },
                "context": {"path": "adapters/eugr/x"},
            }
        },
    }
    (root / "recipes").mkdir()
    (root / "recipes/recipe.json").write_text(json.dumps(recipe))
    return recipe


class TaggedFacts:
    """The one GitHub answer the refresh reads for a followed image: the repository's tags."""

    def __init__(self, tags: dict[str, str], down: bool = False) -> None:
        self.tags = tags
        self.down = down

    def repo_facts(self, repo: str) -> github_facts.RepoFacts:
        if self.down:
            raise RuntimeError("HTTP 502")
        commits = tuple(
            (name, github_facts.Commit(oid, "2026-10-12T00:00:00Z"))
            for name, oid in self.tags.items()
        )
        return github_facts.RepoFacts(repo, False, "main", None, None, commits)


class RefreshTests(unittest.TestCase):
    def assess(
        self,
        fake: FakeRegistry,
        compare: Any,
        tags: dict[str, str] | None = None,
        down: bool = False,
    ) -> Any:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_recipe(root, SOURCE)
            assessor = refresh_assessment.Assessor(
                refresh_catalog_view.Catalog.load(root),
                TaggedFacts(tags or {}, down),  # pyright: ignore[reportArgumentType]
                None,
                {"recipes": []},
            )
            source = kit_upstream.Upstream(None, None, kit_upstream.Registry(fake))  # pyright: ignore[reportArgumentType]
            empty = vendored_upstream.Tree({}, True)
            with (
                patch.object(refresh_http, "kit_upstream", lambda _http: source),
                patch.object(refresh_items, "compare_commits", compare),
                patch.object(vendored_upstream, "fetch_tree", lambda *_: empty),
            ):
                result = assessor.assess("recipe")
            result.edits = {
                k: v for k, v in result.edits.items() if v != (root / k).read_bytes()
            }
            return result

    @staticmethod
    def identical(*_: Any) -> Any:
        return refresh_model.Comparison("ahead", [], [], False, "u")

    def test_an_unchanged_image_proposes_nothing_however_far_the_source_moved(
        self,
    ) -> None:
        fake = eugr_registry()
        fake.objects["latest"] = b"{}"
        with tempfile.TemporaryDirectory() as tmp:
            write_recipe(Path(tmp), SOURCE, sha(b"{}"))
            catalog = refresh_catalog_view.Catalog.load(Path(tmp))
            source = kit_upstream.Upstream(None, None, kit_upstream.Registry(fake))  # pyright: ignore[reportArgumentType]
            newest = refresh_model.Target(
                "github", SOURCE, "c" * 40, "d", "tag", "1", "u"
            )
            result = refresh_items.collect_items(
                catalog,
                "recipe",
                TaggedFacts({}),  # pyright: ignore[reportArgumentType]
                lambda *_: newest,
                source,
            )
        assert not result.drifted
        assert "unchanged" in result.evidence[0]

    def test_a_new_image_moves_from_labels_and_reference_to_its_build_commit(
        self,
    ) -> None:
        fake = eugr_registry()
        result = self.assess(fake, self.identical)
        assert result.mechanical, result.reasons
        dockerfile = result.edits["adapters/eugr/x/Dockerfile"].decode()
        assert f"FROM {IMAGE}@{fake.digest}" in dockerfile
        assert f'revision="{BUILT}"' in dockerfile
        recipe = json_document(result.edits["recipes/recipe.json"])
        assert recipe["provenance"]["source_reference"].endswith(BUILT)
        assert recipe["execution"]["build"]["base_image"][
            "digest"
        ] == fake.digest.removeprefix("sha256:")
        assert recipe["release"]["version"] == "prebuilt-vllm-current"

    def test_an_image_follow_carries_the_version_released_at_its_build_commit(
        self,
    ) -> None:
        tags = {"v0.9.0": "c" * 40, "v0.6.9": BUILT, "nightly": BUILT}
        result = self.assess(eugr_registry(), self.identical, tags)
        (item,) = [i for i in result.items if i.kind == "source"]
        assert item.target.version == "0.6.9"
        assert item.target.date == "2026-10-12"  # the tag's commit, not the image build
        assert (
            refresh_classification.released(
                {"release": {"version": "0.6.7", "released_at": "2026-10-01"}},
                result.items,
            )[0]
            == "0.6.9"
        )

    def test_a_held_image_that_records_no_commit_is_not_a_review(self) -> None:
        fake = FakeRegistry({}, None)
        hold = base_holds.BaseImageHold.model_validate(
            {
                "base_image": {"repository": IMAGE, "digest": PINNED[7:]},
                "reason": "why",
                "upstream": "https://example.invalid/x",
            }
        )
        with patch.object(base_holds, "holds", lambda _root: {"recipe": hold}):
            result = self.assess(fake, self.identical)
        assert not result.reasons
        assert not result.drifted

    def test_a_held_image_that_records_no_commit_declines_but_an_unheld_one_reviews(
        self,
    ) -> None:
        fake = FakeRegistry({}, None)
        hold = base_holds.BaseImageHold.model_validate(
            {
                "base_image": {"repository": IMAGE, "digest": PINNED[7:]},
                "reason": "why",
                "upstream": "https://example.invalid/x",
            }
        )
        with patch.object(base_holds, "holds", lambda _root: {"recipe": hold}):
            held = self.assess(fake, self.identical)
        unheld = self.assess(fake, self.identical)
        assert not held.reasons
        assert not held.drifted
        assert held.declined
        assert not unheld.mechanical
        assert "records no build commit" in unheld.reasons[0]

    def test_github_not_answering_for_the_version_is_unreachable_not_a_fallback(
        self,
    ) -> None:
        result = self.assess(eugr_registry(), self.identical, down=True)
        assert result.items == []
        assert result.unreachable

    def test_the_image_version_is_carried_only_when_something_else_moves(
        self,
    ) -> None:
        fake = eugr_registry()

        def run(label: str, tags: dict[str, str], other: str | None) -> Any:
            """Assess an unchanged image at ``label``, with a kit move of kind ``other``."""
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                recipe = write_recipe(root, SOURCE, fake.digest, pinned=BUILT)
                recipe["release"]["version"] = label
                (root / "recipes/recipe.json").write_text(json.dumps(recipe))
                assessor = refresh_assessment.Assessor(
                    refresh_catalog_view.Catalog.load(root),
                    TaggedFacts(tags),  # pyright: ignore[reportArgumentType]
                    None,
                    {"recipes": []},
                )
                source = kit_upstream.Upstream(None, None, kit_upstream.Registry(fake))  # pyright: ignore[reportArgumentType]
                collected = refresh_items.collect_items

                def with_other(*args: Any) -> Any:
                    result = collected(*args)
                    if other is not None:
                        result.items.append(
                            refresh_model.Item(
                                "source",
                                other,
                                "creator/kit",
                                OLD,
                                refresh_model.Target(
                                    other,
                                    "creator/kit",
                                    "d" * 40,
                                    "2026-10-14",
                                    None,
                                    None,
                                    "u",
                                ),
                            )
                        )
                    return result

                with (
                    patch.object(refresh_http, "kit_upstream", lambda _http: source),
                    patch.object(refresh_items, "collect_items", with_other),
                    patch.object(
                        vendored_upstream,
                        "fetch_tree",
                        lambda *_: vendored_upstream.Tree({}, True),
                    ),
                ):
                    result = assessor.assess("recipe")
                released = result.edits.get("recipes/recipe.json")
                return result, None if released is None else json_document(released)

        tags = {"v0.6.9": BUILT}
        # Alone, wrong label or equal: nothing moves and nothing is edited.
        for label in ("0.6.7", "0.6.9"):
            result, _ = run(label, tags, None)
            assert not result.drifted
            assert not result.edits
        # A move that becomes a no-op leaves the label alone too.
        result, _ = run("0.6.7", tags, "huggingface")
        assert not result.edits
        # Something else moves the recipe: the image's version wins over the step,
        # whether the label is wrong or equal.
        carried = refresh_model.Item(
            "source",
            "github",
            SOURCE,
            BUILT,
            refresh_model.Target(
                "github", SOURCE, BUILT, "2026-10-12", "v0.6.9", "0.6.9", "u"
            ),
            version_only=True,
        )
        kit_move = refresh_model.Item(
            "source",
            "github",
            "creator/kit",
            OLD,
            refresh_model.Target(
                "github", "creator/kit", "d" * 40, "2026-10-14", None, None, "u"
            ),
        )
        for label in ("0.6.7", "0.6.9"):
            recipe = {"release": {"version": label, "released_at": "2026-10-01"}}
            assert (
                refresh_classification.released(recipe, [carried, kit_move])[0]
                == "0.6.9"
            )

    def test_a_republished_image_at_the_same_commit_still_moves_the_digest(
        self,
    ) -> None:
        fake = eugr_registry()  # a new digest recording the commit the pin already has
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_recipe(root, SOURCE, pinned=BUILT)
            assessor = refresh_assessment.Assessor(
                refresh_catalog_view.Catalog.load(root),
                TaggedFacts({"v0.6.9": BUILT}),  # pyright: ignore[reportArgumentType]
                None,
                {"recipes": []},
            )
            source = kit_upstream.Upstream(None, None, kit_upstream.Registry(fake))  # pyright: ignore[reportArgumentType]
            with (
                patch.object(refresh_http, "kit_upstream", lambda _http: source),
                patch.object(refresh_items, "compare_commits", self.identical),
                patch.object(
                    vendored_upstream,
                    "fetch_tree",
                    lambda *_: vendored_upstream.Tree({}, True),
                ),
            ):
                result = assessor.assess("recipe")
        assert (
            f"FROM {IMAGE}@{fake.digest}"
            in (result.edits["adapters/eugr/x/Dockerfile"] or b"").decode()
        )

    def test_an_image_commit_no_release_names_steps_the_recipes_own_version(
        self,
    ) -> None:
        tags = {"v0.9.0": "c" * 40}
        result = self.assess(eugr_registry(), self.identical, tags)
        (item,) = [i for i in result.items if i.kind == "source"]
        assert item.target.version is None
        assert (
            refresh_classification.released(
                {"release": {"version": "0.6.7", "released_at": "2026-10-01"}},
                result.items,
            )[0]
            == "0.6.8"
        )

    def test_a_tag_that_is_gone_is_a_review_not_an_unanswered_read(self) -> None:
        with patch.object(
            kit_upstream.Registry, "resolve", side_effect=kit_model.NotServed("404")
        ):
            result = self.assess(eugr_registry(), self.identical)
        assert result.reasons
        assert not result.unreachable

    def test_a_tag_naming_an_older_build_never_downgrades_the_pin(self) -> None:
        # A promoted release (:latest) behind a pin taken from a newer main image.
        def behind(*_: Any) -> Any:
            return refresh_model.Comparison("behind", [], [], False, "u")

        result = self.assess(eugr_registry(), behind)
        assert not result.drifted, result.reasons
        assert result.edits == {}

    @staticmethod
    def missing(*_: Any) -> Any:
        raise RuntimeError("HTTP 422: No commit found")

    def test_github_unreadable_for_an_image_commit_waits(self) -> None:
        with patch.object(refresh_items, "commit_on_github", lambda *_: None):
            result = self.assess(eugr_registry(), self.missing)
        assert not result.mechanical
        assert not result.reasons
        assert result.unreachable
        assert result.edits == {}

    def test_a_busy_github_for_an_image_commit_is_unreachable_not_a_decision(
        self,
    ) -> None:
        def busy(*_: Any) -> Any:
            raise UpstreamBusy("api.github.com is rate limited; not checked this run")

        with patch.object(refresh_items, "commit_on_github", busy):
            result = self.assess(eugr_registry(), self.missing)
        assert not result.mechanical
        assert not result.for_review
        assert not result.reasons
        assert result.unreachable
        assert result.edits == {}

    def test_an_image_built_from_an_unpublished_commit_moves_for_review(self) -> None:
        fake = eugr_registry()
        with patch.object(refresh_items, "commit_on_github", lambda *_: False):
            result = self.assess(fake, self.missing)
        # Followed by digest, provenance marked, held for a person (never armed).
        assert result.for_review, result.reasons
        assert not result.mechanical
        dockerfile = result.edits["adapters/eugr/x/Dockerfile"].decode()
        assert f"FROM {IMAGE}@{fake.digest}" in dockerfile
        assert f'revision="{BUILT}"' in dockerfile
        recipe = json_document(result.edits["recipes/recipe.json"])
        assert recipe["provenance"]["source_reference"].endswith(BUILT)
        manifest = json.loads(result.edits["adapters/eugr/x/vendored-upstream.json"])
        assert manifest["source"]["commit"] == BUILT
        assert (
            manifest["source"]["unverified"]
            == f"commit {BUILT} not on github.com/{SOURCE}"
        )
        result.pull_request = 7
        body = refresh_render.issue_body(result)
        assert "#7" in body
        assert "not on GitHub" in body
        assert "vllm_version: 0.31.1rc1" in body  # what the image itself shows
        assert "Needs review" in refresh_render.pr_body(result)

    def test_a_move_off_an_unpublished_pin_is_held_and_drops_the_mark(self) -> None:
        fake = eugr_registry("c" * 40)  # the new image's commit is published
        mark = f"commit {BUILT} not on github.com/{SOURCE}"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_recipe(root, SOURCE, pinned=BUILT, mark=mark)
            assessor = refresh_assessment.Assessor(
                refresh_catalog_view.Catalog.load(root),
                TaggedFacts({}),  # pyright: ignore[reportArgumentType]
                None,
                {"recipes": []},
            )
            source = kit_upstream.Upstream(None, None, kit_upstream.Registry(fake))  # pyright: ignore[reportArgumentType]
            with (
                patch.object(refresh_http, "kit_upstream", lambda _http: source),
                patch.object(refresh_items, "compare_commits", self.missing),
                patch.object(refresh_items, "commit_on_github", lambda *_: True),
            ):
                result = assessor.assess("recipe")
            result.edits = {
                k: v for k, v in result.edits.items() if v != (root / k).read_bytes()
            }
        assert result.for_review, result.reasons
        assert "never published" in result.held[0]
        dockerfile = result.edits["adapters/eugr/x/Dockerfile"].decode()  # pyright: ignore[reportOptionalMemberAccess]
        assert f"FROM {IMAGE}@{fake.digest}" in dockerfile
        manifest = json.loads(result.edits["adapters/eugr/x/vendored-upstream.json"])  # pyright: ignore[reportArgumentType]
        assert manifest["source"] == {"commit": "c" * 40, "repo": SOURCE}

    def test_the_mark_goes_once_github_serves_the_commit(self) -> None:
        fake = eugr_registry()
        mark = f"commit {BUILT} not on github.com/{SOURCE}"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_recipe(root, SOURCE, fake.digest, pinned=BUILT, mark=mark)
            assessor = refresh_assessment.Assessor(
                refresh_catalog_view.Catalog.load(root),
                TaggedFacts({}),  # pyright: ignore[reportArgumentType]
                None,
                {"recipes": []},
            )
            source = kit_upstream.Upstream(None, None, kit_upstream.Registry(fake))  # pyright: ignore[reportArgumentType]
            for served in (False, True):
                with (
                    patch.object(refresh_http, "kit_upstream", lambda _http: source),
                    patch.object(
                        refresh_items, "commit_on_github", lambda *_, s=served: s
                    ),
                ):
                    result = assessor.assess("recipe")
                if not served:
                    assert not result.drifted  # still unpublished: nothing to do
                    continue
                assert result.mechanical, result.reasons
                assert sorted(result.edits) == [
                    "adapters/eugr/x/vendored-upstream.json"
                ]
                manifest = json.loads(
                    result.edits["adapters/eugr/x/vendored-upstream.json"]  # pyright: ignore[reportArgumentType]
                )
                assert manifest["source"] == {"commit": BUILT, "repo": SOURCE}

    def test_an_image_without_a_build_record_is_a_review(self) -> None:
        result = self.assess(FakeRegistry({}, None), self.identical)
        assert not result.mechanical
        assert "records no build commit" in result.reasons[0]

    def test_a_commit_move_that_changes_no_used_file_is_not_a_refresh(self) -> None:
        # Not a followed image (its image is published by nobody): the classic source pin,
        # whose newest commit changes nothing the recipe uses.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_recipe(root, "someone/recipe")
            (root / "policy/published-images.json").write_text('{"images": {}}')
            assessor = refresh_assessment.Assessor(
                refresh_catalog_view.Catalog.load(root),
                TaggedFacts({}),  # pyright: ignore[reportArgumentType]
                None,
                {"recipes": []},
            )
            newest = refresh_model.Target(
                "github", "someone/recipe", BUILT, "d", None, None, "u"
            )
            assessor.target = lambda *_: newest  # pyright: ignore[reportAttributeAccessIssue]
            empty = vendored_upstream.Tree({}, True)
            with (
                patch.object(refresh_items, "compare_commits", self.identical),
                patch.object(vendored_upstream, "fetch_tree", lambda *_: empty),
            ):
                result = assessor.assess("recipe")
        assert not result.drifted
        assert result.edits == {}


class KitSourceTests(unittest.TestCase):
    """A recipe whose source is a kit repository still follows the image its adapter runs."""

    KIT = "kit/recipes"
    KIT_COMMIT = "e" * 40  # the kit's commit is none of the image's recorded commits

    def registries(self) -> tuple[FakeRegistry, FakeRegistry]:
        pinned, tag = eugr_registry(OLD), eugr_registry(BUILT)
        tag.objects.update({k: v for k, v in pinned.objects.items() if k != "latest"})
        return pinned, tag

    def prepare(self, root: Path, digest: str, kit_block: bool = False) -> None:
        write_recipe(root, self.KIT, digest, pinned=self.KIT_COMMIT)
        if kit_block:
            manifest = root / "adapters/eugr/x/vendored-upstream.json"
            document = json.loads(manifest.read_text())
            document["kit"] = {"dependencies": {}}
            manifest.write_text(json.dumps(document))
            (root / "adapters/eugr/x/kit-lock.json").write_text(
                json.dumps(
                    {
                        "dependencies": {},
                        "kit": {"commit": self.KIT_COMMIT, "repo": self.KIT},
                    }
                )
            )

    def collect(self, compare: Any) -> tuple[Any, FakeRegistry]:
        pinned, tag = self.registries()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.prepare(root, pinned.digest)
            assert kit_consumers.followed_image(root, root / "adapters/eugr/x") == (
                IMAGE,
                "latest",
                pinned.digest,
                SOURCE,
            )
            same = refresh_model.Target(
                "github", self.KIT, self.KIT_COMMIT, "d", None, None, "u"
            )
            with patch.object(refresh_items, "compare_commits", compare):
                result = refresh_items.collect_items(
                    refresh_catalog_view.Catalog.load(root),
                    "recipe",
                    TaggedFacts({}),  # pyright: ignore[reportArgumentType]
                    lambda *_: same,
                    kit_upstream.Upstream(None, None, kit_upstream.Registry(tag)),  # pyright: ignore[reportArgumentType]
                )
        return result, tag

    def test_a_newer_tag_moves_the_image_and_an_older_tag_keeps_the_pin(self) -> None:
        result, tag = self.collect(RefreshTests.identical)
        (item,) = result.items
        # The image's own record is the pin; the kit commit plays no part in it.
        assert (item.kind, item.repo, item.current, item.target.sha) == (
            "adapter",
            SOURCE,
            OLD,
            BUILT,
        )
        assert item.image == (IMAGE, tag.digest)

        def behind(*_: Any) -> Any:
            return refresh_model.Comparison("behind", [], [], False, "u")

        result, _ = self.collect(behind)
        assert result.items == []
        assert "the pin stays" in result.evidence[0]

    def test_an_image_move_never_moves_the_kit_lock_and_is_not_held(self) -> None:
        pinned, tag = self.registries()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.prepare(root, pinned.digest, kit_block=True)
            assessor = refresh_assessment.Assessor(
                refresh_catalog_view.Catalog.load(root),
                TaggedFacts({}),  # pyright: ignore[reportArgumentType]
                None,
                {"recipes": []},
            )
            assessor.target = lambda *_: refresh_model.Target(  # pyright: ignore[reportAttributeAccessIssue]
                "github", self.KIT, self.KIT_COMMIT, "d", None, None, "u"
            )
            source = kit_upstream.Upstream(None, None, kit_upstream.Registry(tag))  # pyright: ignore[reportArgumentType]
            with (
                patch.object(refresh_http, "kit_upstream", lambda _http: source),
                patch.object(refresh_items, "compare_commits", RefreshTests.identical),
                patch.object(
                    vendored_upstream,
                    "fetch_tree",
                    lambda *_: vendored_upstream.Tree({}, True),
                ),
            ):
                result = assessor.assess("recipe")
        assert not result.reasons, result.reasons
        assert (
            f"FROM {IMAGE}@{tag.digest}"
            in (result.edits["adapters/eugr/x/Dockerfile"] or b"").decode()
        )
        lock = result.edits.get("adapters/eugr/x/kit-lock.json")
        assert not lock or json.loads(lock)["kit"]["commit"] == self.KIT_COMMIT

    def test_a_kit_move_keeps_the_image_move_in_the_same_dockerfile(self) -> None:
        # #3531: the kit's retarget re-read the Dockerfile from disk and dropped the
        # FROM move made for the image, leaving the recipe's base_image digest ahead.
        pinned, tag = self.registries()
        new_kit = "f" * 40
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.prepare(root, pinned.digest, kit_block=True)
            dockerfile = root / "adapters/eugr/x/Dockerfile"
            dockerfile.write_text(
                f"# https://github.com/{self.KIT}/tree/{self.KIT_COMMIT}/dir\n"
                + dockerfile.read_text()
            )
            assessor = refresh_assessment.Assessor(
                refresh_catalog_view.Catalog.load(root),
                TaggedFacts({}),  # pyright: ignore[reportArgumentType]
                None,
                {"recipes": []},
            )
            assessor.target = lambda *_: refresh_model.Target(  # pyright: ignore[reportAttributeAccessIssue]
                "github", self.KIT, new_kit, "d", None, None, "u"
            )
            source = kit_upstream.Upstream(None, None, kit_upstream.Registry(tag))  # pyright: ignore[reportArgumentType]
            with (
                patch.object(refresh_http, "kit_upstream", lambda _http: source),
                patch.object(refresh_items, "compare_commits", RefreshTests.identical),
                patch.object(
                    vendored_upstream,
                    "fetch_tree",
                    lambda *_: vendored_upstream.Tree({}, True),
                ),
            ):
                result = assessor.assess("recipe")
        text = (result.edits["adapters/eugr/x/Dockerfile"] or b"").decode()
        assert f"FROM {IMAGE}@{tag.digest}" in text
        assert f"/tree/{new_kit}/dir" in text
        recipe = json_document(result.edits["recipes/recipe.json"] or b"")
        assert recipe["execution"]["build"]["base_image"]["digest"] == (
            tag.digest.removeprefix("sha256:")
        )

    def test_an_unpublished_image_commit_writes_no_mark_the_recipe_never_claimed(
        self,
    ) -> None:
        pinned, tag = self.registries()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.prepare(root, pinned.digest)
            assessor = refresh_assessment.Assessor(
                refresh_catalog_view.Catalog.load(root),
                TaggedFacts({}),  # pyright: ignore[reportArgumentType]
                None,
                {"recipes": []},
            )
            assessor.target = lambda *_: refresh_model.Target(  # pyright: ignore[reportAttributeAccessIssue]
                "github", self.KIT, self.KIT_COMMIT, "d", None, None, "u"
            )
            source = kit_upstream.Upstream(None, None, kit_upstream.Registry(tag))  # pyright: ignore[reportArgumentType]
            with (
                patch.object(refresh_http, "kit_upstream", lambda _http: source),
                patch.object(refresh_items, "compare_commits", RefreshTests.missing),
                patch.object(refresh_items, "commit_on_github", lambda *_: False),
                patch.object(
                    vendored_upstream,
                    "fetch_tree",
                    lambda *_: vendored_upstream.Tree({}, True),
                ),
            ):
                result = assessor.assess("recipe")
        (item,) = result.items
        assert item.unverified is None
        assert (
            f"FROM {IMAGE}@{tag.digest}"
            in (result.edits["adapters/eugr/x/Dockerfile"] or b"").decode()
        )
        manifest = result.edits.get("adapters/eugr/x/vendored-upstream.json")
        assert not manifest or "unverified" not in json.loads(manifest)["source"]

    def test_an_image_the_kit_declares_is_left_to_the_kit(self) -> None:
        manifest = {
            "kit": {
                "dependencies": {"image": {"datasource": "oci-image", "repo": IMAGE}}
            }
        }
        assert kit_consumers.kit_declares_image(manifest, IMAGE.upper())
        assert not kit_consumers.kit_declares_image(manifest, "docker.io/eugr/other")
        assert not kit_consumers.kit_declares_image({}, IMAGE)

    def test_the_guard_checks_only_claims_about_the_images_repository(self) -> None:
        fake = eugr_registry()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.prepare(root, fake.digest)
            changed = {"recipes/recipe.json"}
            registry = kit_upstream.Registry(fake)
            assert guard.check(root, changed, registry, lambda *_: True) == ([], [])
            dockerfile = root / "adapters/eugr/x/Dockerfile"
            dockerfile.write_text(dockerfile.read_text().replace(self.KIT, SOURCE))
            problems, _ = guard.check(root, changed, registry, lambda *_: True)
            assert len(problems) == 1
            assert "revision label" in problems[0]
            assert "source_reference" not in problems[0]


class SharedContextTests(unittest.TestCase):
    def test_single_and_dual_held_for_review_are_prepared_together(self) -> None:
        target = refresh_model.Target(
            "github", SOURCE, BUILT, "2026-10-13", None, None, "u"
        )
        parts = {}
        for name in ("x-dual", "x-single"):
            item = refresh_model.Item(
                "source", "github", SOURCE, OLD, target, unverified="m"
            )
            parts[name] = refresh_model.Assessment(
                name, items=[item], held=["not on GitHub"], edits={"a": b"1"}
            )
        combined = refresh_publish.combine_group(["x-dual", "x-single"], parts)
        assert not isinstance(combined, str), combined
        assert combined.for_review
        assert not combined.mechanical  # never armed
        assert combined.held == ["not on GitHub"]


class GuardTests(unittest.TestCase):
    def check(
        self,
        changed: set[str],
        fake: Any,
        served: bool | None = True,
        pinned: str = OLD,
        mark: str | None = None,
    ) -> tuple[list[str], list[str]]:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_recipe(root, SOURCE, fake.digest, pinned=pinned, mark=mark)
            return guard.check(
                root, changed, kit_upstream.Registry(fake), lambda *_: served
            )

    def test_an_unpublished_build_commit_is_accepted_only_when_marked(self) -> None:
        mark = f"commit {BUILT} not on github.com/{SOURCE}"
        changed = {"recipes/recipe.json"}
        problems, _ = self.check(changed, eugr_registry(), False, BUILT)
        assert "source.unverified" in problems[0]
        assert self.check(changed, eugr_registry(), False, BUILT, mark) == ([], [])
        problems, _ = self.check(changed, eugr_registry(), True, BUILT, mark)
        assert "remove source.unverified" in problems[0]  # stale mark
        problems, _ = self.check(changed, eugr_registry(), False, BUILT, "unverified")
        assert "must read" in problems[0]
        problems, notes = self.check(changed, eugr_registry(), None, BUILT)
        assert problems == []
        assert "could not tell" in notes[0]

    def test_an_unreadable_registry_is_a_note_not_a_failure(self) -> None:
        class BlobsDown(FakeRegistry):
            def __call__(self, url: str, _headers: dict[str, str]) -> Any:
                if "/blobs/" in url:
                    return 400, {}, b""
                return super().__call__(url, _headers)

        fake = BlobsDown({"org.opencontainers.image.version": "24.04"}, None)
        problems, notes = self.check({"recipes/recipe.json"}, fake)
        assert problems == []
        assert len(notes) == 1

    def test_the_vendored_check_skips_only_a_correctly_marked_pin(self) -> None:
        vendored = guard.vendored
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mark = f"commit {BUILT} not on github.com/{SOURCE}"
            write_recipe(root, SOURCE, pinned=BUILT, mark=mark)

            def unreadable(*_: Any) -> Any:
                raise RuntimeError("No commit found")

            adapter = root / "adapters/eugr/x"
            report = vendored.check_adapter(adapter, root, unreadable, lambda *_: False)
            assert report.problems == []
            assert "unverified" in report.note
            # GitHub serves the commit again: an unrelated change stays green, a change
            # to this adapter must drop the mark.
            unrelated = vendored.check_adapter(
                adapter, root, unreadable, lambda *_: True
            )
            assert unrelated.problems == []
            assert "remove source.unverified" in unrelated.note
            touched = vendored.check_adapter(
                adapter, root, unreadable, lambda *_: True, changed=True
            )
            assert "remove source.unverified" in touched.problems[0]
            manifest = adapter / "vendored-upstream.json"
            document = json.loads(manifest.read_text())
            document["source"]["unverified"] = "trust me"
            manifest.write_text(json.dumps(document))
            report = vendored.check_adapter(adapter, root, unreadable, lambda *_: False)
            assert "must read" in report.problems[0]

    def test_a_changed_recipe_must_claim_its_images_build_commit(self) -> None:
        problems, _ = self.check({"adapters/eugr/x/Dockerfile"}, eugr_registry())
        assert len(problems) == 1
        assert BUILT in problems[0]
        assert "revision label" in problems[0]
        assert "source_reference" in problems[0]
        assert self.check({"recipes/recipe.json"}, eugr_registry(OLD)) == ([], [])

    def test_a_refresh_states_the_commit_an_engine_image_records(self) -> None:
        engine, own = "engine/server", "creator/kit"

        def refresh(
            labelled: str, records: str, *, readable: bool = True
        ) -> tuple[list[str], str, list[str], list[str]]:
            """The problems, then the label a refresh of the recipe leaves and what the
            check then says."""
            fake = FakeRegistry(
                {
                    "org.opencontainers.image.source": f"https://github.com/{records}",
                    "org.opencontainers.image.revision": BUILT,
                },
                None,
            )
            if not readable:
                fake.objects.clear()
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                recipe = write_recipe(root, labelled, fake.digest)
                recipe["provenance"]["source_reference"] = (
                    f"https://github.com/{own}/tree/{OLD}"
                )
                document = json.dumps(recipe)
                (root / "recipes/recipe.json").write_text(document)
                (root / "policy/published-images.json").write_text('{"images": {}}')
                name = "recipes/recipe.json"
                before, _ = guard.check(root, {name}, kit_upstream.Registry(fake))
                with (
                    patch.object(kit_upstream, "fetch", fake),
                    patch.object(refresh_apply.media_url_cap, "add_steps"),
                ):
                    # A move of a Model edits the recipe and not its Dockerfile.
                    refresh_apply.apply_edits(root, {name: document.encode()})
                (dockerfile,) = (root / "adapters").rglob("Dockerfile")
                stated = kit_consumers.LABEL_REVISION.search(dockerfile.read_text())
                assert stated is not None
                after, notes = guard.check(root, {name}, kit_upstream.Registry(fake))
                return before, stated.group(1), after, notes

        before, stated, after, _ = refresh(engine, engine)
        assert BUILT in before[0]
        assert (stated, after) == (BUILT, [])
        # About the creator's files, or the image records another source: not its label.
        assert refresh(own, own) == ([], OLD, [], [])
        assert refresh(engine, "other/image") == ([], OLD, [], [])
        # An unreadable registry leaves the label, and the check only notes it.
        before, stated, after, notes = refresh(engine, engine, readable=False)
        assert (before, stated, after) == ([], OLD, [])
        assert notes

    def test_unchanged_recipes_are_not_checked_and_unreadable_images_are_noted(
        self,
    ) -> None:
        assert self.check({"README.md"}, eugr_registry()) == ([], [])
        problems, notes = self.check({"recipes/recipe.json"}, FakeRegistry({}, None))
        assert problems == []
        assert "cannot be checked" in notes[0]


if __name__ == "__main__":
    unittest.main()


PLAYBOOKS = "NVIDIA/dgx-spark-playbooks"


class PlaybookMoveTests(unittest.TestCase):
    """#1326-#1328: a playbook commit moved; the recipe uses none of its files."""

    def test_a_playbook_commit_move_with_a_semver_release_is_not_a_refresh(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            adapter = root / "adapters/nvidia/x"
            adapter.mkdir(parents=True)
            (adapter / "Dockerfile").write_text(
                f"FROM docker.io/lmsysorg/sglang@{PINNED}\n"
                'LABEL org.opencontainers.image.source="https://github.com/sgl-project/sglang"\n'
            )
            (root / "recipes").mkdir()
            reference = (
                f"https://github.com/{PLAYBOOKS}/blob/{OLD}/nvidia/llama-cpp/README.md"
            )
            (root / "recipes/recipe.json").write_text(
                json.dumps(
                    {
                        "identity": {"slug": "recipe"},
                        "provenance": {"source_reference": reference},
                        "release": {"version": "0.6.2", "released_at": "2026-10-08"},
                        "models": [],
                        "execution": {
                            "build": {"context": {"path": "adapters/nvidia/x"}}
                        },
                    }
                )
            )
            assessor = refresh_assessment.Assessor(
                refresh_catalog_view.Catalog.load(root),
                TaggedFacts({}),  # pyright: ignore[reportArgumentType]
                None,
                {"recipes": []},
            )
            newest = refresh_model.Target(
                "github", PLAYBOOKS, BUILT, "2026-10-12", None, None, "u"
            )
            assessor.target = lambda *_: newest  # pyright: ignore[reportAttributeAccessIssue]
            readme = refresh_model.Comparison(
                "ahead",
                [],
                [{"filename": "nvidia/playbook-llms/README.md", "status": "modified"}],
                False,
                "u",
            )

            def offline(*_: Any) -> Any:
                raise RuntimeError("no upstream tree is needed for a recipe using none")

            with (
                patch.object(refresh_items, "compare_commits", lambda *_: readme),
                patch.object(vendored_upstream, "fetch_tree", offline),
            ):
                result = assessor.assess("recipe")
        assert not result.drifted, result.reasons
        assert result.edits == {}  # no source_reference, date or 0.6.3 bump


class StaleRunTests(unittest.TestCase):
    """#1325/#1326: a run started before the rule changed kept preparing for an hour."""

    def test_a_refresh_whose_files_or_rules_changed_on_main_is_deferred(self) -> None:
        env = {
            "GIT_CONFIG_GLOBAL": os.devnull,
            "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_AUTHOR_NAME": "t",
            "GIT_AUTHOR_EMAIL": "t@example.test",
            "GIT_COMMITTER_NAME": "t",
            "GIT_COMMITTER_EMAIL": "t@example.test",
        }
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, env):
            root = Path(tmp)
            remote = root / "remote"
            work = root / "work"
            refresh.git("init", "-q", "--initial-branch=main", str(remote), cwd=root)
            (remote / "recipe.json").write_text("old pin\n")
            (remote / "tools").mkdir()
            (remote / "tools/recipes-cli").write_text("rules v1\n")
            refresh.git("add", "-A", cwd=remote)
            refresh.git("commit", "-qm", "Base", cwd=remote)
            refresh.git("clone", "-q", str(remote), str(work), cwd=root)
            started = refresh.git("rev-parse", "HEAD", cwd=work)
            assessment = refresh_model.Assessment(
                "recipe", edits={"recipe.json": b"new pin\n"}
            )
            calls: list[tuple[str, ...]] = []

            def github(*arguments: str, check: bool = True) -> str:
                calls.append(arguments)
                return "[]"

            for changed in ("tools/recipes-cli", "recipe.json"):
                (remote / changed).write_text(f"changed on main: {changed}\n")
                refresh.git("commit", "-qam", f"Change {changed}", cwd=remote)
                summary = refresh_publish.Summary(started=started)
                with patch.object(refresh_github, "gh", github):
                    assert (
                        refresh_publish.publish_mechanical(work, assessment, summary)
                        is None
                    )
                assert changed in summary.deferred[0]
                assert summary.prepared == 0
                refresh.git("reset", "-q", "--hard", f"{started}", cwd=remote)
            assert not [c for c in calls if c[:2] == ("pr", "create")]

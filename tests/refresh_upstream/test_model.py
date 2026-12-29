"""Refresh-upstream tests: model."""

from __future__ import annotations

import base64
import dataclasses
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any, ClassVar
from unittest.mock import patch

import pytest
from documents import json_document, shipped_recipes
from refresh_helpers import (
    NEW,
    OLD,
    NoReleases,
    classify,
    comparison,
    display_of,
    files,
    model_with,
)

from recipe_tooling import catalog_hf_model, vendored_upstream
from recipe_tooling.catalog_model import file_id
from recipe_tooling.kit_pins import write as kit_write
from recipe_tooling.refresh_upstream import assessment as refresh_assessment
from recipe_tooling.refresh_upstream import catalog_view as refresh_catalog_view
from recipe_tooling.refresh_upstream import classification as refresh_classification
from recipe_tooling.refresh_upstream import evidence as refresh_evidence
from recipe_tooling.refresh_upstream import http as refresh_http
from recipe_tooling.refresh_upstream import items as refresh_items
from recipe_tooling.refresh_upstream import model as refresh_model
from recipe_tooling.refresh_upstream import pinning as refresh_pinning
from recipe_tooling.refresh_upstream import render as refresh_render
from recipe_tooling.upstream_http import UpstreamBusy
from vonk_forge_contracts import ModelDisplay


class ModelTests(unittest.TestCase):
    def test_a_moved_model_sheds_the_retired_requires_token(self) -> None:
        old = model_with(("model.safetensors",))
        old["requires_token"] = False
        inventory = [
            {
                "path": "model.safetensors",
                "roles": old["files"][0]["roles"],
                "sha256": "d" * 64,
                "installed_bytes": 11,
            }
        ]
        moved = kit_write.moved_model(old, inventory, NEW)
        assert "requires_token" not in moved

    def test_same_paths_with_new_weight_digests_is_compatible(self) -> None:
        old = model_with(("model.safetensors", "README.md"))
        assert (
            refresh_classification.model_shape_problems(
                old, files("model.safetensors", "README.md", "NOTES.md")
            )
            == []
        )

    def test_changed_configuration_tokenizer_or_runtime_file_is_not(self) -> None:
        for path in ("config.json", "tokenizer.json", "dspark.py"):
            with self.subTest(path=path):
                old = model_with(("model.safetensors", path))
                assert refresh_classification.model_shape_problems(
                    old, files("model.safetensors", path)
                )

    def test_removed_and_new_weight_files_are_not(self) -> None:
        old = model_with(("model.safetensors", "config.json"))
        assert refresh_classification.model_shape_problems(
            old, files("model.safetensors")
        )
        assert refresh_classification.model_shape_problems(
            old, files("model.safetensors", "config.json", "model-2.safetensors")
        )

    def curated(self, old_paths, before, after, history=None):
        old = model_with(old_paths)
        item = refresh_model.Item(
            "model",
            "huggingface",
            "o/r",
            OLD,
            refresh_model.Target(
                "huggingface", "o/r", NEW, "2026-09-30", None, None, "u"
            ),
        )
        assessor = refresh_assessment.Assessor(
            refresh_catalog_view.Catalog(Path()),
            object(),  # pyright: ignore[reportArgumentType]
            None,
            {},
        )
        with patch.object(
            refresh_assessment.Assessor,
            "_inventory",
            return_value=files(*before),
            side_effect=history,
        ):
            kept = assessor._curated(old, item, files(*after))
        return old, kept

    def test_files_the_document_left_out_are_not_new(self) -> None:
        # #620: LTX-2.3's Model catalogues one checkpoint of eight; a README-only
        # revision is not "six new weights files".
        repository = ("a.safetensors", "b.safetensors", "README.md")
        old, kept = self.curated(("a.safetensors",), repository, repository)
        assert [f["path"] for f in kept] == ["a.safetensors"]
        assert refresh_classification.model_shape_problems(old, kept) == []

    def test_a_busy_history_read_is_not_judged_as_every_file_new(
        self,
    ) -> None:
        repository = ("a.safetensors", "b.safetensors")
        with pytest.raises(UpstreamBusy):
            self.curated(
                ("a.safetensors",),
                repository,
                repository,
                history=UpstreamBusy(),
            )

    def test_a_partial_document_does_not_take_an_added_sibling_checkpoint(
        self,
    ) -> None:
        # A Model of one checkpoint of two: a third weights file added upstream is a
        # sibling (an added NVFP4 .gguf), neither catalogued nor mounted.
        old, kept = self.curated(
            ("a.safetensors",),
            ("a.safetensors", "b.safetensors"),
            ("a.safetensors", "b.safetensors", "c.safetensors", "d.json"),
        )
        assert [f["path"] for f in kept] == ["a.safetensors", "d.json"]
        assert refresh_classification.model_shape_problems(old, kept) == [
            "new configuration file: `d.json`"
        ]

    def test_a_sibling_is_not_taken_when_a_configuration_file_goes_away(self) -> None:
        # Only the Model's own weights decide whether added weights are its re-export.
        _, kept = self.curated(
            ("a.safetensors", "config.json"),
            ("a.safetensors", "config.json"),
            ("a.safetensors", "b.safetensors"),
        )
        assert [f["path"] for f in kept] == ["a.safetensors"]

    def test_a_recipe_is_moved_only_by_files_it_mounts(self) -> None:
        # #530: the EXL3 recipe mounts config and two shards of the official
        # checkpoint; a new chat template and reference code concern other recipes.
        old = model_with(("config.json", "model.safetensors", "inference/model.py"))
        recipe = {
            "models": [
                {
                    "model": {"slug": old["identity"]["slug"]},
                    "files": [{"file_id": old["files"][0]["id"]}],
                }
            ]
        }
        assert refresh_classification.mounted_paths(recipe, old) == {"config.json"}
        new = files("config.json", "model.safetensors", "inference/model.py")
        for entry in new:
            entry["sha256"] = "c" * 64 if entry["path"] == "config.json" else "e" * 64
        new += files("chat_template.jinja")
        assert refresh_classification.mounted_unchanged(old, new, {"config.json"})
        new[0]["sha256"] = "f" * 64
        assert not refresh_classification.mounted_unchanged(old, new, {"config.json"})
        everything = [{"file_id": f["id"]} for f in old["files"]]
        recipe["models"][0]["files"] = everything
        assert refresh_classification.mounted_paths(recipe, old) is None

    def test_refreshed_model_renames_and_remaps_ids(self) -> None:
        old = model_with(("model.safetensors",))
        target = refresh_model.Target(
            "huggingface", "o/r", NEW, "2026-09-30", None, None, "u"
        )
        new = refresh_classification.refreshed_model(
            old, files("model.safetensors"), target
        )
        assert new["identity"]["slug"] == "demo-ffffffff"
        assert new["source"]["revision"] == NEW
        assert new["files"][0]["id"] == file_id("model.safetensors", "a" * 64)

    def test_refreshed_model_follows_the_source_between_split_and_whole(self) -> None:
        old = model_with(("model.safetensors",))
        target = refresh_model.Target(
            "huggingface", "o/r", NEW, "2026-09-30", None, None, "u"
        )
        split = files("model.safetensors")
        split[0]["installed_bytes"] = 20
        split[0]["parts"] = [
            {
                "path": f"model.safetensors.part0{i}",
                "sha256": "b" * 64,
                "size_bytes": 10,
            }
            for i in range(2)
        ]
        moved = refresh_classification.refreshed_model(old, split, target)
        assert len(moved["files"][0]["parts"]) == 2
        back = refresh_classification.refreshed_model(
            moved, files("model.safetensors"), target
        )
        assert "parts" not in back["files"][0]

    def test_a_kit_locked_model_never_moves_on_its_own_whatever_the_dockerfile_name(
        self,
    ) -> None:
        # The kit locks the Model's revision; a newer Hugging Face revision is the kit's
        # to adopt, also when the adapter builds from a named Dockerfile.
        for name in ("Dockerfile", "Dockerfile.profile"):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                adapter = root / "adapters/x"
                adapter.mkdir(parents=True)
                (adapter / name).write_text("FROM scratch\n")
                (adapter / "vendored-upstream.json").write_text(
                    json.dumps(
                        {
                            "kit": {
                                "dependencies": {
                                    "model": {
                                        "binds": "target",
                                        "datasource": "hf-revision",
                                        "file": "config.sh",
                                        "pattern": "^_rev=(?P<version>[0-9a-f]{40})$",
                                        "repo": "example/model",
                                    }
                                }
                            }
                        }
                    )
                )
                model = model_with(("model.safetensors",))
                model["source"] = {
                    "repository": "https://huggingface.co/example/model",
                    "revision": OLD,
                }
                slug = model["identity"]["slug"]
                recipe = {
                    "identity": {"slug": "recipe"},
                    "models": [{"id": "target", "model": {"slug": slug}}],
                    "execution": {
                        "build": {
                            "context": {"path": "adapters/x"},
                            "dockerfile": f"adapters/x/{name}",
                        }
                    },
                }
                catalog = refresh_catalog_view.Catalog(
                    root, recipes={"recipe": recipe}, models={slug: model}
                )
                target = refresh_model.Target(
                    "huggingface", "example/model", NEW, "2026-12-08", None, None, "u"
                )

                result = refresh_items.collect_items(
                    catalog,
                    "recipe",
                    object(),  # pyright: ignore[reportArgumentType]
                    lambda _provider, _repo, found=target: found,
                )

                assert not result.items
                assert not result.drifted

    def test_gated_model_with_a_newer_revision_follows_it_like_any_other(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            model = model_with(("model.safetensors",))
            model["identity"]["slug"] = "gated-model"
            model["source"] = {
                "repository": "https://huggingface.co/example/model",
                "revision": OLD,
            }
            model["requires_token"] = False
            recipe = {
                "identity": {"slug": "recipe"},
                "models": [{"model": {"slug": "gated-model"}}],
                "execution": {"build": {"context": {"path": "missing-context"}}},
            }
            catalog = refresh_catalog_view.Catalog(
                Path(temporary),
                recipes={"recipe": recipe},
                models={"gated-model": model},
            )
            target = refresh_model.Target(
                "huggingface",
                "example/model",
                NEW,
                "2026-09-30",
                None,
                None,
                "https://huggingface.co/example/model/tree/" + NEW,
                access_status="gated",
            )

            result = refresh_items.collect_items(
                catalog,
                "recipe",
                object(),  # pyright: ignore[reportArgumentType]
                lambda _provider, _repo: target,
            )

            assert not result.reasons
            assert [item.target.sha for item in result.items] == [NEW]

    def test_restricted_token_required_or_unspecified_model_is_evidence(self) -> None:
        for requires_token in (True, None):
            with (
                self.subTest(requires_token=requires_token),
                tempfile.TemporaryDirectory() as temporary,
            ):
                model = model_with(("model.safetensors",))
                model["identity"]["slug"] = "restricted-model"
                model["source"] = {
                    "repository": "https://huggingface.co/example/model",
                    "revision": OLD,
                }
                if requires_token is not None:
                    model["requires_token"] = requires_token
                else:
                    model.pop("requires_token", None)
                recipe = {
                    "identity": {"slug": "recipe"},
                    "models": [{"model": {"slug": "restricted-model"}}],
                    "execution": {"build": {"context": {"path": "missing-context"}}},
                }
                catalog = refresh_catalog_view.Catalog(
                    Path(temporary),
                    recipes={"recipe": recipe},
                    models={"restricted-model": model},
                )

                def restricted(_provider: str, _repo: str):
                    raise refresh_http.AccessRestricted("anonymous metadata denied")

                def missing(_provider: str, _repo: str):
                    raise refresh_http.NotFound("gone")

                for resolver in (restricted, missing):
                    result = refresh_items.collect_items(
                        catalog,
                        "recipe",
                        object(),  # pyright: ignore[reportArgumentType]
                        resolver,
                    )
                    assert not result.items
                    assert not result.reasons
                    assert not result.drifted
                    assert not result.unreachable
                    assert len(result.evidence) == 1

    def test_private_or_disabled_model_is_a_review_reason(self) -> None:
        for status in ("private", "disabled"):
            with (
                self.subTest(status=status),
                tempfile.TemporaryDirectory() as temporary,
            ):
                model = model_with(("model.safetensors",))
                model["identity"]["slug"] = "closed-model"
                model["source"] = {
                    "repository": "https://huggingface.co/example/model",
                    "revision": OLD,
                }
                recipe = {
                    "identity": {"slug": "recipe"},
                    "models": [{"model": {"slug": "closed-model"}}],
                    "execution": {"build": {"context": {"path": "missing-context"}}},
                }
                catalog = refresh_catalog_view.Catalog(
                    Path(temporary),
                    recipes={"recipe": recipe},
                    models={"closed-model": model},
                )
                target = refresh_model.Target(
                    "huggingface",
                    "example/model",
                    OLD,
                    "2026-09-30",
                    None,
                    None,
                    "https://huggingface.co/example/model/tree/" + OLD,
                    access_status=status,
                )

                result = refresh_items.collect_items(
                    catalog,
                    "recipe",
                    object(),  # pyright: ignore[reportArgumentType]
                    lambda _provider, _repo, found=target: found,
                )

                assert len(result.reasons) == 1
                assert status in result.reasons[0]
                assert not result.items

    def test_unknown_anonymous_access_status_is_evidence(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            model = model_with(("model.safetensors",))
            model["identity"]["slug"] = "unknown-access-model"
            model["source"] = {
                "repository": "https://huggingface.co/example/model",
                "revision": OLD,
            }
            model["requires_token"] = False
            recipe = {
                "identity": {"slug": "recipe"},
                "models": [{"model": {"slug": "unknown-access-model"}}],
                "execution": {"build": {"context": {"path": "missing-context"}}},
            }
            catalog = refresh_catalog_view.Catalog(
                Path(temporary),
                recipes={"recipe": recipe},
                models={"unknown-access-model": model},
            )
            target = refresh_model.Target(
                "huggingface",
                "example/model",
                OLD,
                "2026-09-30",
                None,
                None,
                "https://huggingface.co/example/model/tree/" + OLD,
                access_status="unknown",
            )

            result = refresh_items.collect_items(
                catalog,
                "recipe",
                object(),  # pyright: ignore[reportArgumentType]
                lambda _provider, _repo: target,
            )

            assert not result.items
            assert not result.reasons
            assert not result.drifted
            assert not result.unreachable
            assert len(result.evidence) == 1

    def test_huggingface_resolver_records_explicit_access_status(self) -> None:
        class FakeHttp:
            def json(self, _url, _provider, *, anonymous=False):
                self.anonymous = anonymous
                return {"sha": OLD, "gated": "auto", "private": False}

        http = FakeHttp()
        target = refresh_pinning.huggingface_api(http, "example/model")  # pyright: ignore[reportArgumentType]
        assert target.access_status == "gated"
        assert http.anonymous


class ModelScopeTests(unittest.TestCase):
    def old_model(self, paths: tuple[str, ...]):
        document = model_with(paths)
        for entry in document["files"]:  # ids as older catalogs wrote them
            entry["id"] = f"{entry['path'].split('.')[0].lower()}-{'c' * 12}"
        return document

    def test_old_format_ids_do_not_block(self) -> None:
        # #476: only README.md changed; every id predates the path-digest suffix.
        old = self.old_model(
            (".gitattributes", "README.md", "config.json", "model.safetensors")
        )
        new = files(".gitattributes", "config.json", "model.safetensors", "README.md")
        for entry in new:
            entry["sha256"] = "c" * 64 if entry["path"] != "README.md" else "d" * 64
        assert refresh_classification.model_shape_problems(old, new) == []

    def test_same_fixture_with_config_digest_change_needs_review(self) -> None:
        old = self.old_model(("README.md", "config.json", "model.safetensors"))
        new = files("README.md", "config.json", "model.safetensors")
        for entry in new:
            entry["sha256"] = "d" * 64 if entry["path"] == "config.json" else "c" * 64
        problems = refresh_classification.model_shape_problems(old, new)
        assert len(problems) == 1
        assert "config.json" in problems[0]

    def test_removed_licence_and_readme_are_informational(self) -> None:
        old = self.old_model(("LICENSE", "README.md", "model.safetensors"))
        new = files("model.safetensors")
        for entry in new:
            entry["sha256"] = "c" * 64
        assert refresh_classification.model_shape_problems(old, new) == []
        target = refresh_model.Target(
            "huggingface", "o/r", NEW, "2026-09-30", None, None, "u"
        )
        refreshed = refresh_classification.refreshed_model(old, new, target)
        assert [f["path"] for f in refreshed["files"]] == ["model.safetensors"]
        item = refresh_model.Item("model", "huggingface", "o/r", OLD, target)
        assert "never gate" in refresh_evidence.model_evidence(item, old, new)

    def test_restructured_repository_needs_review(self) -> None:
        # #473: turboderp moved its files; config.json and shards are gone, new weights.
        old = self.old_model(
            ("config.json", "model-00001-of-00002.safetensors", "tokenizer.json")
        )
        new = files("cal_trace.safetensors", "measurement.json")
        joined = " ".join(refresh_classification.model_shape_problems(old, new))
        assert "config.json" in joined
        assert "model-00001-of-00002.safetensors" in joined
        assert "new weights file" in joined

    def test_tensorfold_whole_repo_adapter_keeps_judging_every_file(self) -> None:
        cmp = comparison(files=("src/tensorfold/cuda/server.py", "pyproject.toml"))
        reasons = classify(cmp)  # used_changes=None: the adapter uses the whole repo
        assert "server.py" in " ".join(reasons)

    def test_file_id_matches_a_fresh_catalog(self) -> None:
        tree = [
            {
                "type": "file",
                "path": "sub/model-1.safetensors",
                "size": 5,
                "lfs": {"oid": "e" * 64},
            }
        ]
        (entry,) = catalog_hf_model.inventory("o/r", NEW, tree)  # pyright: ignore[reportArgumentType]
        assert entry["id"] == file_id(entry["path"], "e" * 64)


class ModelReExportTests(unittest.TestCase):
    """A re-export of the same Model repository is its newest revision (#566)."""

    def shards(self, count: int) -> tuple[str, ...]:
        return tuple(
            f"model-{i:05d}-of-{count:05d}.safetensors" for i in range(1, count + 1)
        )

    def move(
        self,
        mounted: tuple[str, ...] | None,
        *,
        old_paths: tuple[str, ...] | None = None,
        new_inventory: list[dict[str, Any]] | None = None,
        kit_pin: bool = False,
        left_out: tuple[str, ...] = (),
        catalogued: dict[str, Any] | None = None,
    ):
        old = model_with(
            old_paths or ("config.json", "tokenizer.json", *self.shards(36))
        )
        old["source"]["repository"] = "https://huggingface.co/o/r"
        new = files("config.json", "HYBRID.json", *self.shards(41), sha="e" * 64)
        new += files("tokenizer.json")
        if new_inventory is not None:
            new = new_inventory
        selected = [f for f in old["files"] if mounted is None or f["path"] in mounted]
        mount = {"target": "/models"}
        recipe = {
            "identity": {"slug": "recipe"},
            "models": [
                {
                    "id": "primary",
                    "model": {"slug": old["identity"]["slug"], "content_sha256": "x"},
                    "files": [
                        {
                            "id": "primary-" + f["id"][:40],
                            "file_id": f["id"],
                            "mount": mount,
                            "roles": ["entrypoint"],
                        }
                        for f in selected
                    ],
                }
            ],
            "topology": {
                "roles": [{"resources": {"disk": {"artifact_bytes": 1_000_000}}}]
            },
        }
        root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, root, ignore_errors=True)
        (root / "display/models").mkdir(parents=True)
        (root / "display/models" / f"{old['identity']['slug']}.json").write_text(
            json.dumps(display_of(old["identity"]))
        )
        catalog = refresh_catalog_view.Catalog(
            root,
            recipes={"recipe": recipe},
            models={
                old["identity"]["slug"]: old,
                **({catalogued["identity"]["slug"]: catalogued} if catalogued else {}),
            },
        )
        assessor = refresh_assessment.Assessor(catalog, object(), None, {})  # pyright: ignore[reportArgumentType]
        self.assessor = assessor
        item = refresh_model.Item(
            "model",
            "huggingface",
            "o/r",
            OLD,
            refresh_model.Target(
                "huggingface", "o/r", NEW, "2026-10-06", None, None, "u"
            ),
            old["identity"]["slug"],
        )
        if kit_pin:
            item.kit_pin = object()
        inventories = {
            OLD: files(*(f["path"] for f in old["files"]), *left_out),
            NEW: new,
        }
        result = refresh_model.Assessment("recipe", items=[item])
        new_recipe = json.loads(json.dumps(recipe))
        edits: dict[str, bytes | None] = {}
        with patch.object(
            refresh_assessment.Assessor,
            "_inventory",
            side_effect=lambda _repo, revision: inventories[revision],
        ):
            assessor._model(item, recipe, new_recipe, result, edits)
        return result, new_recipe, edits

    def test_resharded_re_export_moves_a_recipe_mounting_everything(self) -> None:
        result, new_recipe, edits = self.move(None)
        assert result.reasons == []
        assert not result.items[0].noop
        written = edits[f"models/demo-{NEW[:8]}.json"]
        assert written is not None
        moved = json_document(written)
        paths = {f["path"] for f in moved["files"]}
        assert "HYBRID.json" in paths
        assert "model-00041-of-00041.safetensors" in paths
        assert "model-00036-of-00036.safetensors" not in paths
        mounted = {s["file_id"] for s in new_recipe["models"][0]["files"]}
        assert mounted == {f["id"] for f in moved["files"]}
        # the added HYBRID.json is not last in the Model: the refreshed list follows the
        # Model's order, so the written recipe keeps it as a rule
        written_recipe = json_document(self.assessor.written_recipe(new_recipe, edits))
        assert "file_selection" in written_recipe["models"][0]

    def test_a_sibling_checkpoint_beside_identical_files_is_not_a_move(self) -> None:
        # #2749: Comfy-Org/Wan_2.2_ComfyUI_Repackaged; the Model catalogues the fp8
        # text encoder and leaves out the fp16 one the repository already had. The
        # repository gained another text encoder; every catalogued file is the same
        # bytes.
        old_paths = (
            "split_files/diffusion_models/a.safetensors",
            "split_files/text_encoders/te_fp8.safetensors",
            "split_files/vae/v.safetensors",
        )
        left_out = ("split_files/text_encoders/umt5_xxl_fp16.safetensors",)
        new = files(*old_paths, sha="c" * 64)
        new += files(*left_out, "split_files/text_encoders/te_int8.safetensors")
        new += files("README_strata.md", sha="e" * 64)
        result, _, edits = self.move(
            None, old_paths=old_paths, new_inventory=new, left_out=left_out
        )
        assert result.reasons == []
        assert result.items[0].noop
        assert not edits

        # A kit-declared revision keeps the kit's strict shape rule: a review.
        result, _, edits = self.move(
            None,
            old_paths=old_paths,
            new_inventory=new,
            kit_pin=True,
            left_out=left_out,
        )
        assert "new weights file" in " ".join(result.reasons)
        assert not result.items[0].noop
        assert not edits

    def test_a_partial_model_moves_its_changed_file_without_the_sibling(
        self,
    ) -> None:
        # Qwen3.8-27B GGUF (#2454): the Model catalogues the Q4_K_M quant of several;
        # upstream regenerated it and added an NVFP4 sibling. The move follows the
        # changed file only: same mounts, the envelope shifts by its size change.
        old_paths = ("Qwen-Q4_K_M.gguf", "mmproj-Qwen-Q8_0.gguf")
        left_out = ("Qwen-Q8_0.gguf",)
        changed = files("Qwen-Q4_K_M.gguf", sha="d" * 64)
        changed[0]["installed_bytes"] = 7
        new = [
            *changed,
            *files("mmproj-Qwen-Q8_0.gguf", sha="c" * 64),
            *files(*left_out, "Qwen-NVFP4.gguf", sha="e" * 64),
        ]
        result, new_recipe, edits = self.move(
            None, old_paths=old_paths, new_inventory=new, left_out=left_out
        )
        assert result.reasons == []
        assert not result.items[0].noop
        written = edits[f"models/demo-{NEW[:8]}.json"]
        assert written is not None
        moved = json_document(written)
        assert [f["path"] for f in moved["files"]] == sorted(old_paths)
        mounted = {s["file_id"] for s in new_recipe["models"][0]["files"]}
        assert mounted == {f["id"] for f in moved["files"]}
        disk = new_recipe["topology"]["roles"][0]["resources"]["disk"]
        assert disk["artifact_bytes"] == 1_000_000 - 3

    def test_a_single_checkpoint_repository_does_not_take_a_second_quant(
        self,
    ) -> None:
        # The Model catalogues the whole repository, one quant; upstream adds another.
        old_paths = ("Qwen-Q4_K_M.gguf",)
        new = files(*old_paths, sha="c" * 64) + files("Qwen-NVFP4.gguf")
        result, _, edits = self.move(None, old_paths=old_paths, new_inventory=new)
        assert result.reasons == []
        assert result.items[0].noop
        assert not edits

    def test_a_re_shard_of_a_partial_models_checkpoint_still_moves(self) -> None:
        # The Model leaves out original/consolidated.pth; its 36 shards became 41.
        # A catalogued shard is gone, so the added shards are the checkpoint itself.
        result, new_recipe, edits = self.move(
            None, left_out=("original/consolidated.pth",)
        )
        assert result.reasons == []
        assert not result.items[0].noop
        written = edits[f"models/demo-{NEW[:8]}.json"]
        assert written is not None
        moved = json_document(written)
        paths = {f["path"] for f in moved["files"]}
        assert "model-00041-of-00041.safetensors" in paths
        assert "original/consolidated.pth" not in paths
        assert len(new_recipe["models"][0]["files"]) == len(moved["files"]) == 44

    def test_a_catalogued_target_with_a_sibling_is_not_a_move(self) -> None:
        # The newest revision is already catalogued by a document that holds the
        # sibling too: the same curation leaves it out, so nothing moves.
        old_paths = ("a.safetensors",)
        left_out = ("b.safetensors",)
        new = files(*left_out, "c.safetensors", sha="e" * 64)
        new += files(*old_paths, sha="c" * 64)
        fresh = model_with(("a.safetensors", "c.safetensors"))
        fresh["identity"]["slug"] = "other-" + NEW[:8]
        fresh["source"] = {"repository": "https://huggingface.co/o/r", "revision": NEW}
        for entry in fresh["files"]:
            entry["sha256"] = "c" * 64 if entry["path"] == "a.safetensors" else "e" * 64
        result, _, edits = self.move(
            None,
            old_paths=old_paths,
            new_inventory=new,
            left_out=left_out,
            catalogued=fresh,
        )
        assert result.reasons == []
        assert result.items[0].noop
        assert not edits

    def at_new(self, slug: str, *paths: str) -> dict[str, Any]:
        """A Model already catalogued at the newest revision, with changed bytes."""
        document = model_with(paths)
        document["identity"]["slug"] = slug
        document["source"] = {
            "repository": "https://huggingface.co/o/r",
            "revision": NEW,
        }
        for entry in document["files"]:
            entry["sha256"] = "e" * 64
            entry["id"] = file_id(entry["path"], "e" * 64)
        return document

    def quant_moves(self, *new_paths: str, catalogued: dict[str, Any] | None = None):
        """A Model of the Q4 quant only, in a repository whose files all changed."""
        return self.move(
            None,
            old_paths=("Q4.gguf",),
            left_out=("Q8.gguf",),
            new_inventory=files(*new_paths, sha="e" * 64),
            catalogued=catalogued,
        )

    def test_a_recipe_never_moves_to_another_quants_model(self) -> None:
        own = f"demo-{NEW[:8]}"
        for catalogued, written in (
            (self.at_new("another-quant", "Q8.gguf"), True),
            (self.at_new(own, "Q4.gguf"), False),
            (self.at_new("renamed", "Q4.gguf"), False),
        ):
            slug = catalogued["identity"]["slug"]
            with self.subTest(catalogued=slug):
                result, new_recipe, edits = self.quant_moves(
                    "Q4.gguf", "Q8.gguf", catalogued=catalogued
                )
                assert result.reasons == []
                bound = new_recipe["models"][0]["model"]["slug"]
                assert bound == (own if written else slug)
                assert (f"models/{own}.json" in edits) == written

    def test_a_review_of_a_model_is_about_its_files_not_the_revision(self) -> None:
        def finding(head: str, readme: str, weights: str) -> str:
            new = files("Q4-v2.gguf", "Q8.gguf", sha=weights * 64)
            result, _, _ = self.move(
                None,
                old_paths=("Q4.gguf",),
                left_out=("Q8.gguf",),
                new_inventory=[*new, *files("README.md", sha=readme * 64)],
            )
            assert result.reasons
            (item,) = result.items
            item.target = dataclasses.replace(item.target, sha=head)
            return refresh_render.finding(result)

        first = finding("a" * 40, "a", "e")
        assert finding("b" * 40, "b", "e") == first
        assert finding("b" * 40, "a", "f") != first

    def test_a_partial_model_whose_own_revision_is_gone_is_a_review(self) -> None:
        new = files("Q4.gguf", "Q8.gguf", "Q2.gguf", sha="e" * 64)
        moved, _, _ = self.move(
            None, old_paths=("Q4.gguf",), left_out=("Q8.gguf",), new_inventory=new
        )

        def inventory(_repo: str, revision: str):
            if revision == OLD:
                raise RuntimeError("HTTP 404")
            return new

        (item,) = moved.items
        item.judged = None
        with (
            patch.object(self.assessor, "_inventory", inventory),
            patch(
                "recipe_tooling.refresh_upstream.items.collect_items",
                return_value=refresh_model.Assessment("recipe", items=moved.items),
            ),
        ):
            result = self.assessor.assess("recipe")
        assert result.reasons
        assert not result.edits
        # Keyed on the files at the head, so a README commit does not reopen it.
        assert item.judged == {f["path"]: f["sha256"] for f in new}

    def test_a_model_name_taken_by_other_files_is_a_review(self) -> None:
        result, _, edits = self.quant_moves(
            "Q4.gguf", "Q8.gguf", catalogued=self.at_new(f"demo-{NEW[:8]}", "Q8.gguf")
        )
        assert len(result.reasons) == 1
        assert not edits

    def test_a_renamed_quant_beside_others_is_a_review(self) -> None:
        # Either added file could be the old Q4: nothing proves which one.
        result, _, edits = self.quant_moves("Q4-v2.gguf", "Q8.gguf", "NVFP4.gguf")
        assert len(result.reasons) == 1
        assert not edits

    def test_an_added_chat_template_still_moves_a_recipe_mounting_everything(
        self,
    ) -> None:
        old_paths = ("config.json", "model-00001-of-00001.safetensors")
        new = files(*old_paths, sha="c" * 64) + files("chat_template.jinja")
        result, _, edits = self.move(None, old_paths=old_paths, new_inventory=new)
        assert result.reasons == []
        assert not result.items[0].noop
        assert edits

    def test_the_models_display_moves_with_it(self) -> None:
        _, _, edits = self.move(None)
        # The Model's display moves with it: same text, the new Model's identity.
        written_displays = dict(edits)
        shown = written_displays.pop(f"display/models/demo-{NEW[:8]}.json")
        assert shown is not None
        moved_display = ModelDisplay.model_validate_json(shown)
        assert moved_display.identity.slug == f"demo-{NEW[:8]}"
        assert moved_display.description == "A demo model."
        assert written_displays[f"display/models/demo-{OLD[:8]}.json"] is None

    def test_a_named_mounted_file_gone_stays_a_review_naming_it(self) -> None:
        result, _, edits = self.move(
            ("config.json", "model-00036-of-00036.safetensors")
        )
        assert (
            "file this recipe mounts is gone upstream: "
            "`model-00036-of-00036.safetensors`" in result.reasons[0]
        )
        assert not edits

    def test_a_kit_declared_revision_keeps_its_file_set(self) -> None:
        old = model_with(("config.json", *self.shards(2)))
        new = files("config.json", *self.shards(3))
        assert refresh_classification.model_problems(old, new, None, declared=True)
        assert (
            refresh_classification.model_problems(old, new, None, declared=False) == []
        )


class KitScopeTests(unittest.TestCase):
    """A kit is the subdirectory the adapter cites or the files it vendors, not a monorepo."""

    def assess(
        self,
        files: tuple[str, ...],
        *,
        notice: str = "",
        dockerfile: str = "",
        kit: dict[str, Any] | None = None,
        archived: bool = False,
        commits: dict[str, dict[str, str]] | None = None,
        head: str = NEW,
        trees: dict[str, dict[str, str]] | None = None,
        vendored: tuple[str, ...] = (),
        adapter_sources: dict[str, Any] | None = None,
        blobs: dict[str, bytes] | None = None,
    ):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        adapter = root / "adapters/x"
        adapter.mkdir(parents=True)
        if adapter_sources is not None:
            (root / "adapter-sources.json").write_text(json.dumps(adapter_sources))
            (root / ".gitignore").write_text("")
        for name in vendored:  # the adapter's own copies, e.g. a trimmed archive
            (adapter / name).parent.mkdir(parents=True, exist_ok=True)
            (adapter / name).write_bytes(b"trimmed")
        (adapter / "Dockerfile").write_text("FROM scratch\n" + dockerfile)
        (adapter / "NOTICE").write_text(notice)
        if kit is not None:
            # the real shape: the adapter pins the kit repository itself
            (adapter / "vendored-upstream.json").write_text(
                json.dumps(
                    {
                        "kit": kit,
                        "source": {"repo": "example/recipes", "commit": OLD},
                        "ours": ["NOTICE"],
                    }
                )
            )
        recipe = {
            "identity": {"slug": "recipe"},
            "provenance": {
                "attribution": ["Example"],
                "source_reference": f"https://github.com/example/recipes/tree/{OLD}",
            },
            "release": {"version": "1.0.0", "released_at": "2026-01-01"},
            "models": [],
            "execution": {"build": {"context": {"path": "adapters/x"}}},
            "runtime": {},
        }
        catalog = refresh_catalog_view.Catalog(root, recipes={"recipe": recipe})
        listings = trees or {}  # tree or commit sha -> entry name -> sha

        def github(path: str) -> dict[str, Any]:
            sha = path.rsplit("/", 1)[-1]
            if "/git/blobs/" in path:
                return {"content": base64.b64encode((blobs or {})[sha]).decode()}
            if sha not in listings:
                raise refresh_http.NotFound(path)
            return {
                "tree": [
                    {"path": n, "sha": s, "type": "tree" if s in listings else "blob"}
                    for n, s in listings[sha].items()
                ]
            }

        # kit_source is never asked: see the patch below
        http = SimpleNamespace(
            kit_source=object(),
            github=github,
            repo_facts=NoReleases().repo_facts,
        )
        assessor = refresh_assessment.Assessor(catalog, http, None, {})  # pyright: ignore[reportArgumentType]
        assessor.target = lambda _provider, _repo: refresh_model.Target(  # pyright: ignore[reportAttributeAccessIssue]
            "github",
            "example/recipes",
            head,
            "2026-10-13",
            None,
            None,
            "u",
            archived=archived,
        )
        with (
            patch(
                "recipe_tooling.refresh_upstream.items.compare_commits",
                return_value=comparison(files=files, truncated=commits is not None),
            ),
            # the kit's own dependencies are not under test here
            patch("recipe_tooling.refresh_upstream.items.check_kit_dependencies"),
            patch.object(
                refresh_assessment.refresh_classification,
                "archive_digest",
                return_value=("b" * 64, 10),
            ),
            patch.object(
                refresh_assessment.vendored,
                "fetch_tree",
                # ``commits``: path -> blob of each; GitHub's list of the changes is cut
                side_effect=lambda _repo, commit: refresh_assessment.vendored.Tree(
                    (commits or {}).get(commit, {}), True
                ),
            ),
        ):
            return assessor.assess("recipe")

    def cite(self, subdirectory: str = "") -> str:
        return f"Profiles from https://github.com/example/recipes/tree/{OLD}{subdirectory}\n"

    def test_a_kit_website_change_is_not_a_refresh(self) -> None:
        for path in (
            "site/love.json",
            "website/config.json",
            "web/config.json",
            "www/config.json",
            "public/config.json",
        ):
            with self.subTest(path=path):
                result = self.assess(
                    (path,),
                    dockerfile="RUN git clone https://github.com/example/recipes /opt/r\n",
                )
                assert not result.drifted, result.reasons

    def test_a_lock_that_moved_only_its_watch_list_is_not_a_refresh(self) -> None:
        def lock(revision: str, watched: str) -> bytes:
            return json.dumps(
                {"sources": {"a": revision}, "references": {"b": watched}}
            ).encode()

        def assess(new: bytes, path: str = "upstreams.lock.json"):
            old = lock("1", "1")
            shas = [vendored_upstream.git_blob_sha(body) for body in (old, new)]
            if "/" in path:
                parent, name = path.split("/", 1)
                old_tree, new_tree = "kit-old-tree", "kit-new-tree"
                trees = {
                    OLD: {parent: old_tree},
                    NEW: {parent: new_tree},
                    old_tree: {name: shas[0]},
                    new_tree: {name: shas[1]},
                }
            else:
                trees = {
                    OLD: {path: shas[0]},
                    NEW: {path: shas[1]},
                }
            return self.assess(
                (path,),
                dockerfile="RUN git clone https://github.com/example/recipes /opt/r\n",
                trees=trees,
                blobs=dict(zip(shas, (old, new), strict=True)),
            )

        for path in ("upstreams.lock.json", "kit/upstreams.lock.json"):
            with self.subTest(path=path):
                watched = assess(lock("1", "2"), path)
                assert not watched.drifted, watched.reasons
                built = assess(lock("2", "2"), path)
                assert f"`{path}`" in " ".join(built.reasons)
                mixed = assess(lock("2", "3"), path)
                assert f"`{path}`" in " ".join(mixed.reasons)

    def test_a_citation_scopes_the_kit_to_its_subdirectory(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "NOTICE").write_text(self.cite("/models/vllm-sr"))
            assert refresh_catalog_view.kit_citation_scope(
                Path(tmp), "example/recipes"
            ) == ("models/vllm-sr",)
            (Path(tmp) / "NOTICE").write_text(self.cite())
            assert (
                refresh_catalog_view.kit_citation_scope(Path(tmp), "example/recipes")
                == ()
            )
            (Path(tmp) / "NOTICE").write_text("nothing\n")
            assert (
                refresh_catalog_view.kit_citation_scope(Path(tmp), "example/recipes")
                is None
            )

    def test_changes_outside_the_cited_subdirectory_are_not_a_refresh(self) -> None:
        result = self.assess(
            ("models/other/serve.yaml", "recipes/x.json"),
            notice=self.cite("/models/vllm-sr"),
        )
        assert not result.drifted, result.reasons

    def test_a_cut_file_list_is_judged_by_the_two_trees(self) -> None:
        def assess(old: dict[str, str], new: dict[str, str]):
            return self.assess(
                ("models/other/serve.yaml",),
                notice=self.cite("/models/vllm-sr"),
                commits={
                    OLD: {f"models/vllm-sr/{name}": blob for name, blob in old.items()},
                    NEW: {f"models/vllm-sr/{name}": blob for name, blob in new.items()},
                },
            )

        for name in ("README.md", "docs/card.png"):
            assert not assess({name: "a"}, {name: "b"}).drifted
        for name in ("recipe.toml", "compose.yaml", "CHANGELOG.yaml"):
            for new in ({name: "b"}, {}):
                result = assess({name: "a"}, new)
                assert result.reasons
                assert f"`models/vllm-sr/{name}`" in " ".join(result.reasons)

    def test_a_cut_list_that_cannot_be_completed_needs_review(self) -> None:
        # A tree listing holds no submodule commit, so a moved one would be missed.
        modules = {".gitmodules": "a"}
        result = self.assess(
            (), notice=self.cite(), commits={OLD: modules, NEW: modules}
        )
        assert result.reasons

    def test_a_new_head_with_the_same_judged_files_keeps_the_finding(self) -> None:
        def finding(head: str, compose: str) -> str:
            result = self.assess(
                (),
                dockerfile="RUN git clone https://github.com/example/recipes /opt/r\n",
                kit={"whole": False, "dependencies": {}},
                commits={
                    OLD: {"compose.yaml": "a"},
                    head: {"compose.yaml": compose, "README.md": head},
                },
                head=head,
            )
            assert result.reasons
            return refresh_render.finding(result)

        assert finding("b" * 40, "b") == finding("c" * 40, "b")
        assert finding("b" * 40, "b") != finding("c" * 40, "c")

    def test_a_copied_file_below_the_cited_directory_is_judged(self) -> None:
        # By its name nothing runs it, but the adapter ships a copy.
        def assess(*copies: str):
            return self.assess(
                ("models/vllm-sr/tests/probe.py", "models/vllm-sr/NOTICE"),
                notice=self.cite("/models/vllm-sr"),
                vendored=copies,
            )

        assert not assess().drifted
        assert assess("tests/probe.py").reasons

    def test_changes_inside_the_cited_subdirectory_need_review(self) -> None:
        result = self.assess(
            ("models/other/serve.yaml", "models/vllm-sr/serve.yaml"),
            notice=self.cite("/models/vllm-sr"),
        )
        assert not result.mechanical
        reasons = " ".join(result.reasons)
        assert "models/vllm-sr/serve.yaml" in reasons
        assert "models/other" not in reasons

    def test_a_declared_kit_judges_its_cited_directory_and_nothing_outside(
        self,
    ) -> None:
        notice = self.cite("/models/vllm-sr")
        for whole in (True, False):
            kit = {"whole": whole, "dependencies": {}}
            outside = self.assess(
                ("models/other/serve.yaml", "recipes/x.json"), notice=notice, kit=kit
            )
            assert not outside.drifted, (whole, outside.reasons)
            inside = self.assess(
                ("models/other/serve.yaml", "models/vllm-sr/.env.example"),
                notice=notice,
                kit=kit,
            )
            reasons = " ".join(inside.reasons)
            assert "models/vllm-sr/.env.example" in reasons, (whole, reasons)
            assert "models/other" not in reasons

    def test_an_archived_kit_is_reviewed_only_for_changes_the_recipe_uses(self) -> None:
        notice = self.cite("/models/vllm-sr")
        kit = {"whole": True, "dependencies": {}}
        readme = self.assess(
            ("models/vllm-sr/README.md",), notice=notice, kit=kit, archived=True
        )
        assert not readme.drifted
        assert "archived upstream" in " ".join(readme.evidence)
        used = self.assess(
            ("models/vllm-sr/.env.example",), notice=notice, kit=kit, archived=True
        )
        assert used.drifted
        assert "moved" not in " ".join(used.reasons)

    def test_an_owned_kit_without_a_subdirectory_citation_is_judged_as_before(
        self,
    ) -> None:
        kit = {"whole": True, "dependencies": {}}
        for notice in ("", self.cite()):
            result = self.assess(("models/other/serve.yaml",), notice=notice, kit=kit)
            assert not result.drifted, (notice, result.reasons)

    def test_a_citation_of_the_whole_repository_still_judges_everything(self) -> None:
        result = self.assess(("models/other/serve.yaml",), notice=self.cite())
        assert "models/other/serve.yaml" in " ".join(result.reasons)

    def test_a_pip_installed_library_ignores_examples_and_its_own_docker(self) -> None:
        install = (
            f"RUN pip install \\\n    git+https://github.com/example/recipes@{OLD}\n"
        )
        harmless = ("examples/text/requirements.txt", "docker/cuda/Dockerfile")
        result = self.assess(harmless, dockerfile=install)
        assert not result.drifted, result.reasons
        result = self.assess((*harmless, "src/serve.yaml"), dockerfile=install)
        assert "src/serve.yaml" in " ".join(result.reasons)
        assert "examples/" not in " ".join(result.reasons)
        # Without a pip install of the library those files stay judged.
        assert refresh_model.is_blocking("examples/text/requirements.txt")
        assert refresh_model.is_blocking("docker/cuda/Dockerfile")

    def test_a_script_or_makefile_the_adapter_never_runs_alone_is_a_noop(self) -> None:
        fetch = (
            f"RUN curl -o /tmp/r.tgz https://codeload.github.com/example/recipes/tar.gz/{OLD}"
            " && tar -xzf /tmp/r.tgz -C /opt/r"
        )
        builds = fetch + " && make -C /opt/r cuda-spark\n"
        launches = fetch + '\nCMD ["/opt/r/run.sh"]\n'
        kit = {"whole": True, "dependencies": {}}
        script = ("download_model.sh",)
        cases = [
            # (Dockerfile, NOTICE, declared kit, changed files, the reason names)
            (builds, "", None, ("download_model.sh", "scripts/fetch.bash"), ()),
            # the used Makefile makes it a real move: then every change is judged
            (
                builds,
                "",
                None,
                ("Makefile", "download_model.sh"),
                ("Makefile", "download_model.sh"),
            ),
            (fetch + " && cc -o /opt/r/x /opt/r/x.c\n", "", None, ("Makefile",), ()),
            # it runs an upstream script, which may call any other
            (launches, "", None, ("run.sh", "get.sh"), ("run.sh", "get.sh")),
            # a kit's scripts, cited or declared, are what its recipe mirrors
            (builds, self.cite(), None, script, script),
            (builds, "", kit, script, script),
            # other blocking files stay blocking
            (builds, "", None, ("serve.yaml",), ("serve.yaml",)),
        ]
        for dockerfile, notice, declared, changed, named in cases:
            with self.subTest(changed=changed, notice=bool(notice), kit=bool(declared)):
                result = self.assess(
                    changed, dockerfile=dockerfile, notice=notice, kit=declared
                )
                reasons = " ".join(result.reasons)
                # all waived: nothing the recipe runs changed, so the move is a no-op
                assert result.drifted is bool(named)
                for name in changed:
                    assert (f"`{name}`" in reasons) is (name in named), reasons
        # waived scripts beside docs: nothing the recipe runs changed, and the pin
        # stays (no adapter edit to ride along with another move), so the next real
        # move's comparison still holds the scripts
        label = (
            'LABEL org.opencontainers.image.source="https://github.com/example/recipes"'
            f' org.opencontainers.image.revision="{OLD}"\n'
        )
        with (
            patch.object(refresh_assessment.Assessor, "_retarget_adapter") as adapter,
            patch.object(refresh_assessment.Assessor, "_retarget_reference") as ref,
        ):
            quiet = self.assess(
                ("download_model.sh", "Makefile", "README.md"),
                dockerfile=label + fetch + "\n",
            )
        assert not quiet.drifted
        assert not adapter.called
        assert not ref.called
        # beside a code change the move happens, and the waived script is judged:
        # its change is delayed while nothing else runs, never lost
        mixed = self.assess(("setup.sh", "pipelines/x.py"), dockerfile=fetch + "\n")
        assert not mixed.mechanical
        assert "`setup.sh`" in " ".join(mixed.reasons), mixed.reasons

    def test_an_archive_the_refresh_cannot_move_is_a_review_only_for_a_real_move(
        self,
    ) -> None:
        trimmed = f"vendor/engine-{OLD}.tar.gz"  # declared without a codeload origin
        dockerfile = (
            'LABEL org.opencontainers.image.source="https://github.com/example/recipes"'
            f' org.opencontainers.image.revision="{OLD}"\n'
            f"COPY {trimmed} /tmp/engine.tar.gz\n"
        )
        docs = self.assess(("README.md",), dockerfile=dockerfile, vendored=(trimmed,))
        assert not docs.drifted, docs.reasons
        moved = self.assess(("engine.c",), dockerfile=dockerfile, vendored=(trimmed,))
        assert not moved.mechanical
        assert f"adapters/x/{trimmed}" in " ".join(moved.reasons)

    def test_a_declared_archive_moves_only_with_its_codeload_origin(self) -> None:
        name = f"vendor/engine-{OLD}.tar.gz"  # declared only, not on disk
        archive = f"adapters/x/{name}"
        dockerfile = (  # the adapter pins the commit; its clone uses the whole tree
            'LABEL org.opencontainers.image.source="https://github.com/example/recipes"'
            f' org.opencontainers.image.revision="{OLD}"\n'
            "RUN git clone https://github.com/example/recipes /opt/r\n"
            f"COPY {name} /tmp/engine.tar.gz\n"
        )
        codeload = f"https://codeload.github.com/example/recipes/tar.gz/{OLD}"
        for origin, unmovable in ((None, True), (codeload, False)):
            with self.subTest(origin=origin):
                source: dict[str, Any] = {"size_bytes": 10, "paths": [archive]}
                if origin is not None:
                    source["origin"] = origin
                manifest = {
                    "mirror": "https://mirror.example/",
                    "sources": {"a" * 64: source},
                }
                result = self.assess(
                    ("engine.c",),
                    dockerfile=dockerfile,
                    adapter_sources=manifest,
                )
                assert result.drifted
                assert (archive in " ".join(result.reasons)) is unmovable, (
                    result.reasons
                )

    def test_a_library_installed_from_its_extracted_archive_ignores_examples(
        self,
    ) -> None:
        install = (
            "RUN curl -fsSL -o /tmp/r.tar.gz "
            f"https://codeload.github.com/example/recipes/tar.gz/{OLD} \\\n"
            "    && mkdir /tmp/r && tar -xzf /tmp/r.tar.gz -C /tmp/r \\\n"
            "    && pip install --no-deps /tmp/r && rm -rf /tmp/r\n"
        )
        result = self.assess(("examples/conf/x.yaml",), dockerfile=install)
        assert not result.drifted, result.reasons
        result = self.assess(("examples/conf/x.yaml", "serve.yaml"), dockerfile=install)
        assert "serve.yaml" in " ".join(result.reasons)
        assert "examples/" not in " ".join(result.reasons)

    def test_which_dockerfiles_install_the_repository_as_a_library(self) -> None:
        url = f"https://codeload.github.com/example/recipes/tar.gz/{OLD}"
        other = f"https://codeload.github.com/example/other/tar.gz/{OLD}"
        table = {
            # recognised
            f"RUN curl -o /tmp/r.tgz {url} && tar -xzf /tmp/r.tgz -C /tmp/r"
            " && pip install /tmp/r": True,
            f"RUN curl -fsSL {url} | tar -xz -C /opt/r --strip-components=1\n"
            "RUN python3 -m pip install --no-deps /opt/r/": True,
            f"RUN curl {url} --output /b/r.tgz && tar --extract --gzip"
            " --directory /b/r --file /b/r.tgz\n"
            "RUN /venv/bin/python -m pip install --no-deps /b/r /b/other": True,
            f"RUN mkdir /tmp/r && curl {url} | tar -xz -C /tmp/r"
            "; cd /tmp/r; MAX_JOBS=8 pip install --no-build-isolation .": True,
            f"WORKDIR /opt/r\nRUN curl -o /tmp/r.tgz {url} && tar xzf /tmp/r.tgz -C ."
            " && uv pip install --python .venv/bin/python -e '.[asr]'": True,
            f"RUN pip install https://github.com/example/recipes/archive/{OLD}.tar.gz": True,
            # not recognised: the move stays judged by every changed file
            f"RUN curl -o /tmp/r.tgz {url} && tar -xzf /tmp/r.tgz -C /opt/r"
            " && pip install -r /opt/r/requirements.txt": False,
            f"RUN curl -o /tmp/r.tgz {url} && curl -o /tmp/o.tgz {other}"
            " && tar -xzf /tmp/r.tgz -C /opt/r && tar -xzf /tmp/o.tgz -C /opt/o"
            " && pip install /opt/o": False,
            f"RUN curl -o /tmp/r.tgz {url} && tar -xzf /tmp/r.tgz -C /opt/r"
            " && pip install /opt/r/tools/kernels": False,
            f"RUN curl -o /tmp/r.tgz {url} && tar -xzf /tmp/r.tgz -C /opt/r\n"
            "# RUN pip install /opt/r\n": False,
            f"RUN curl -o /tmp/r.tgz {url} && tar -xzf /tmp/r.tgz -C /opt/r"
            " && pip install /opt/r\n"
            "COPY serve.sh /opt/r/examples/serve.sh\n": False,
        }
        for dockerfile, expected in table.items():
            with self.subTest(dockerfile=dockerfile):
                directory = Path(tempfile.mkdtemp())
                self.addCleanup(shutil.rmtree, directory)
                (directory / "Dockerfile").write_text(dockerfile + "\n")
                assert (
                    refresh_catalog_view.installs_library(
                        refresh_catalog_view.adapter_texts(directory, {}),
                        "example/recipes",
                    )
                    is expected
                )

    def test_a_launch_from_the_examples_tree_keeps_examples_judged(self) -> None:
        directory = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, directory)
        (directory / "Dockerfile").write_text(
            "RUN pip install git+https://github.com/example/recipes\n"
        )
        recipe = {"runtime": {"entrypoint": ["python3", "/opt/r/examples/serve.py"]}}

        def installs(recipe: dict[str, Any]) -> bool:
            texts = refresh_catalog_view.adapter_texts(directory, recipe)
            return refresh_catalog_view.installs_library(texts, "example/recipes")

        assert installs({})
        assert not installs(recipe)

    def used(self, files: dict[str, str], manifest: dict[str, Any], trees=None):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        directory = Path(temporary.name)
        for name, text in files.items():
            (directory / name).parent.mkdir(parents=True, exist_ok=True)
            (directory / name).write_text(text)
        (directory / "vendored-upstream.json").write_text(json.dumps(manifest))
        item = refresh_model.Item(
            "source",
            "github",
            "example/recipes",
            OLD,
            refresh_model.Target(
                "github", "example/recipes", NEW, "d", None, None, "u"
            ),
        )
        assessment = refresh_model.Assessment("recipe", items=[item])
        pin = refresh_catalog_view.AdapterPin("example/recipes", OLD, directory)
        assessor = refresh_assessment.Assessor(
            refresh_catalog_view.Catalog(directory),
            object(),  # pyright: ignore[reportArgumentType]
            None,
            {},
        )
        recipe = {"execution": {"build": {"context": {"path": "."}}}}
        with patch.object(
            vendored_upstream,
            "fetch_tree",
            side_effect=lambda _repo, commit: (trees or {}).get(
                commit, vendored_upstream.Tree({}, True)
            ),
        ):
            return assessor._used_changes(item, recipe, pin, set(), assessment)

    MAPPED: ClassVar[dict[str, Any]] = {
        "source": {"repo": "example/recipes", "commit": OLD},
        "renamed": {"launch.sh": "runs/a/launch/launch.sh"},
    }

    def test_a_mapped_subset_does_not_use_the_whole_repository(self) -> None:
        # A bare git checkout beside a mention of the repository is not a clone of it.
        text = "ARG RECIPES=https://github.com/example/recipes\ngit checkout abc\n"
        assert self.used({"Dockerfile": text}, self.MAPPED) == {}
        unmapped = {"source": self.MAPPED["source"]}
        assert self.used({"Dockerfile": text}, unmapped) is None

    def test_a_genuine_clone_beats_the_mapped_subset(self) -> None:
        clone = "RUN git clone https://github.com/example/recipes /src\n"
        assert self.used({"Dockerfile": clone}, self.MAPPED) is None

    def test_a_mod_the_creator_yaml_activates_but_the_adapter_lacks_is_used(
        self,
    ) -> None:
        yaml = "name: x\nmods:\n  - mods/nemotron-nano\n  - mods/vendored\ncommand: |\n  x\n"
        old = vendored_upstream.Tree({"mods/nemotron-nano/run.sh": "a" * 40}, True)
        new = vendored_upstream.Tree({"mods/nemotron-nano/run.sh": "b" * 40}, True)
        trees = {OLD: old, NEW: new}
        files = {"recipes/r.yaml": yaml, "mods/vendored/run.sh": "x"}
        changed = self.used(files, {"source": self.MAPPED["source"]}, trees)
        assert changed == {"mods/nemotron-nano/run.sh": "b" * 40}
        # Unchanged upstream: nothing used changed; a vendored mod is not double counted.
        same = {OLD: old, NEW: old}
        assert self.used(files, {"source": self.MAPPED["source"]}, same) == {}
        assert refresh_catalog_view.active_mods(None) == set()

    def test_every_spelling_of_a_mod_list_counts(self) -> None:
        spellings = {
            "indented": "mods:\n  - mods/a\n",
            "column zero": "mods:\n- mods/a\n",
            "flow": "mods: [mods/a, mods/b]\n",
            "dot slash": "mods:\n  - ./mods/a\n",
            "quoted": "mods:\n  - 'mods/a'\n",
            "commented": "mods:\n  # - mods/a\n",
            "trailing slash": "mods:\n  - mods/a/\n",
        }
        for label, text in spellings.items():
            with self.subTest(label), tempfile.TemporaryDirectory() as tmp:
                (Path(tmp) / "r.yaml").write_text(text)
                assert "mods/a" in refresh_catalog_view.active_mods(Path(tmp))
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "r.yaml").write_text("mods: []\n")
            assert refresh_catalog_view.active_mods(Path(tmp)) == set()


def test_a_vendored_kit_pins_the_newest_its_model_may_take(tmp_path: Path) -> None:
    # The Hugging Face head is ahead of the kit's pin: a Model follows its
    # creator's vendored recipe.toml and moves only when that moves.
    head = "c" * 40
    context = tmp_path / "adapters/x"
    kit = context / "examples/recipes/kit"
    kit.mkdir(parents=True)
    (context / "Dockerfile").write_text("COPY examples /opt/vonk/tessera/examples\n")
    (kit / "recipe.toml").write_text(f'[weights]\nhf = "example/model@{OLD}"\n')
    model = model_with(("model.safetensors",))
    model["source"] = {
        "repository": "https://huggingface.co/example/model",
        "revision": OLD,
    }
    slug = model["identity"]["slug"]
    recipe = shipped_recipes()[
        "qwen4-35b-a3b-exlr8-k4-kindlingai-tessera-single"
    ].model_dump(mode="json")
    recipe["models"][0]["model"]["slug"] = slug
    recipe["execution"]["build"]["context"]["path"] = "adapters/x"
    recipe["execution"]["build"]["dockerfile"] = "adapters/x/Dockerfile"
    for argument in recipe["runtime"]["arguments"]:
        if argument["name"] == "recipe":
            argument["value"] = "kit"
    catalog = refresh_catalog_view.Catalog(
        tmp_path, recipes={"recipe": recipe}, models={slug: model}
    )
    ahead = refresh_model.Target(
        "huggingface", "example/model", head, "2026-12-08", None, None, "u"
    )

    def github(*_a: object, **_k: object) -> None:
        raise RuntimeError("not asked")

    http = SimpleNamespace(
        json=lambda *_a, **_k: {"lastModified": "2026-12-09"}, github=github
    )

    result = refresh_items.collect_items(
        catalog,
        "recipe",
        http,  # pyright: ignore[reportArgumentType]
        lambda _provider, _repo: ahead,
    )

    models = [item for item in result.items if item.kind == "model"]
    assert not models

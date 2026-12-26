from __future__ import annotations

import base64
import dataclasses
import json
import os
import shutil
import sys
import tempfile
import unittest
from datetime import UTC, datetime, timedelta
from email.message import Message
from email.utils import format_datetime
from pathlib import Path
from typing import Any
from unittest import mock
from urllib.error import HTTPError, URLError
from urllib.request import Request

import pytest
from refresh_helpers import head_facts
from repo_root import ROOT

from recipe_tooling import github_facts
from recipe_tooling.library_checks import source_owner
from recipe_tooling.qualification import documents
from recipe_tooling.upstream_clients import ProviderTooLarge
from recipe_tooling.upstream_drift import cli as drift_issues
from recipe_tooling.upstream_drift import embedded as drift_embedded
from recipe_tooling.upstream_drift import inventory as drift_inventory
from recipe_tooling.upstream_drift import kit_moves as drift_kit_moves
from recipe_tooling.upstream_drift import model as drift_model
from recipe_tooling.upstream_drift import observe as drift_observe
from recipe_tooling.upstream_drift import signals as drift_signals
from recipe_tooling.upstream_http import UpstreamBusy, fetch, forget_busy

PINNED = "a" * 40
OBSERVED = "b" * 40


class FakeFacts:
    """The audit's repository facts; a repository not listed is missing upstream."""

    def __init__(self, facts: dict[str, github_facts.RepoFacts]) -> None:
        self.facts = facts

    def get(self, repository: str) -> github_facts.RepoFacts:
        if repository not in self.facts:
            raise github_facts.RepositoryMissing(repository)
        return self.facts[repository]


class FakeClient:
    def __init__(
        self,
        responses: dict[str, object],
        facts: dict[str, github_facts.RepoFacts] | None = None,
    ) -> None:
        self.responses = responses
        self.requests: list[tuple[str, str]] = []
        self.facts = FakeFacts(facts or {})
        self.resolved: dict[str, str] = {}  # the Hugging Face resolver's commits

    def huggingface_commit(self, repository: str, _revision: str) -> str | None:
        return self.resolved.get(repository)

    def json(self, url: str, provider: str, *, stored: bool = True) -> Any:
        self.requests.append((url, provider))
        response = self.responses[url]
        if isinstance(response, Exception):
            raise response
        return response


class SourceParsingTests(unittest.TestCase):
    def test_normalizes_supported_github_forms(self) -> None:
        for source in (
            "https://github.com/example/project",
            "https://github.com/example/project.git",
            f"https://github.com/example/project/tree/{PINNED}",
            f"https://github.com/example/project/commit/{PINNED}",
            f"https://github.com/example/project/blob/{PINNED}/README.md",
            f"https://github.com/example/project/tree/{PINNED}/runs/launch",
            f"https://github.com/example/project@{PINNED}",
            f"https://github.com/example/project.git@{PINNED}",
        ):
            with self.subTest(source=source):
                location = drift_inventory.parse_source(source)
                assert location.provider == "github"
                assert location.repository == "example/project"
        assert (
            drift_inventory.parse_source(
                f"https://github.com/example/project/tree/{PINNED}"
            ).embedded_revision
            == PINNED
        )
        assert (
            drift_inventory.parse_source(
                f"https://github.com/example/project/blob/{PINNED}/README.md"
            ).embedded_revision
            == PINNED
        )
        assert (
            drift_inventory.parse_source(
                f"https://github.com/example/project/tree/{PINNED}/runs/launch"
            ).embedded_revision
            == PINNED
        )

    def test_normalizes_supported_hugging_face_forms(self) -> None:
        for source in (
            "example/project",
            "https://huggingface.co/example/project",
            f"https://huggingface.co/example/project/tree/{PINNED}",
            f"https://huggingface.co/example/project/resolve/{PINNED}/weights/model.safetensors",
        ):
            with self.subTest(source=source):
                location = drift_inventory.parse_source(source)
                assert location.provider == "huggingface"
                assert location.repository == "example/project"

    def test_rejects_credentials_and_non_https_sources(self) -> None:
        for source in (
            "http://github.com/example/project",
            "https://user@example.com/example/project",
            "https://github.com/example/project/blob/main/README.md",
            "https://github.com/example/project/tree/main/runs/launch",
            "https://huggingface.co/example/project/blob/main/README.md",
        ):
            with pytest.raises(drift_model.DriftInputError):
                drift_inventory.parse_source(source)


class DiscoveryTests(unittest.TestCase):
    def test_catalog_sources_are_all_discoverable(self) -> None:
        defaults, overrides = drift_inventory.load_manifest(
            ROOT / "policy/upstream-watch.json"
        )
        watches = drift_inventory.discover_watches(ROOT, defaults, overrides)
        expected = set()
        for directory, kind in (("models", "model"), ("recipes", "recipe")):
            for path in (ROOT / directory).glob("*.json"):
                document = json.loads(path.read_text())
                identity = document["identity"]
                source = (
                    document.get("source")
                    if kind == "model"
                    else document.get("provenance", {}).get("source_reference")
                )
                if source:
                    expected.add(f"{kind}/{identity['publisher']}/{identity['slug']}")
        assert {watch.entity for watch in watches} == expected
        assert len(watches) == len(expected)
        assert all(watch.policy != "manual" for watch in watches)

    def test_rejects_watch_policy_for_an_absent_document(self) -> None:
        defaults, _ = drift_inventory.load_manifest(ROOT / "policy/upstream-watch.json")
        with pytest.raises(drift_model.DriftInputError, match="unknown entity"):
            drift_inventory.discover_watches(
                ROOT, defaults, {"recipe/example/absent": {"policy": "default-branch"}}
            )

    def test_discovers_entity_and_recipe_sources_with_manifest_policies(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "models").mkdir()
            (root / "recipes").mkdir()
            model = json.loads(
                (
                    ROOT
                    / "contracts/src/vonk_forge_contracts/examples/model-definition.json"
                ).read_text()
            )
            model["identity"]["publisher"] = "example"
            model["identity"]["slug"] = "model"
            model["identity"]["model"]["publisher"] = "example"
            model["identity"]["model"]["slug"] = "model"
            model["source"] = {
                "repository": "https://huggingface.co/example/model",
                "revision": PINNED,
            }
            recipe = json.loads(
                (
                    ROOT
                    / "contracts/src/vonk_forge_contracts/examples/recipe-source-build.json"
                ).read_text()
            )
            recipe["identity"] = {"publisher": "example", "slug": "recipe"}
            recipe["provenance"] = {
                "attribution": ["Example"],
                "source_reference": f"https://github.com/example/recipe/tree/{PINNED}",
            }
            (root / "models/model.json").write_text(json.dumps(model))
            (root / "recipes/recipe.json").write_text(json.dumps(recipe))
            defaults = {"github": "default-branch", "huggingface": "default-branch"}
            overrides = {
                "recipe/example/recipe": {"policy": "default-branch", "ref": "stable"}
            }

            watches = drift_inventory.discover_watches(root, defaults, overrides)

            assert [watch.entity for watch in watches] == [
                "model/example/model",
                "recipe/example/recipe",
            ]
            assert watches[0].pinned_version is None
            assert watches[1].ref == "stable"

    def test_github_lfs_model_is_a_git_commit_watch_on_its_repository(self) -> None:
        example = (
            ROOT
            / "contracts/src/vonk_forge_contracts/examples/model-definition-github-lfs.json"
        )
        source = json.loads(example.read_text())["source"]
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "models").mkdir()
            (root / "recipes").mkdir()
            (root / "models/lfs.json").write_text(example.read_text())
            defaults = {"github": "default-branch", "huggingface": "default-branch"}

            (watch,) = drift_inventory.discover_watches(root, defaults, {})

        assert watch.provider == "github"
        assert watch.repository == source["repository"].removeprefix(
            "https://github.com/"
        )
        assert watch.pinned_revision == source["revision"]
        assert watch.release_source is None

    def test_rejects_mismatched_embedded_revision(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for directory in (*drift_model.ENTITY_DIRECTORIES, "recipes"):
                (root / directory).mkdir()
            document = {
                "kind": "model",
                "identity": {"publisher": "example", "slug": "model"},
                "source": {
                    "repository": f"https://huggingface.co/example/model/tree/{OBSERVED}",
                    "revision": PINNED,
                },
            }
            (root / "models/model.json").write_text(json.dumps(document))
            with pytest.raises(drift_model.DriftInputError):
                drift_inventory.discover_watches(
                    root, {"huggingface": "default-branch"}, {}
                )

    def test_embedded_dockerfile_pin_change_is_visible_without_provenance_drift(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for directory in ("recipes", "models", "context"):
                (root / directory).mkdir()
            recipe = json.loads(
                (
                    ROOT
                    / "contracts/src/vonk_forge_contracts/examples/recipe-source-build.json"
                ).read_text()
            )
            recipe["identity"] = {"publisher": "example", "slug": "embedded"}
            recipe["execution"]["build"]["dockerfile"] = "context/Dockerfile"
            recipe["execution"]["build"]["context"]["path"] = "context"
            recipe["runtime"]["engine"] = "vllm"
            (root / "recipes/embedded.json").write_text(json.dumps(recipe))
            model = json.loads(
                (
                    ROOT
                    / "contracts/src/vonk_forge_contracts/examples/model-definition.json"
                ).read_text()
            )
            model["source"] = {
                "repository": "https://huggingface.co/example/model",
                "revision": PINNED,
            }
            (root / "models/synthetic-tiny-fp16.json").write_text(json.dumps(model))
            dockerfile = root / "context/Dockerfile"
            dockerfile.write_text(
                "ARG BASE_IMAGE=registry.example/runtime:stable\nFROM ${BASE_IMAGE}\n"
            )

            first = drift_embedded.embedded_inventory(root, [])
            first_input = next(
                item
                for item in first["recipes"][0]["inputs"]  # pyright: ignore[reportIndexIssue]
                if item["kind"] == "docker-image"
            )
            assert first_input["status"] == "mutable"

            dockerfile.write_text(
                "ARG BASE_IMAGE=registry.example/runtime@sha256:"
                + "a" * 64
                + "\nFROM ${BASE_IMAGE}\n"
            )
            second = drift_embedded.embedded_inventory(root, [])
            second_input = next(
                item
                for item in second["recipes"][0]["inputs"]  # pyright: ignore[reportIndexIssue]
                if item["kind"] == "docker-image"
            )
            assert second_input["status"] == "pin_only"
            assert "no configured moving channel" in second_input["reason"]


class ObservationTests(unittest.TestCase):
    def watch(self, *, provider: str, policy: str) -> Any:
        return drift_model.Watch(
            entity="recipe/example/runtime",
            source_path="recipes/runtime.json",
            provider=provider,
            repository="example/runtime",
            pinned_revision=PINNED,
            pinned_version="1.0",
            policy=policy,
            ref=None,
        )

    def test_a_renamed_kit_still_observes_through_the_redirect(self) -> None:
        renamed = dataclasses.replace(
            head_facts("example/runtime", PINNED), repository="example/runtime-new"
        )
        found = drift_observe.observe(
            self.watch(provider="github", policy="default-branch"),
            FakeClient({}, {"example/runtime": renamed}),  # pyright: ignore[reportArgumentType]
        )
        assert (found.status, found.observed_revision) == ("current", PINNED)

    def test_a_renamed_model_repository_is_missing_not_current(self) -> None:
        # GitHub answers the old name with the new name's facts.
        renamed = dataclasses.replace(
            head_facts("example/runtime", PINNED), repository="example/runtime-new"
        )
        client = FakeClient({}, {"example/runtime": renamed})
        found = drift_observe.observe(
            dataclasses.replace(
                self.watch(provider="github", policy="default-branch"),
                entity="model/example/runtime",
            ),
            client,  # pyright: ignore[reportArgumentType]
        )
        assert found.status == "missing"

    def test_github_latest_release_reports_advanced(self) -> None:
        pinned_url = f"https://api.github.com/repos/example/runtime/commits/{PINNED}"
        client = FakeClient(
            {
                pinned_url: {
                    "sha": PINNED,
                    "html_url": "https://github.com/example/runtime/commit/pinned",
                    "commit": {"committer": {"date": "2026-08-01T00:00:00Z"}},
                },
            },
            {
                "example/runtime": head_facts(
                    "example/runtime", "c" * 40, release=("v2.0.0", OBSERVED)
                )
            },
        )

        observation = drift_observe.observe(
            self.watch(provider="github", policy="latest-release"),
            client,  # pyright: ignore[reportArgumentType]
        )

        assert observation.status == "advanced"
        assert observation.observed_version == "v2.0.0"
        assert observation.observed_revision == OBSERVED

    def test_hugging_face_default_branch_reports_current(self) -> None:
        url = "https://huggingface.co/api/models/example/runtime"
        client = FakeClient(
            {url: {"sha": PINNED, "lastModified": "2026-08-23T00:00:00Z"}}
        )

        observation = drift_observe.observe(
            self.watch(provider="huggingface", policy="default-branch"),
            client,  # pyright: ignore[reportArgumentType]
        )

        assert observation.status == "current"
        assert observation.observed_revision == PINNED
        assert client.requests == [(url, "huggingface")]

    def test_hugging_face_asks_the_api_only_when_the_resolver_saw_a_move(
        self,
    ) -> None:
        url = f"https://huggingface.co/api/models/example/runtime/revision/{OBSERVED}"
        client = FakeClient(
            {url: {"sha": OBSERVED, "lastModified": "2026-08-23T00:00:00Z"}}
        )
        watch = self.watch(provider="huggingface", policy="default-branch")
        client.resolved["example/runtime"] = PINNED
        assert drift_observe.observe(watch, client).status == "current"  # pyright: ignore[reportArgumentType]
        assert client.requests == []
        client.resolved["example/runtime"] = OBSERVED
        client.responses[
            f"https://huggingface.co/api/models/example/runtime/revision/{PINNED}"
        ] = {"sha": PINNED}
        observation = drift_observe.observe(watch, client)  # pyright: ignore[reportArgumentType]
        assert (observation.status, observation.observed_at) == (
            "advanced",
            "2026-08-23T00:00:00Z",
        )

    def test_a_renamed_hugging_face_model_is_missing_not_current(self) -> None:
        # The resolver names no commit for an old name; the API answers the new one.
        url = "https://huggingface.co/api/models/example/runtime"
        client = FakeClient({url: {"sha": PINNED, "id": "example/renamed"}})
        watch = self.watch(provider="huggingface", policy="default-branch")
        assert drift_observe.observe(watch, client).status == "current"  # pyright: ignore[reportArgumentType]
        model = dataclasses.replace(watch, entity="model/example/runtime")
        assert drift_observe.observe(model, client).status == "missing"  # pyright: ignore[reportArgumentType]

    def test_watches_of_one_model_ask_the_resolver_once_per_run(self) -> None:
        methods: list[str] = []

        def resolver(request: Any, timeout: float) -> Any:
            methods.append(request.get_method())
            headers = Message()
            headers["X-Repo-Commit"] = PINNED
            raise HTTPError(request.full_url, 307, "redirect", headers, None)

        client = drift_observe.ProviderClient(opener=resolver)
        watch = self.watch(provider="huggingface", policy="default-branch")
        for _ in range(2):
            assert drift_observe.observe(watch, client).status == "current"
        assert methods == ["HEAD"]

    def test_missing_pinned_revision_is_distinct_from_drift(self) -> None:
        pinned_url = f"https://api.github.com/repos/example/runtime/commits/{PINNED}"
        client = FakeClient(
            {pinned_url: drift_model.RemoteNotFound(pinned_url)},
            {"example/runtime": head_facts("example/runtime", OBSERVED)},
        )

        observation = drift_observe.observe(
            self.watch(provider="github", policy="default-branch"),
            client,  # pyright: ignore[reportArgumentType]
        )

        assert observation.status == "missing"
        assert observation.detail is not None
        assert "no longer resolvable" in observation.detail

    def test_only_an_anonymous_hugging_face_401_means_missing(self) -> None:
        for provider, token, expected in (
            ("huggingface", None, "missing"),
            ("huggingface", "set", "error"),
            ("github", None, "error"),
        ):

            def unauthorized(request: Any, timeout: float) -> Any:
                error = HTTPError(
                    request.full_url, 401, "Unauthorized", Message(), None
                )
                error.close()
                raise error

            client = drift_observe.ProviderClient(
                github_token=token, huggingface_token=token, opener=unauthorized
            )
            with self.subTest(provider=provider, token=token):
                observation = drift_observe.observe(
                    self.watch(provider=provider, policy="default-branch"), client
                )
                assert observation.status == expected


class RateLimitTests(unittest.TestCase):
    """A rate limit is retried within a bound; if it persists the item is not checked."""

    class Responses:
        def __init__(self, codes: list[Any], retry_after: str | None = None) -> None:
            self.codes = codes
            self.retry_after = retry_after
            self.calls = 0

        def __call__(self, request: Any, timeout: float) -> Any:
            code = self.codes[min(self.calls, len(self.codes) - 1)]
            self.calls += 1
            if code == 200:
                response = mock.MagicMock()
                response.__enter__.return_value.read.return_value = b'{"sha": "x"}'
                return response
            if code == "net":
                raise URLError("down")
            headers = Message()
            if self.retry_after is not None:
                headers["Retry-After"] = self.retry_after
            error = HTTPError(request.full_url, code, "busy", headers, None)
            error.close()
            raise error

    def setUp(self) -> None:
        # unittest (the daily workflow) does not run conftest's autouse fixture
        forget_busy()
        self.addCleanup(forget_busy)
        self.naps: list[float] = []

    def get(self, opener: Any, url: str = "https://huggingface.co/api/x") -> Any:
        client = drift_observe.ProviderClient(opener=opener, sleep=self.naps.append)
        return client.json(url, "huggingface")

    def observe(self, opener: Any) -> Any:
        watch = drift_model.Watch(
            entity="recipe/example/runtime",
            source_path="recipes/runtime.json",
            provider="huggingface",
            repository="example/runtime",
            pinned_revision=PINNED,
            pinned_version=None,
            policy="default-branch",
            ref=None,
        )
        client = drift_observe.ProviderClient(opener=opener, sleep=self.naps.append)
        return drift_observe.observe(watch, client)

    def test_recovers_after_honouring_retry_after(self) -> None:
        opener = self.Responses([429, 503, 200], retry_after="2")
        assert self.get(opener) == {"sha": "x"}
        assert self.naps == [2.0, 2.0]

    def test_retry_after_may_be_an_http_date(self) -> None:
        epoch = datetime(2026, 11, 22, 12, 0, tzinfo=UTC)
        when = format_datetime(epoch + timedelta(seconds=10), usegmt=True)
        fetch(
            Request("https://huggingface.co/api/x"),
            lambda r: r,
            opener=self.Responses([429, 200], retry_after=when),
            sleep=self.naps.append,
            clock=epoch.timestamp,
        )
        assert self.naps == [10.0]

    def test_persistent_limit_is_not_checked_and_not_an_error(self) -> None:
        opener = self.Responses([429])
        observation = self.observe(opener)
        assert observation.status == "unchecked"
        assert opener.calls == len(self.naps) + 1
        counts = drift_observe.report([observation], "now")["counts"]
        assert (counts["unchecked"], counts["error"]) == (1, 0)  # pyright: ignore[reportIndexIssue]

    def test_our_own_faults_stay_errors(self) -> None:
        for codes in ([500], ["net"]):
            with self.subTest(codes=codes):
                assert self.observe(self.Responses(codes)).status == "error"

    def test_a_long_retry_after_marks_the_host_busy_without_waiting(self) -> None:
        now = [100.0]
        opener = self.Responses([429], retry_after="3600")
        request = Request("https://huggingface.co/api/x")

        def call() -> Any:
            return fetch(
                request,
                lambda r: r,
                opener=opener,
                sleep=self.naps.append,
                clock=lambda: now[0],
            )

        with pytest.raises(UpstreamBusy):
            call()
        with pytest.raises(UpstreamBusy):
            call()  # remembered: the provider is not asked again
        assert (opener.calls, self.naps) == (1, [])
        now[0] += 3601
        with pytest.raises(UpstreamBusy):
            call()  # the memory expired: asked again
        assert opener.calls == 2

    def test_an_anonymous_limit_does_not_block_an_authenticated_read(self) -> None:
        url = "https://huggingface.co/api/x"
        with pytest.raises(UpstreamBusy):
            fetch(
                Request(url),
                lambda r: r,
                opener=self.Responses([429], retry_after="3600"),
                sleep=self.naps.append,
            )
        authenticated = Request(url, headers={"Authorization": "Bearer t"})
        opener = self.Responses([200])
        fetch(authenticated, lambda r: r, opener=opener, sleep=self.naps.append)
        assert opener.calls == 1


class ReleaseAssetWatchTests(unittest.TestCase):
    def watch(self):
        defaults, overrides = drift_inventory.load_manifest(
            ROOT / "policy/upstream-watch.json"
        )
        return next(
            watch
            for watch in drift_inventory.discover_watches(ROOT, defaults, overrides)
            if watch.entity == "model/valeoai/naf"
        )

    def test_release_source_keeps_release_and_asset_identity(self) -> None:
        watch = self.watch()
        assert watch.pinned_revision == "264676230"
        assert watch.policy == "latest-release"
        assert watch.release_source.assets[0].asset_id == 320107386  # pyright: ignore[reportOptionalMemberAccess]

    def test_a_renamed_release_repository_is_missing_not_current(self) -> None:
        renamed = dataclasses.replace(
            head_facts("valeoai/NAF", OBSERVED),
            repository="valeoai/NAF-new",
            latest_release=github_facts.Release(
                264676230, "model", "2025-11-24T12:00:00Z", None, "https://x", None
            ),
        )
        base = "https://api.github.com/repos/valeoai/NAF/releases"
        client = FakeClient(
            {f"{base}/264676230": {"id": 264676230, "assets": [{"id": 320107386}]}},
            {"valeoai/NAF": renamed},
        )
        found = drift_observe.observe(self.watch(), client)  # pyright: ignore[reportArgumentType]
        assert found.status == "missing"

    def test_release_observation_uses_ids_without_git_commit_lookups(self) -> None:
        watch = self.watch()
        base = "https://api.github.com/repos/valeoai/NAF/releases"
        pinned = {"id": 264676230, "assets": [{"id": 320107386}]}

        def release_facts(release_id: int) -> github_facts.RepoFacts:
            return dataclasses.replace(
                head_facts("valeoai/NAF", OBSERVED),
                latest_release=github_facts.Release(
                    release_id,
                    "model",
                    "2025-11-24T12:00:00Z",
                    None,
                    "https://github.com/valeoai/NAF/releases/tag/model",
                    None,
                ),
            )

        client = FakeClient(
            {f"{base}/264676230": pinned},
            {"valeoai/NAF": release_facts(264676230)},
        )
        assert drift_observe.observe(watch, client).status == "current"  # pyright: ignore[reportArgumentType]
        assert len(client.requests) == 1
        client.facts.facts["valeoai/NAF"] = release_facts(264676231)
        assert drift_observe.observe(watch, client).status == "advanced"  # pyright: ignore[reportArgumentType]
        # A release tag still existing cannot hide a deleted/replaced asset.
        client.responses[f"{base}/264676230"] = {**pinned, "assets": []}
        assert drift_observe.observe(watch, client).status == "missing"  # pyright: ignore[reportArgumentType]
        client.responses[f"{base}/264676230"] = drift_model.RemoteNotFound(
            "deleted release"
        )
        gone = drift_observe.observe(watch, client)  # pyright: ignore[reportArgumentType]
        assert (gone.status, gone.pin_gone) == ("missing", True)
        del client.facts.facts["valeoai/NAF"]  # the whole repository, not the pin
        away = drift_observe.observe(watch, client)  # pyright: ignore[reportArgumentType]
        assert (away.status, away.pin_gone) == ("missing", False)


MIA_BANNER = """# 🚨 NEW, BETTER RECIPE AVAILABLE — EVERYONE SHOULD USE IT 🚨

> [!IMPORTANT]
> ## This recipe is superseded. **Everything should be using the new one.**
>
> # 👉 [github.com/MiaAI-Lab/GLM-5.3-Flash-DGX-Sparks-1104](https://github.com/MiaAI-Lab/GLM-5.3-Flash-DGX-Sparks-1104) 👈

<h1 align="center">GLM-5.3-Flash EXL3 on DGX Sparks with TensorFold</h1>

<a href="https://github.com/sponsors/MiaAI-Lab">Sponsor</a>
"""
MIA_OLD = "MiaAI-Lab/GLM-5.3-Flash-EXL3-2x-DGX-Sparks-TensorFold"
MIA_NEW = "MiaAI-Lab/GLM-5.3-Flash-DGX-Sparks-1104"
MIA_NEW_LOWER_OWNER = MIA_NEW.replace("MiaAI-Lab", "miaai-lab")
MIA_NEW_README = """<h1>GLM-5.3-Flash on DGX Sparks with TensorFold</h1>

> [!IMPORTANT]
> **This is a brand-new recipe, version 1104.** It is not an update of
> [old](https://github.com/MiaAI-Lab/GLM-5.3-Flash-EXL3-2x-DGX-Sparks-TensorFold)
"""
MIA_LISTING = {
    "name": "GLM-5.3-Flash-DGX-Sparks-1104",
    "created_at": "2026-11-04T11:54:11Z",
    "description": "GLM-5.3-Flash on DGX Sparks (ver 1104) with TensorFold",
}
# Real 2026-11 listings that the first matcher flagged wrongly.
NOISE_LISTINGS = [
    ("microsoft", "amplifier-bundle-ui-use", "2026-11-02T00:00:00Z",
     "Shared browser and computer UI-use behavior with optional decision models"),
    ("microsoft", "amplifier-constellation-instance", "2026-11-03T01:13:49Z",
     "Independent installed agents with setup, profiles, authorized context, and management UI/API"),
    ("microsoft", "amplifier-lib-decisions", "2026-11-02T00:00:00Z",
     "Optional typed decision-model contracts for the Amplifier ecosystem"),
    ("microsoft", "amplifier-bundle-alexa-tester", "2026-11-02T00:00:00Z",
     "Test and validate Alexa custom skills against Amazon's real NLU"),
    ("huggingface", "safeagents", "2026-11-03T13:52:42Z",
     "Safely run your agents using any coding harness"),
    ("Tencent-Hunyuan", "FlashTopK", "2026-11-05T10:38:09Z",
     "Fast, exact fused top-k selection for learned sparse attention training and inference, from HyScale (Tencent Hunyuan)."),
]  # fmt: skip
NEWHEAD = "c" * 40
NOW = datetime(2026, 11, 6, tzinfo=UTC)
API = "https://api.github.com"


class QuietClient(FakeClient):
    """Unknown URLs are absent upstream, like a real 404."""

    def json(self, url: str, provider: str, *, stored: bool = True) -> Any:
        if url not in self.responses:
            raise drift_model.RemoteNotFound(url)
        return super().json(url, provider, stored=stored)


def _listing_url(owner: str, page: int = 1) -> str:
    return (
        f"{API}/users/{owner}/repos?sort=created&direction=desc"
        f"&per_page=100&page={page}&type=owner"
    )


def _watch(entity: str, repository: str, **fields: Any) -> Any:
    provider = "github" if entity.startswith("recipe/") else "huggingface"
    return drift_model.Watch(
        entity, "x.json", provider, repository, PINNED, None, "default-branch", None,
        **fields,
    )  # fmt: skip


# A fixed, recipe-shaped catalog: the signals must not depend on live data.
FIXTURE_WATCHES = [
    _watch("model/example/glm-a", "example/glm-a", family="glm"),
    _watch("model/example/qwen-a", "example/qwen-a", family="qwen"),
    _watch("recipe/vonk-forge/glm-old-a", MIA_OLD, models=("model/example/glm-a",)),
    _watch("recipe/vonk-forge/glm-old-b", MIA_OLD, models=("model/example/glm-a",)),
    _watch("recipe/vonk-forge/glm-other", "other/glm-kit", models=("model/example/glm-a",)),
    _watch("recipe/vonk-forge/qwen-x", "other/qwen-kit", models=("model/example/qwen-a",)),
]  # fmt: skip
FIXTURE_FAMILIES = {
    "glm", "qwen", "agents-a1", "decision-3", "ui-mate", "real-esrgan",
    "hunyuan-video", "deepseek-flash", "gem-x",
}  # fmt: skip


class CreatorSignalTests(unittest.TestCase):
    watches = FIXTURE_WATCHES
    families = FIXTURE_FAMILIES

    def test_live_catalog_recipe_watches_are_structurally_sound(self) -> None:
        defaults, overrides = drift_inventory.load_manifest(
            ROOT / "policy/upstream-watch.json"
        )
        live = drift_inventory.discover_watches(ROOT, defaults, overrides)
        recipes = [w for w in live if w.entity.startswith("recipe/")]
        assert recipes
        for watch in recipes:
            slug = watch.entity.split("/")[2]
            assert (ROOT / "recipes" / f"{slug}.json").is_file(), slug
            assert watch.models, slug
        assert any(w.family for w in live if w.entity.startswith("model/"))

    def test_mia_banner_names_the_successor(self) -> None:
        notice = drift_signals.find_supersession(MIA_BANNER, MIA_OLD, PINNED)
        assert notice is not None
        assert notice.kind == "supersession"
        assert notice.label == "upstream-superseded"
        assert notice.linked_repo == MIA_NEW
        assert notice.source_commit == PINNED
        assert notice.dedupe_key == f"supersession:{MIA_OLD}:{MIA_NEW}".lower()

    def test_ordinary_readmes_and_non_repo_links_are_not_notices(self) -> None:
        for readme in (
            MIA_NEW_README,
            "# Tool\nSee https://github.com/a/b",
            "> Deprecated, see https://github.com/a/c",
            "\n" * 80 + "superseded https://github.com/a/b",
            # real false positives: an attachment and a pull request link
            "> This is superseded, see https://github.com/user-attachments/assets/1f2e",
            "> Superseded by the work in https://github.com/a/b/pull/12",
            "> Deprecated, see https://github.com/a/b/issues/3 and https://github.com/orgs/x/y",
        ):
            with self.subTest(readme=readme):
                assert drift_signals.find_supersession(readme, "a/c", PINNED) is None

    def test_new_repos_match_whole_family_slugs_inside_the_window(self) -> None:
        for owner, name, created, description in NOISE_LISTINGS:
            with self.subTest(repo=name):
                listing = [
                    {"name": name, "created_at": created, "description": description}
                ]
                assert (
                    drift_signals.match_new_repos(
                        owner, listing, NOW, self.families, set()
                    )
                    == []
                )
        listing = [
            MIA_LISTING,
            {
                "name": "old-glm",
                "created_at": "2026-08-01T00:00:00Z",
                "description": "glm",
            },
            {"name": "glm-fork", "created_at": "2026-11-05T00:00:00Z", "fork": True},
            {"name": "glm-pinned", "created_at": "2026-11-05T00:00:00Z"},
        ]
        found = drift_signals.match_new_repos(
            "MiaAI-Lab", listing, NOW, self.families, {"miaai-lab/glm-pinned"}
        )
        assert [(f.linked_repo, f.matched_family) for f in found] == [(MIA_NEW, "glm")]
        assert found[0].label == "upstream-new-repo"
        with pytest.raises(TypeError):
            drift_signals.match_new_repos(
                "x", {"message": "rate limited"}, NOW, set(), set()
            )

    def test_new_repos_are_reported_for_thirty_days(self) -> None:
        listing = [
            {
                "name": f"glm-{age}d",
                "created_at": (NOW - timedelta(days=age)).isoformat(),
            }
            for age in (20, 31)
        ]
        found = drift_signals.match_new_repos("o", listing, NOW, self.families, set())
        assert [f.linked_repo for f in found] == ["o/glm-20d"]

    def test_new_repos_match_versioned_family_slugs(self) -> None:
        families = {"qwen", "hy", "minicpm", "sage", "nex"}
        cases = {
            "Qwen4-35B-FP8-DGX-Spark": (None, "qwen"),
            "qwen4spark-1dgx": (None, "qwen"),
            "Qwen3.8-35B": (None, "qwen"),
            "hy4-flash": (None, "hy"),
            "minicpm5-8b": (None, "minicpm"),
            "MiniCPM5-15B-SAGE-EXL3-recipe": (None, "minicpm"),
            "nex-n2-mini-nvfp4": (
                "NVFP4 quantized Nex-N2-mini (Qwen3.5-MoE-35B)",
                "nex",
            ),
            "hyper-tuner": (None, None),
            "qwenify": (None, None),
        }
        for name, (description, expected) in cases.items():
            with self.subTest(repo=name):
                listing = [
                    {
                        "name": name,
                        "created_at": "2026-11-05T00:00:00Z",
                        "description": description,
                    }
                ]
                found = drift_signals.match_new_repos(
                    "o", listing, NOW, families, set()
                )
                assert [f.matched_family for f in found] == (
                    [expected] if expected else []
                )

    def test_new_repos_match_a_family_only_as_a_model_name(self) -> None:
        families = {"step", "hy", "deepseek", "mistral", "ace-music", "muse"}
        cases = [
            ("starbase-sim", "Built as one HTML file, no build step.", None),
            ("sonar", "Steady-state load, engine step cost, prefill", None),
            ("workrally-for-dsh", "DeepSeek Harness (DSH) plugin (npm)", None),
            ("macros", "Helpers written in the Hy language", None),
            ("sparkchonk", "Mistral NemoChonk Nano 95B-A7B on a Spark", "mistral"),
            ("nosia-nano", "Engine for Mistral's NemoChonk Nano 95B", "mistral"),
            ("music-studio", "Songs made with ACE Music V1 Flash", "ace-music"),
            ("muse-glimmer-1.5-dgx-spark", "", "muse"),
            ("step-3.7-flash-spark", "", "step"),
            ("deepseek-spark", None, "deepseek"),
        ]
        for name, description, expected in cases:
            with self.subTest(repo=name):
                listing = [
                    {
                        "name": name,
                        "created_at": "2026-11-05T00:00:00Z",
                        "description": description,
                    }
                ]
                found = drift_signals.match_new_repos(
                    "o", listing, NOW, families, set()
                )
                assert [f.matched_family for f in found] == (
                    [expected] if expected else []
                )

    def test_listing_pages_until_the_window_is_left(self) -> None:
        recent = [
            {"name": f"r{i}", "created_at": "2026-11-05T00:00:00Z"} for i in range(100)
        ]
        old = [{"name": "o", "created_at": "2026-01-01T00:00:00Z"}]
        client = FakeClient(
            {
                _listing_url("o", 1): recent,
                _listing_url("o", 2): old,
                _listing_url("o", 3): [],
            }
        )
        assert len(drift_signals._recent_repos(client, "o", NOW)[0]) == 101  # pyright: ignore[reportArgumentType]
        assert [u for u, _ in client.requests] == [
            _listing_url("o", 1),
            _listing_url("o", 2),
        ]

    def test_paging_cap_is_a_signal_error(self) -> None:
        full = [
            {"name": f"r{i}", "created_at": "2026-11-05T00:00:00Z"} for i in range(100)
        ]
        client = FakeClient({_listing_url("oo", n): full for n in range(1, 6)})
        assert drift_signals._recent_repos(client, "oo", NOW)[1]  # pyright: ignore[reportArgumentType]
        root = self._scan_root("oo")
        signals = drift_signals.scan_creator_signals(root, [], client, NOW)  # pyright: ignore[reportArgumentType]
        assert [e.subject for e in signals.signal_errors] == ["oo"]
        assert "5 pages" in signals.signal_errors[0].detail

    def test_label_is_derived_from_kind(self) -> None:
        finding = drift_signals._finding(
            "new-repo", "o", "o/r", source_repo=None, source_commit=None,
            linked_commit=None, recipe_slugs=[], matched_family="glm", detail="d",
        )  # fmt: skip
        assert finding.label == "upstream-new-repo"
        record = {**finding.model_dump(), "label": "upstream-superseded"}
        with pytest.raises(ValueError):
            drift_model.CreatorFinding.model_validate(record)

    def _scan_root(self, *owners: str) -> Path:
        """A root whose creator displays claim these GitHub accounts."""

        root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, root, ignore_errors=True)
        directory = root / "display/creators"
        directory.mkdir(parents=True)
        for owner in owners:
            slug = owner.lower()
            document = {
                "about": {
                    "sources": [f"https://github.com/{owner}"],
                    "summary": "A creator account used by this test.",
                },
                "homepage": f"https://github.com/{owner}",
                "kind": "creator-display",
                "owners": [f"github.com/{slug}"],
                "slug": slug,
                "title": owner,
            }
            (directory / f"{slug}.json").write_text(json.dumps(document))
        return root

    def test_scan_names_real_recipes_for_both_signals(self) -> None:
        root = self._scan_root("MiaAI-Lab")
        readme = base64.b64encode(MIA_BANNER.encode()).decode()
        client = QuietClient(
            {
                f"{API}/repos/{MIA_OLD}/readme?ref={OBSERVED}": {"content": readme},
                _listing_url("miaai-lab"): [MIA_LISTING],
            },
            {
                MIA_OLD: head_facts(MIA_OLD, OBSERVED),
                MIA_NEW: head_facts(MIA_NEW, NEWHEAD),
                MIA_NEW_LOWER_OWNER: head_facts(MIA_NEW_LOWER_OWNER, NEWHEAD),
            },
        )
        signals = drift_signals.scan_creator_signals(root, self.watches, client, NOW)  # pyright: ignore[reportArgumentType]
        by_kind = {f.kind: f for f in signals.findings}
        assert set(by_kind) == {"supersession", "new-repo"}
        old, new = by_kind["supersession"], by_kind["new-repo"]
        assert (old.source_commit, old.linked_commit) == (OBSERVED, NEWHEAD)
        assert new.linked_commit == NEWHEAD
        assert old.recipe_slugs == ["glm-old-a", "glm-old-b"]
        assert new.recipe_slugs == ["glm-old-a", "glm-old-b", "glm-other"]
        assert drift_observe.report([], "t", None, signals)[
            "creator_signals"
        ] == signals.model_dump(mode="json")

    def test_a_model_source_that_moved_away_files_one_finding(self) -> None:
        weights = "https://huggingface.co/api/models/example/weights"
        gone = "https://huggingface.co/api/models/example/squashed"
        old = drift_model.RemoteNotFound("404")
        client = FakeClient(
            {
                weights: {"sha": PINNED, "id": "new/weights"},
                gone: {"sha": OBSERVED},
                f"{gone}/revision/{PINNED}": old,
                f"{gone}/revision/{NEWHEAD}": old,
                "https://huggingface.co/api/models/example/away": old,
            },
            {
                "example/release": dataclasses.replace(
                    head_facts("example/release", PINNED), repository="new/release"
                )
            },
        )

        def watch(name: str, repository: str, **fields: Any) -> Any:
            model = drift_model.Watch(
                entity=f"model/example/{name}",
                source_path="x.json",
                provider="huggingface",
                repository=f"example/{repository}",
                pinned_revision=PINNED,
                pinned_version=None,
                policy="default-branch",
                ref=None,
            )
            return dataclasses.replace(model, **fields)

        def recipe(name: str, *models: str) -> Any:
            return watch(
                name,
                "release",  # a renamed kit repository files nothing
                entity=f"recipe/example/{name}",
                provider="github",
                models=tuple(f"model/example/{model}" for model in models),
            )

        watches = [
            watch("weights-a", "weights"),
            watch("weights-b", "weights"),
            watch("release", "release", provider="github"),
            watch("squashed", "squashed"),
            watch("squashed-files", "squashed"),
            watch("squashed-newer", "squashed", pinned_revision=NEWHEAD),
            watch("away", "away"),  # may be private: no finding
            recipe("one", "weights-a", "squashed-files"),
            recipe("two", "weights-b", "release", "away"),
        ]
        observed = [drift_observe.observe(w, client) for w in watches]  # pyright: ignore[reportArgumentType]
        found = drift_signals.model_source_findings(observed, watches)
        assert [
            (f.dedupe_key, f.linked_repo, f.linked_commit, f.recipe_slugs)
            for f in found
        ] == [
            (
                "renamed:example/weights:new/weights",
                "new/weights",
                None,
                ["one", "two"],
            ),
            (
                "renamed:example/release:new/release",
                "new/release",
                None,
                ["two"],
            ),
            (
                f"pin-gone:example/squashed:{PINNED}",
                "example/squashed",
                OBSERVED,
                ["one"],
            ),
            (
                f"pin-gone:example/squashed:{NEWHEAD}",
                "example/squashed",
                OBSERVED,
                [],
            ),
        ]

    def test_bad_creator_display_is_a_signal_error_not_a_lost_scan(self) -> None:
        root = self._scan_root("xx")
        (root / "display/creators/xx.json").write_text('{"extra": 1}')
        readme = base64.b64encode(MIA_BANNER.encode()).decode()
        client = QuietClient(
            {f"{API}/repos/{MIA_OLD}/readme?ref={OBSERVED}": {"content": readme}},
            {MIA_OLD: head_facts(MIA_OLD, OBSERVED)},
        )
        signals = drift_signals.scan_creator_signals(root, self.watches, client, NOW)  # pyright: ignore[reportArgumentType]
        assert [f.kind for f in signals.findings] == ["supersession"]
        assert "display/creators" in [e.subject for e in signals.signal_errors]

    def test_detail_cannot_close_the_issue_fence(self) -> None:
        finding = drift_signals._finding(
            "supersession", "a/b", "a/c", source_repo="a/b", source_commit=PINNED,
            linked_commit=None, recipe_slugs=[], matched_family=None, detail="x ``` y",
        )  # fmt: skip
        assert "```" not in finding.detail


KIT = "creator/qwen-kit"
NEWER = "c" * 40


def _tree(*entries: tuple[str, str, str]) -> dict[str, Any]:
    return {"tree": [{"path": p, "type": t, "sha": sha} for p, t, sha in entries]}


def _match(
    target: dict[str, str],
    pins: dict[str, dict[str, str] | None],
    head: str = OBSERVED,
    kit: Any = None,
) -> Any:
    return drift_kit_moves.match_kit_move(
        kit or drift_kit_moves.KitPins(KIT, {pin: set() for pin in pins}),
        head,
        target,
        pins,
        ["r"],
    )


class KitMoveTests(unittest.TestCase):
    def test_deployment_files_are_spark_launch_paths(self) -> None:
        for path, expected in (
            ("launch/tensorfold.sh", True),
            ("launch/tensorfold.env.example", True),
            ("launch/qwen4-tensorfold.service", True),
            ("tensorfold/patches/mxfp8-head-hc.diff", True),
            ("recipes/llm/new-model-vllm.yaml", True),
            ("models/q/dgx-spark-2gpu/linux/vllm/recipe.yaml", True),
            ("scripts/config.sh", True),
            ("serve_qwen.py", True),
            ("Dockerfile.sglang", True),
            (".sparkrun/registry.yaml", True),
            (".env.example", True),
            (".agents/skills/local-ai-recipe/agents/openai.yaml", False),
            (".cursor/skills/verify/run.sh", False),
            ("README.md", False),
            ("LICENSE", False),
            ("bench/results/ab_tf_fast.json", False),
            ("tensorfold/raw/perf_best2.json", False),
            ("tensorfold/logs/sweep5.tsv", False),
            ("tensorfold/results/run.sh", False),
            ("tensorfold/mx8_convert.py", False),
            ("docs/setup.sh", False),
            ("experiments/candidate-77/vllm/0870-x.patch", False),
            ("qualification/windows/bounded/serve.sh", False),
            ("monitoring/flare-alerts.yml", False),
            ("receipts/run.sh", False),
            ("systemd/flare.service", False),
            ("scripts/port.sh", False),
            ("scripts/port_test.sh", False),
            ("models/q/dgx-spark/linux/vllm/performance.yaml", False),
            ("glm/rtx-pro-6000/1x/exlr8-tessera/recipe.toml", False),
            ("models/q/geforce-rtx/linux/vllm/recipe.yaml", False),
            ("models/q/dgx-station-2gpu/linux/vllm/recipe.yaml", False),
            ("qwen/mac-studio/1x/recipe.toml", False),
            ("qwen/cpu-arm64/1x/recipe.toml", False),
            ("qwen/cpu-x86-64/1x/recipe.toml", False),
            ("qwen/strix-halo/1x/recipe.toml", False),
            ("qwen/v100/4x/exlr8-tessera/recipe.toml", False),
            ("nvidia/station-vllm/assets/run.sh", False),
            ("models/q/rtx-spark/linux/vllm/recipe.yaml", True),
            ("models/q/rtx-spark/windows/llama.cpp/recipe.yaml", False),
        ):
            with self.subTest(path=path):
                assert drift_kit_moves.deployment_file(path) is expected

    def test_files_no_pin_carries_and_what_adapters_use_are_judged(self) -> None:
        kit = drift_kit_moves.KitPins(
            KIT,
            {
                PINNED: {"launch/standard.sh"},
                NEWER: {
                    "launch/context.sh",
                    "compose.yaml",
                    "launch/gone.sh",
                    "tier/performance.yaml",  # noise, but an adapter vendors it
                },
            },
        )
        old = {
            "launch/serve.sh": "1",
            "launch/context.sh": "2",
            "launch/gone.sh": "9",
            "launch/standard.sh": "s1",
            "tier/performance.yaml": "a",
        }
        new = {
            **old,
            "launch/between.sh": "3",
            "launch/later.sh": "l1",
            "launch/standard.sh": "s2",
            "compose.yaml": "7",
        }
        target = {
            "launch/serve.sh": "1",  # unchanged, or only its mode changed
            "launch/context.sh": "4",  # changed under an adapter that vendors it
            "launch/between.sh": "3",  # added before the newer pin: judged there
            "launch/later.sh": "l2",  # changed after every pin
            # The older pin's adapter uses it: the newer pin carrying it is no cover.
            "launch/standard.sh": "s2",
            "compose.yaml": "7",  # carried as-is by the pin that uses it
            "launch/tier.sh": "5",  # a tier added after every pin
            "bench/results/x.json": "6",
            "README.md": "8",
            "tier/performance.yaml": "b",
        }
        found = _match(target, {PINNED: old, NEWER: new}, kit=kit)
        assert found is not None
        assert (found.kind, found.label) == ("kit-moved", "upstream-kit-moved")
        assert found.linked_commit == OBSERVED
        assert found.changed_files == [
            "modified launch/context.sh (an adapter uses it)",
            "modified launch/standard.sh (an adapter uses it)",
            "modified tier/performance.yaml (an adapter uses it)",
            "removed launch/gone.sh (an adapter uses it)",
            "modified launch/later.sh",
            "added launch/tier.sh",
        ]
        assert found.dedupe_key.startswith(f"kit-moved:{KIT}@".lower())
        assert (
            drift_issues.parse_issue_body(
                f"```json\n{found.model_dump_json(indent=2)}\n```"
            )
            == found
        )
        # Nothing judged differs: no finding.
        assert (
            _match({**new, "README.md": "8"}, {PINNED: new, NEWER: new}, kit=kit)
            is None
        )
        # The newer pin is the head and the older pin's inputs are unchanged.
        head = {**new, "launch/standard.sh": "s1"}
        assert _match(head, {PINNED: old, NEWER: head}, kit=kit) is None
        # A pin covers only the directories its adapters use.
        scoped = drift_kit_moves.KitPins(KIT, {PINNED: set(), NEWER: {"a/x.sh"}})
        pin = {"a/x.sh": "1"}
        head = {**pin, "a/y.sh": "2", "b/new.sh": "3"}
        found = _match(head, {PINNED: pin, NEWER: head}, kit=scoped)
        assert found is not None
        assert found.changed_files == ["added b/new.sh"]
        # A copied README does not make its directory judged.
        readme = drift_kit_moves.KitPins(KIT, {PINNED: set(), NEWER: {"README.md"}})
        found = _match(
            {"new.sh": "1"}, {PINNED: {}, NEWER: {"new.sh": "1"}}, kit=readme
        )
        assert found is not None
        assert found.changed_files == ["added new.sh"]

    def test_a_whole_kit_pin_covers_its_whole_tree(self) -> None:
        pin = {"scripts/vllm.sh": "1"}
        head = {**pin, "configs/a.env.example": "2", "rdma/Makefile": "3"}
        kit = drift_kit_moves.KitPins(
            KIT, {PINNED: {"scripts/vllm.sh"}, NEWER: set()}, whole={NEWER}
        )
        assert _match(head, {PINNED: pin, NEWER: head}, kit=kit) is None
        moved = {**head, "rdma/Makefile": "4"}
        found = _match(moved, {PINNED: pin, NEWER: head}, kit=kit)
        assert found is not None
        assert found.changed_files == ["modified rdma/Makefile"]

    def test_key_follows_the_flagged_content_not_the_head(self) -> None:
        pin = {"launch/context.sh": "1", "README.md": "2"}

        def key(target: dict[str, str], head: str = OBSERVED) -> str | None:
            found = _match(target, {PINNED: pin}, head)
            return None if found is None else found.dedupe_key

        tier = {**pin, "launch/tensorfold.sh": "4"}
        first = key(tier)
        assert first is not None
        assert key({**tier, "README.md": "9"}, NEWER) == first
        assert key({**pin, "launch/tensorfold.sh": "5"}) != first
        assert key({**tier, "launch/serve.service": "6"}) != first
        assert key({**pin, "README.md": "3"}) is None

    def test_a_lost_pin_counts_every_deployment_file_as_added(self) -> None:
        target = {"start.sh": "1", "README.md": "2", "docs/x.sh": "3"}
        found = _match(target, {PINNED: None})
        assert found is not None
        assert found.changed_files == ["added start.sh"]
        assert found.source_commit == PINNED
        assert _match(target, {PINNED: None}, NEWER).dedupe_key == found.dedupe_key

    def test_readme_lines_the_target_added(self) -> None:
        assert drift_kit_moves.readme_added(
            "# Qwen 4\n\n  # Old\nDefault: `tensorfold.sh`\n# Qwen 4\n", ["# Old\n"]
        ) == ["# Qwen 4", "Default: `tensorfold.sh`"]

    def test_vendored_copies_count_under_their_upstream_names(self) -> None:
        root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, root, ignore_errors=True)
        adapter = root / "adapters" / "kit"
        adapter.mkdir(parents=True)
        (adapter / "Dockerfile").write_text("FROM x\n")
        (adapter / "kit-lock.json").write_text(
            json.dumps({"kit": {"repo": KIT, "commit": PINNED}})
        )
        for name in ("upstream-launch.sh", "entrypoint.sh", "upstream-start.sh"):
            (adapter / name).write_text("#!/bin/sh\n")
        (adapter / "vendored-upstream.json").write_text(
            json.dumps(
                {
                    "source": {"repo": KIT, "commit": PINNED},
                    "renamed": {
                        "upstream-launch.sh": "recipe/launch.sh",
                        "entrypoint.sh": "model/1x/entrypoint.sh",
                    },
                }
            )
        )
        kits, errors = drift_kit_moves.adapter_kits(root)
        assert errors == []
        pin = {"recipe/launch.sh": "1", "model/1x/entrypoint.sh": "2", "start.sh": "3"}
        found = _match(
            {**pin, "recipe/launch.sh": "4", "entrypoint.sh": "5"},
            {PINNED: pin},
            kit=kits[KIT],
        )
        assert found is not None
        assert found.changed_files == [
            "modified recipe/launch.sh (an adapter uses it)",
            "added entrypoint.sh",
        ]

    def test_tier_dirs_vendored_without_a_kit_lock_are_carried_at_their_pin(
        self,
    ) -> None:
        root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, root, ignore_errors=True)
        locked = root / "adapters" / "locked"
        locked.mkdir(parents=True)
        (locked / "Dockerfile").write_text("FROM x\n")
        (locked / "kit-lock.json").write_text(
            json.dumps({"kit": {"repo": KIT, "commit": NEWER}})
        )
        tiers = root / "adapters" / "tiers"
        for tier in ("n", "s"):
            (tiers / f"yolo26{tier}").mkdir(parents=True)
            (tiers / f"yolo26{tier}" / "recipe.toml").write_text(tier)
        (tiers / "Dockerfile").write_text("FROM x\n")
        other = root / "adapters" / "other"
        other.mkdir()
        (other / "vendored-upstream.json").write_text(
            json.dumps({"source": {"repo": "creator/plain", "commit": PINNED}})
        )
        (tiers / "vendored-upstream.json").write_text(
            json.dumps({"source": {"repo": KIT, "commit": PINNED}})
        )
        kits, errors = drift_kit_moves.adapter_kits(root)
        assert errors == []
        assert "creator/plain" not in kits
        assert kits[KIT].pins[PINNED] == {"yolo26n/recipe.toml", "yolo26s/recipe.toml"}
        pin = {"yolo26n/recipe.toml": "1", "yolo26s/recipe.toml": "2"}
        assert _match(pin, {PINNED: pin, NEWER: {}}, kit=kits[KIT]) is None
        found = _match(
            {**pin, "yolo26s/recipe.toml": "3"}, {PINNED: pin, NEWER: {}}, kit=kits[KIT]
        )
        assert found is not None
        assert found.changed_files == [
            "modified yolo26s/recipe.toml (an adapter uses it)"
        ]

    def test_only_a_non_launch_script_no_adapter_names_is_no_tier(self) -> None:
        root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, root, ignore_errors=True)
        adapter = root / "adapters" / "kit"
        adapter.mkdir(parents=True)
        (adapter / "Dockerfile").write_text("# mirrors start.sh\nFROM x\n")
        (adapter / "kit-lock.json").write_text(
            json.dumps({"kit": {"repo": KIT, "commit": PINNED}})
        )
        kits, errors = drift_kit_moves.adapter_kits(root)
        assert errors == []
        pin = {"start.sh": "1"}
        launch = {
            "launch/serve.sh": "2",
            "sub/dir/launch.fragment.sh": "3",
            "scripts/x_tp2_launch.sh": "5",
        }
        found = _match({**pin, **launch}, {PINNED: pin}, kit=kits[KIT])
        assert found is not None
        assert found.changed_files == [
            "added launch/serve.sh",
            "added scripts/x_tp2_launch.sh",
            "added sub/dir/launch.fragment.sh",
        ]
        beside = drift_kit_moves.KitPins(
            KIT, {PINNED: {"lib/common.sh"}}, unrun=kits[KIT].unrun
        )
        used = {"lib/common.sh": "1", "lib/recipe.sh": "6"}
        found = _match(used, {PINNED: {"lib/common.sh": "1"}}, kit=beside)
        assert found is not None
        assert found.changed_files == ["added lib/recipe.sh"]
        tooling = {**pin, "tools/upstream/bisect13.sh": "4"}
        assert _match(tooling, {PINNED: pin}, kit=kits[KIT]) is None

    def test_only_an_uncited_whole_kit_adapter_pins_the_whole_tree(self) -> None:
        root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, root, ignore_errors=True)
        pins = {"uncited": (PINNED, ""), "cited": (NEWER, "/models/a")}
        for name, (commit, sub) in pins.items():
            adapter = root / "adapters" / name
            adapter.mkdir(parents=True)
            (adapter / "Dockerfile").write_text("FROM x\n")
            (adapter / "kit-lock.json").write_text(
                json.dumps({"kit": {"repo": KIT, "commit": commit}})
            )
            (adapter / "NOTICE").write_text(f"github.com/{KIT}/tree/{commit}{sub}\n")
            (adapter / "vendored-upstream.json").write_text(
                json.dumps({"kit": {"dependencies": {}, "whole": True}})
            )
        # The image labels name the kit as the adapter's own source: not a kit it copies.
        labelled = root / "adapters/labelled"
        shutil.copytree(root / "adapters/uncited", labelled)
        lock = json.dumps({"kit": {"repo": KIT, "commit": OBSERVED}})
        (labelled / "kit-lock.json").write_text(lock)
        (labelled / "Dockerfile").write_text(
            "FROM x\n"
            f'LABEL org.opencontainers.image.source="https://github.com/{KIT}" \\\n'
            f'  org.opencontainers.image.revision="{OBSERVED}"\n'
        )
        kits, errors = drift_kit_moves.adapter_kits(root)
        assert errors == []
        # Both cite their pin, but only the uncited one has the root as its scope.
        assert kits[KIT].whole == {PINNED}

    def test_scan_judges_every_kit_at_its_head_and_isolates_failures(self) -> None:
        root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, root, ignore_errors=True)
        kits = {
            "a": KIT,
            "b": "creator/gone",
            "c": "creator/same",
            # Pinned at a release that went stale: the head's changes still report.
            "d": "creator/released",
            "e": "creator/huge",  # a changed directory GitHub cuts
            "f": "creator/vast",  # one over the client's size bound
        }
        for name, repo in kits.items():
            adapter = root / "adapters" / name
            adapter.mkdir(parents=True)
            (adapter / "Dockerfile").write_text("FROM x\n")
            (adapter / "kit-lock.json").write_text(
                json.dumps({"kit": {"repo": repo, "commit": PINNED}})
            )
        observations = [
            drift_model.Observation(
                f"recipe/vonk-forge/{name}",
                "x.json",
                "github",
                repo,
                "default-branch",
                None,
                PINNED,
                None,
                PINNED if name == "c" else OBSERVED,
                None,
                None,
                None,
                "advanced",
                None,
            )
            for name, repo in kits.items()
        ]
        watches = [_watch("recipe/vonk-forge/qwen", KIT)]
        pin = _tree(("README.md", "blob", "r1"), ("start.sh", "blob", "1"))
        moved = _tree(
            ("README.md", "blob", "r2"),
            ("start.sh", "blob", "1"),
            ("launch", "tree", "L"),
            ("experiments", "tree", "X"),  # never read: it never runs
        )

        def kit(repo: str, launch: object) -> dict[str, object]:
            base = f"{API}/repos/{repo}"
            return {
                f"{base}/git/trees/{PINNED}": pin,
                f"{base}/git/trees/{OBSERVED}": moved,
                f"{base}/git/trees/L?recursive=1": launch,
                f"{base}/git/blobs/r1": {
                    "content": base64.b64encode(b"# Kit").decode()
                },
                f"{base}/git/blobs/r2": {
                    "content": base64.b64encode(b"# Kit\nDefault: tier.sh").decode()
                },
            }

        tier = _tree(("tier.sh", "blob", "2"))
        too_large = RuntimeError("provider response exceeds 4194304 bytes")
        too_large.__cause__ = ProviderTooLarge("too large")
        client = FakeClient(
            {
                **kit(KIT, tier),
                f"{API}/repos/creator/gone/git/trees/{OBSERVED}": RuntimeError(
                    "provider returned HTTP 500"
                ),
                **kit("creator/released", tier),
                **kit("creator/huge", {**tier, "truncated": True}),
                **kit("creator/vast", too_large),
            }
        )
        signals = drift_kit_moves.scan_kit_moves(root, observations, watches, client)
        assert [
            (f.source_repo, f.linked_commit, f.recipe_slugs, f.changed_files)
            for f in signals.findings
        ] == [
            ("creator/huge", OBSERVED, [], ["too large to list, review launch/"]),
            (KIT, OBSERVED, ["qwen"], ["added launch/tier.sh"]),
            ("creator/released", OBSERVED, [], ["added launch/tier.sh"]),
            ("creator/vast", OBSERVED, [], ["too large to list, review launch/"]),
        ]
        assert signals.findings[1].readme_added == ["Default: tier.sh"]
        assert [e.subject for e in signals.signal_errors] == ["creator/gone"]
        requested = [url for url, _ in client.requests]
        assert not any(
            "creator/same" in url or "releases" in url or "/X" in url
            for url in requested
        )

    def test_an_unlisted_directory_is_keyed_on_its_tree(self) -> None:
        pin = {"start.sh": "1"}

        def key(tree: str) -> str:
            found = drift_kit_moves.match_kit_move(
                drift_kit_moves.KitPins(KIT, {PINNED: set()}),
                OBSERVED,
                pin,
                {PINNED: pin},
                [],
                unlisted={"models": tree},
            )
            assert found is not None
            return found.dedupe_key

        assert key("t1") == key("t1")
        assert key("t1") != key("t2")


FAKE_GH = """#!{python}
import json, sys
state_path = {state!r}
state = json.load(open(state_path))
args = sys.argv[1:]
state["log"].append(args)

def flag(name):
    return args[args.index(name) + 1]

def save():
    json.dump(state, open(state_path, "w"))

if args[:2] == ["issue", "list"]:
    rows = [i for i in state["issues"] if flag("--label") in i["labels"]]
    print(json.dumps([{{k: i[k] for k in flag("--json").split(",")}} for i in rows]))
elif args[:2] == ["issue", "create"]:
    if "failme" in flag("--title"):
        save()
        sys.exit("refused")
    state["issues"].append({{"number": len(state["issues"]) + 1, "state": "OPEN",
        "title": flag("--title"), "body": flag("--body"), "labels": [flag("--label")]}})
elif args[:2] == ["issue", "edit"]:
    for i in state["issues"]:
        if str(i["number"]) == args[2]:
            i["body"] = flag("--body")
            if "--title" in args:
                i["title"] = flag("--title")
save()
"""


def test_an_annotation_stays_one_line(capsys: pytest.CaptureFixture[str]) -> None:
    drift_issues.warn("50%\r\nsecond")
    assert capsys.readouterr().out == "::warning::50%25%0D%0Asecond\n"


class IssueWritingTests(unittest.TestCase):
    def _finding(self, kind: str, source: str, linked: str) -> Any:
        return drift_signals._finding(
            kind, source, linked, source_repo=source if kind == "supersession" else None,  # pyright: ignore[reportArgumentType]
            source_commit=None, linked_commit=None, recipe_slugs=["r"], matched_family=None,
            detail="d",
        )  # fmt: skip

    def _issue(
        self, number: int, finding: Any, state: str = "OPEN"
    ) -> dict[str, object]:
        return {
            "number": number,
            "state": state,
            "title": f"[{finding.label}] {finding.dedupe_key}",
            "body": f"```json\n{finding.model_dump_json()}\n```",
            "labels": [finding.label],
        }

    def test_create_refresh_skip_closed_isolate_failure_and_never_close(self) -> None:
        fresh = self._finding("supersession", "o/fresh", "o/next")
        open_one = self._finding("supersession", "o/open", "o/next")
        closed = self._finding("supersession", "o/closed", "o/next")
        refused = self._finding("new-repo", "o", "o/failme")
        directory = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, directory, ignore_errors=True)
        state_path = directory / "state.json"
        state_path.write_text(
            json.dumps(
                {
                    "log": [],
                    "issues": [
                        self._issue(1, open_one),
                        self._issue(2, closed, "CLOSED"),
                    ],
                }
            )
        )
        gh = directory / "gh"
        gh.write_text(FAKE_GH.format(python=sys.executable, state=str(state_path)))
        gh.chmod(0o755)
        signals = drift_model.CreatorSignals(
            findings=[fresh, open_one, closed, refused],
        )
        with mock.patch.dict(
            "os.environ", {"PATH": f"{directory}:{os.environ['PATH']}"}
        ):
            failures = drift_issues.file_issues(signals)
        state = json.loads(state_path.read_text())
        assert failures == 1
        by_title = {i["title"]: i for i in state["issues"]}
        created = by_title[f"[upstream-superseded] {fresh.dedupe_key}"]
        assert f"<!-- dedupe-key: {fresh.dedupe_key} -->" in created["body"]
        assert drift_issues.parse_issue_body(created["body"]) == fresh
        assert (
            by_title[f"[upstream-superseded] {open_one.dedupe_key}"]["state"] == "OPEN"
        )
        assert (
            "dedupe-key"
            in by_title[f"[upstream-superseded] {open_one.dedupe_key}"]["body"]
        )
        assert (
            by_title[f"[upstream-superseded] {closed.dedupe_key}"]["state"] == "CLOSED"
        )
        assert f"[upstream-new-repo] {refused.dedupe_key}" not in by_title
        assert "close" not in [call[1] for call in state["log"] if call[0] == "issue"]
        assert (
            sum(1 for call in state["log"] if call[:2] == ["issue", "create"]) == 2
        )  # the refused write did not stop the fresh one

    def test_a_kit_move_updates_its_open_issue_and_refiles_after_close(self) -> None:
        def move(digest: str, repo: str = "o/kit") -> Any:
            return drift_model.CreatorFinding(
                kind="kit-moved", label="upstream-kit-moved", dedupe_key=f"kit-moved:{repo}@{digest}",
                source_repo=repo, source_commit=PINNED, linked_repo=repo,
                linked_commit=OBSERVED, recipe_slugs=["r"], matched_family=None,
                detail="d", changed_files=["added launch/tf.sh"],
            )  # fmt: skip

        directory = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, directory, ignore_errors=True)
        state_path = directory / "state.json"
        state_path.write_text(
            json.dumps(
                {
                    "log": [],
                    "issues": [
                        self._issue(1, move("old")),
                        self._issue(2, move("closed", "o/shut"), "CLOSED"),
                        self._issue(3, move("old", "o/kit-2")),
                    ],
                }
            )
        )
        gh = directory / "gh"
        gh.write_text(FAKE_GH.format(python=sys.executable, state=str(state_path)))
        gh.chmod(0o755)
        signals = drift_model.CreatorSignals(
            findings=[move("new"), move("next", "o/shut")]
        )
        with mock.patch.dict(
            "os.environ", {"PATH": f"{directory}:{os.environ['PATH']}"}
        ):
            assert drift_issues.file_issues(signals) == 0
            assert drift_issues.file_issues(signals) == 0  # unchanged: nothing to edit
        state = json.loads(state_path.read_text())
        assert sum(call[:2] == ["issue", "edit"] for call in state["log"]) == 1
        by_number = {i["number"]: i for i in state["issues"]}
        assert by_number[1]["title"] == "[upstream-kit-moved] kit-moved:o/kit@new"
        assert drift_issues.parse_issue_body(by_number[1]["body"]) == move("new")
        assert by_number[2]["state"] == "CLOSED"
        assert by_number[3]["title"].endswith("kit-moved:o/kit-2@old")
        assert by_number[4]["title"] == "[upstream-kit-moved] kit-moved:o/shut@next"
        assert len(state["issues"]) == 4

    def test_a_kit_move_refiles_only_a_file_no_closed_issue_judged(self) -> None:
        head = {"launch/tf.sh": "1", "scripts/bisect.sh": "1"}

        def move(
            target: dict[str, str], waived: str = "", pin: str = "0", pins: int = 2
        ) -> Any:
            commits = [PINNED, NEWER][:pins]
            kit = drift_kit_moves.KitPins(
                KIT, {c: set() for c in commits}, unrun=lambda path: path == waived
            )
            files: dict[str, dict[str, str] | None] = {
                c: dict.fromkeys(head, pin) for c in commits
            }
            return _match(target, files, kit=kit)

        closed = move(head)
        # One of two pins with the same blobs went away: nothing new was judged.
        fewer_pins = move(head, pins=1)
        # Same commits, a rule that now waives the script: fewer files, a new key.
        narrower = move(head, "scripts/bisect.sh")
        changed = move({**head, "launch/tf.sh": "2"}, "scripts/bisect.sh")
        # Our pin moved on, the creator reverted to the judged blobs: the same key.
        reverted = move(head, pin="2")
        assert narrower.dedupe_key != closed.dedupe_key
        assert reverted.dedupe_key == closed.dedupe_key
        directory = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, directory, ignore_errors=True)
        state_path = directory / "state.json"
        state_path.write_text(
            json.dumps({"log": [], "issues": [self._issue(1, closed, "CLOSED")]})
        )
        gh = directory / "gh"
        gh.write_text(FAKE_GH.format(python=sys.executable, state=str(state_path)))
        gh.chmod(0o755)
        signals = drift_model.CreatorSignals(
            findings=[narrower, fewer_pins, reverted, changed]
        )
        with mock.patch.dict(
            "os.environ", {"PATH": f"{directory}:{os.environ['PATH']}"}
        ):
            assert drift_issues.file_issues(signals) == 0
        written = [  # created, then retitled by the next finding of the kit
            call[call.index("--title") + 1]
            for call in json.loads(state_path.read_text())["log"]
            if call[:1] == ["issue"] and "--title" in call
        ]
        assert written == [
            f"[upstream-kit-moved] {f.dedupe_key}" for f in (reverted, changed)
        ]


if __name__ == "__main__":
    unittest.main()


def test_every_github_account_a_recipe_comes_from_is_followed() -> None:
    """A creator we carry is scanned for new repositories: the followed accounts come
    from the creator displays, so a recipe's source account without one fails here."""

    followed = {owner.lower() for owner in drift_signals._creator_owners(ROOT)}
    missing: dict[str, str] = {}
    for path in sorted((ROOT / "recipes").glob("*.json")):
        reference = documents.recipe(path.stem, ROOT).provenance.source_reference
        owner = source_owner(reference or "")
        if owner and owner.startswith("github.com/"):
            account = owner.removeprefix("github.com/")
            if account not in followed:
                missing.setdefault(account, path.name)
    assert not missing, f"source accounts with no display/creators owner: {missing}"

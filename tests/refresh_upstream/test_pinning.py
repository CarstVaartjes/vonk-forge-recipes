"""Refresh-upstream tests: pinning."""

from __future__ import annotations

import json
import tempfile
import unittest
from dataclasses import replace
from email.message import Message
from pathlib import Path
from types import SimpleNamespace
from typing import ClassVar
from unittest.mock import patch
from urllib.error import HTTPError

import pytest
from refresh_helpers import NEW, OLD, classify, comparison, head_facts, model_with

from recipe_tooling import github_facts
from recipe_tooling.refresh_upstream import catalog_view as refresh_catalog_view
from recipe_tooling.refresh_upstream import classification as refresh_classification
from recipe_tooling.refresh_upstream import http as refresh_http
from recipe_tooling.refresh_upstream import items as refresh_items
from recipe_tooling.refresh_upstream import model as refresh_model
from recipe_tooling.refresh_upstream import pinning as refresh_pinning
from recipe_tooling.refresh_upstream import render as refresh_render
from recipe_tooling.upstream_http import UpstreamBusy, UpstreamUnavailable


class PinningRuleTests(unittest.TestCase):
    def test_newest_plain_version_tag_wins(self) -> None:
        tags = [
            {"name": n} for n in ("v1.9.0", "v1.10.0", "v1.10.0-rc1", "nightly", "v0.3")
        ]
        assert refresh_pinning.pick_version_tag(tags)["name"] == "v1.10.0"  # pyright: ignore[reportOptionalSubscript]

    def test_no_version_tag_means_follow_the_head(self) -> None:
        assert (
            refresh_pinning.pick_version_tag([{"name": "latest"}, {"name": "x"}])
            is None
        )


class ResolveGitHubTests(unittest.TestCase):
    def resolve(self, facts):
        http = type("Facts", (), {"repo_facts": staticmethod(lambda _r: facts)})()
        target = refresh_pinning.resolve_github(http, "o/r")  # pyright: ignore[reportArgumentType]
        return target.sha, target.ref

    def test_the_latest_release_then_the_newest_version_tag_then_the_head(self) -> None:
        assert self.resolve(head_facts("o/r", NEW, release=("v2.0", OLD))) == (
            OLD,
            "v2.0",
        )
        tags = (("nightly", "c" * 40), ("v1.9", "d" * 40), ("v1.10", OLD))
        assert self.resolve(head_facts("o/r", NEW, tags=tags)) == (OLD, "v1.10")
        assert self.resolve(head_facts("o/r", NEW)) == (NEW, None)


def test_an_unreadable_recipe_is_left_out_of_the_prefetch_not_the_run() -> None:
    catalog = refresh_catalog_view.Catalog(
        Path(tempfile.gettempdir()),
        recipes={
            "broken": {"provenance": {}},  # no execution: its own assessment reports it
            "fine": {
                "provenance": {
                    "source_reference": f"https://github.com/o/r/tree/{OLD}"
                },
                "execution": {"build": {"context": {"path": "missing"}}},
            },
        },
    )
    assert refresh_catalog_view.github_repositories(catalog) == {"o/r"}


class Answer:
    """A provider's 200 JSON answer with an ETag."""

    status = 200

    def __init__(self, document) -> None:
        self.document = document
        self.headers = Message()
        self.headers["ETag"] = "e"

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def read(self, *_size):
        return json.dumps(self.document).encode()


class MainMoved(refresh_http.Http):
    """The refresh's client, with a resolver that says ``main`` is at ``NEW``."""

    def huggingface_commit(self, repo: str) -> str | None:
        return NEW


class ResolveHuggingFaceTests(unittest.TestCase):
    class FakeHttp:
        def __init__(self, resolved: str | None) -> None:
            self.resolved = resolved
            self.asked: list[str] = []

        def huggingface_commit(self, _repo: str) -> str | None:
            return self.resolved

        def json(self, url: str, _provider: str, *, anonymous: bool = False):
            self.asked.append(url)
            return {
                "sha": NEW,
                "private": False,
                "lastModified": "2026-12-01T00:00:00Z",
            }

    def collect(self, http):
        model = model_with(("model.safetensors",))
        model["identity"]["slug"] = "m"
        model["source"] = {"repository": "https://huggingface.co/o/m", "revision": OLD}
        recipe = {
            "identity": {"slug": "recipe"},
            "models": [{"model": {"slug": "m"}}],
            "execution": {"build": {"context": {"path": "missing-context"}}},
        }
        with tempfile.TemporaryDirectory() as root:
            catalog = refresh_catalog_view.Catalog(
                Path(root), recipes={"recipe": recipe}, models={"m": model}
            )
            return refresh_items.collect_items(
                catalog,
                "recipe",
                http,
                lambda _p, r: refresh_pinning.resolve_huggingface(http, r),
            )

    def test_an_unmoved_public_model_never_asks_the_api(self) -> None:
        http = self.FakeHttp(OLD)
        assert not self.collect(http).items
        assert http.asked == []

    def test_a_model_that_stays_moved_asks_only_its_branch_list_again(self) -> None:
        refs = "https://huggingface.co/api/models/o/m/refs"
        answers = {
            f"https://huggingface.co/api/models/o/m/revision/{NEW}": {
                "sha": NEW,
                "lastModified": "2026-12-01T00:00:00Z",
            },
            refs: {"branches": [{"name": "main", "targetCommit": NEW}]},
            f"https://huggingface.co/api/models/o/m/commits/{NEW}?p=0": [
                {"id": NEW},
                {"id": OLD},
            ],
        }

        def run(cache: Path) -> tuple[list[tuple[str, str]], list[str]]:
            asked: list[str] = []

            def opener(request, timeout):
                asked.append(request.full_url)
                if request.get_header("If-none-match"):
                    raise HTTPError(request.full_url, 304, "same", Message(), None)
                return Answer(answers[request.full_url])

            http = MainMoved(github_token=None, hf_token=None, cache_path=cache)
            http.client.opener = opener
            items = self.collect(http).items
            http.save(complete=True)
            return [(i.target.sha, i.target.date) for i in items], asked

        with tempfile.TemporaryDirectory() as root:
            cache = Path(root) / "cache.json"
            first, _ = run(cache)
            again, asked = run(cache)
        assert first == again == [(NEW, "2026-12-01")]
        assert asked == [refs]  # the commit's date and history are kept for good


class BranchHead:
    """The run's facts of a live repository: its default-branch head."""

    def __init__(self, head: str) -> None:
        self.head = head

    def repo_facts(self, repo: str):
        assert repo == "example/recipe", repo
        return head_facts(repo, self.head)


class NeverDowngradeTests(unittest.TestCase):
    def collect(
        self, status: str, http: object = None, *then: str, version: str = "1.0.0"
    ):
        catalog = refresh_catalog_view.Catalog(
            Path(tempfile.gettempdir()),
            recipes={
                "recipe": {
                    "identity": {"slug": "recipe"},
                    "provenance": {
                        "attribution": ["Example"],
                        "source_reference": f"https://github.com/example/recipe/tree/{OLD}",
                    },
                    "release": {"version": version, "released_at": "2026-01-01"},
                    "models": [],
                    "execution": {"build": {"context": {"path": "missing"}}},
                }
            },
        )
        target = refresh_model.Target(
            "github", "example/recipe", NEW, "2026-09-30", "v2.0.0", "2.0.0", "u"
        )
        with patch(
            "recipe_tooling.refresh_upstream.items.compare_commits",
            side_effect=[
                refresh_model.Comparison(s, [], [], False, "u") for s in (status, *then)
            ],
        ):
            return refresh_items.collect_items(
                catalog,
                "recipe",
                http or object(),  # pyright: ignore[reportArgumentType]
                lambda _p, _r: target,
            )

    def test_pin_past_a_stale_release_follows_the_branch_head(self) -> None:
        # #3584/#3587: a release 129 commits behind the pin made the pin look current.
        result = self.collect("behind", BranchHead("a" * 40), "ahead")
        assert [(i.target.sha, i.target.ref) for i in result.items] == [
            ("a" * 40, None)
        ]
        assert not result.reasons
        at_head = self.collect("behind", BranchHead(OLD))
        assert not at_head.drifted
        assert not at_head.reasons

    def test_a_recipe_at_a_series_tag_follows_the_next_tag_not_the_head(self) -> None:
        # The newest is the tag with the newest commit: 0104 follows 1221 at new year.
        def collect(*tags: tuple[str, str, str]):
            facts = replace(
                head_facts("example/recipe", "a" * 40),
                tags=tuple(
                    (name, github_facts.Commit(sha, date)) for name, sha, date in tags
                ),
            )
            http = SimpleNamespace(repo_facts=lambda _repo: facts)
            status = "ahead" if len(tags) > 2 else "behind"
            return self.collect("behind", http, status, version="kit-1221").items

        old = ("kit-1214", "c" * 40, "2026-12-14T00:00:00Z")
        ours = ("kit-1221", "d" * 40, "2026-12-21T00:00:00Z")
        assert not collect(old, ours)
        (item,) = collect(old, ours, ("kit-0104", "e" * 40, "2027-01-04T00:00:00Z"))
        assert (item.target.sha, item.target.version) == ("e" * 40, "kit-0104")

    def test_pin_after_a_release_branch_cut_follows_the_head(self) -> None:
        # A release cut from a release branch, our pin on main after it: diverged and
        # newer, so the head is the target, as for a release behind the pin.
        with patch(
            "recipe_tooling.refresh_upstream.items.pin_is_newer_by_date",
            return_value=True,
        ):
            result = self.collect("diverged", BranchHead("a" * 40), "ahead")
        assert [i.target.sha for i in result.items] == ["a" * 40]

    def test_an_unresolvable_head_is_unreachable_not_current(self) -> None:
        def down(repo: str):
            raise RuntimeError(f"GitHub GraphQL gave no answer for {repo}")

        http = type("Down", (), {"repo_facts": staticmethod(down)})()
        result = self.collect("behind", http)
        assert not result.items
        assert len(result.unreachable) == 1

    def test_release_ahead_of_pin_is_refreshed(self) -> None:
        result = self.collect("ahead")
        assert len(result.items) == 1
        assert result.items[0].comparison.status == "ahead"  # pyright: ignore[reportOptionalMemberAccess]
        assert classify(result.items[0].comparison) == []

    def test_diverged_history_needs_review(self) -> None:
        with patch(
            "recipe_tooling.refresh_upstream.items.pin_is_newer_by_date",
            return_value=False,
        ):
            result = self.collect("diverged")
        assert len(result.items) == 1
        assert classify(result.items[0].comparison)


class ReleaseTests(unittest.TestCase):
    recipe: ClassVar[dict[str, object]] = {
        "release": {"version": "1.0.0", "released_at": "2026-06-01"}
    }

    def item(self, version=None, date="2026-09-01", kind="source"):
        target = refresh_model.Target("github", "o/r", NEW, date, None, version, "u")
        return refresh_model.Item(kind, "github", "o/r", OLD, target)

    def test_upstream_version_and_date_when_published(self) -> None:
        assert refresh_classification.released(self.recipe, [self.item("2.4.1")]) == (
            "2.4.1",
            "2026-09-01",
        )

    def test_own_version_is_bumped_when_upstream_has_none(self) -> None:
        assert refresh_classification.released(self.recipe, [self.item()]) == (
            "1.0.1",
            "2026-09-01",
        )

    def test_invalid_upstream_spelling_falls_back_to_own_version(self) -> None:
        assert (
            refresh_classification.released(self.recipe, [self.item("1.6 beta")])[0]
            == "1.0.1"
        )


class DivergedReleaseTests(unittest.TestCase):
    class FakeHttp:
        def __init__(self, pin: str, release: str) -> None:
            self.dates = {OLD: pin, NEW: release}

        def github(self, path: str):
            return {
                "commit": {"committer": {"date": self.dates[path.rsplit("/", 1)[1]]}}
            }

    def test_pin_on_main_newer_than_release_branch_commit(self) -> None:
        # #485: pin b9ce4b69 on main (1.3.0rc13) against release 1.2.1 on a release branch.
        http = self.FakeHttp("2026-09-01T00:00:00Z", "2026-04-20T00:00:00Z")
        assert refresh_items.pin_is_newer_by_date(http, "o/r", OLD, NEW)  # pyright: ignore[reportArgumentType]

    def test_release_newer_than_pin_is_not_current(self) -> None:
        http = self.FakeHttp("2026-04-01T00:00:00Z", "2026-04-20T00:00:00Z")
        assert not refresh_items.pin_is_newer_by_date(http, "o/r", OLD, NEW)  # pyright: ignore[reportArgumentType]

    def test_unreadable_dates_are_not_current(self) -> None:
        assert not refresh_items.pin_is_newer_by_date(object(), "o/r", OLD, NEW)  # pyright: ignore[reportArgumentType]

    def test_an_unanswered_provider_makes_the_item_unreachable_not_a_decision(
        self,
    ) -> None:
        for fault in (
            UpstreamBusy("api.github.com is rate limited; not checked this run"),
            UpstreamUnavailable("provider returned HTTP 502"),
        ):
            with self.subTest(fault=type(fault).__name__):

                def unanswered(_path: str, fault: Exception = fault, **_options):
                    raise fault

                http = type("Unanswered", (), {"github": staticmethod(unanswered)})()
                with pytest.raises(type(fault)):
                    refresh_items.pin_is_newer_by_date(http, "o/r", OLD, NEW)  # pyright: ignore[reportArgumentType]
                with pytest.raises(type(fault)):
                    refresh_items.commit_on_github(http, "o/r", OLD)  # pyright: ignore[reportArgumentType]
                with patch(
                    "recipe_tooling.refresh_upstream.items.pin_is_newer_by_date",
                    side_effect=fault,
                ):
                    result = NeverDowngradeTests().collect("diverged")
                assert not result.items
                assert result.reasons == []
                assert len(result.unreachable) == 1

    def test_image_wrapper_diverged_release_behind_pin_is_current(self) -> None:
        collector = NeverDowngradeTests()
        with patch(
            "recipe_tooling.refresh_upstream.items.pin_is_newer_by_date",
            return_value=True,
        ):
            assert not collector.collect("diverged", BranchHead(OLD)).drifted
        with patch(
            "recipe_tooling.refresh_upstream.items.pin_is_newer_by_date",
            return_value=False,
        ):
            assert len(collector.collect("diverged").items) == 1


class BranchFollowingTests(unittest.TestCase):
    """A pin on a non-default branch is compared with that branch, not the default."""

    BRANCH_HEAD = "b" * 40
    MAIN_HEAD = "a" * 40

    def hf_catalog(self, root: str):
        model = model_with(("model.safetensors",))
        model["identity"]["slug"] = "branch-model"
        model["source"] = {
            "repository": "https://huggingface.co/example/model",
            "revision": OLD,
        }
        recipe = {
            "identity": {"slug": "recipe"},
            "models": [{"model": {"slug": "branch-model"}}],
            "execution": {"build": {"context": {"path": "missing-context"}}},
        }
        return refresh_catalog_view.Catalog(
            Path(root), recipes={"recipe": recipe}, models={"branch-model": model}
        )

    def hf_collect(self, branches, histories):
        class FakeHttp:
            def json(self, url, _provider, *, anonymous=False):
                if url.endswith("/refs"):
                    return {"branches": branches}
                head = url.split("/commits/")[1].split("?")[0]
                return histories[head]

        main = refresh_model.Target(
            "huggingface",
            "example/model",
            self.MAIN_HEAD,
            "2026-09-30",
            None,
            None,
            "u",
            access_status="public",
        )
        with tempfile.TemporaryDirectory() as root:
            return refresh_items.collect_items(
                self.hf_catalog(root),
                "recipe",
                FakeHttp(),  # pyright: ignore[reportArgumentType]
                lambda _p, _r: main,
            )

    def test_huggingface_pin_at_the_head_of_a_per_bpw_branch_is_current(self) -> None:
        result = self.hf_collect(
            [
                {"name": "main", "targetCommit": self.MAIN_HEAD},
                {"name": "3.00bpw", "targetCommit": OLD},
            ],
            {},
        )
        assert not result.items
        assert not result.drifted

    def test_huggingface_branch_that_moved_ahead_is_the_target(self) -> None:
        result = self.hf_collect(
            [
                {"name": "main", "targetCommit": self.MAIN_HEAD},
                {"name": "3.00bpw", "targetCommit": self.BRANCH_HEAD},
                {"name": "2.00bpw", "targetCommit": "c" * 40},
            ],
            {
                self.MAIN_HEAD: [{"id": self.MAIN_HEAD}],
                self.BRANCH_HEAD: [
                    {"id": self.BRANCH_HEAD, "date": "2026-10-01T00:00:00.000Z"},
                    {"id": OLD},
                ],
                "c" * 40: [{"id": "c" * 40}],
            },
        )
        assert len(result.items) == 1
        assert result.items[0].target.sha == self.BRANCH_HEAD
        assert result.items[0].target.branch == "3.00bpw"

    def test_huggingface_pin_in_the_default_history_follows_the_default(self) -> None:
        result = self.hf_collect(
            [
                {"name": "main", "targetCommit": self.MAIN_HEAD},
                {"name": "other", "targetCommit": "c" * 40},
            ],
            {self.MAIN_HEAD: [{"id": self.MAIN_HEAD}, {"id": OLD}]},
        )
        assert len(result.items) == 1
        assert result.items[0].target.sha == self.MAIN_HEAD
        assert result.items[0].target.branch is None

    def github_collect(self, *, heads, branches, statuses):
        main_head = self.MAIN_HEAD

        class FakeHttp:
            def repo_facts(self, repo: str):
                return head_facts(repo, main_head)

            def github(self, path):
                if path.endswith("/branches-where-head"):
                    return [{"name": n} for n in heads]
                if path.startswith("repos/example/recipe/branches"):
                    return [{"name": n, "commit": {"sha": h}} for n, h in branches]
                if "/compare/" in path:
                    head = path.split("...")[1].split("?")[0]
                    return {"status": statuses[head], "ahead_by": 2}
                sha = path.rsplit("/", 1)[1]
                return {
                    "sha": sha,
                    "html_url": "u/" + sha,
                    "commit": {"committer": {"date": "2026-10-01T00:00:00Z"}},
                }

        catalog = refresh_catalog_view.Catalog(
            Path(tempfile.gettempdir()),
            recipes={
                "recipe": {
                    "identity": {"slug": "recipe"},
                    "provenance": {
                        "attribution": ["Example"],
                        "source_reference": f"https://github.com/example/recipe/tree/{OLD}",
                    },
                    "release": {"version": "1.0.0", "released_at": "2026-01-01"},
                    "models": [],
                    "execution": {"build": {"context": {"path": "missing"}}},
                }
            },
        )
        main = refresh_model.Target(
            "github", "example/recipe", self.MAIN_HEAD, "2026-09-30", None, None, "u"
        )
        with (
            patch(
                "recipe_tooling.refresh_upstream.items.compare_commits",
                side_effect=lambda _h, _r, _old, new: refresh_model.Comparison(
                    "diverged" if new == self.MAIN_HEAD else "ahead", [], [], False, "u"
                ),
            ),
            patch(
                "recipe_tooling.refresh_upstream.items.pin_is_newer_by_date",
                return_value=False,
            ),
        ):
            return refresh_items.collect_items(
                catalog,
                "recipe",
                FakeHttp(),  # pyright: ignore[reportArgumentType]
                lambda _p, _r: main,
            )

    def test_github_pin_at_the_head_of_a_feature_branch_is_current(self) -> None:
        result = self.github_collect(
            heads=["feature"],
            branches=[],
            statuses={self.MAIN_HEAD: "diverged"},
        )
        assert not result.items
        assert not result.drifted

    def test_github_feature_branch_that_moved_ahead_is_the_target(self) -> None:
        result = self.github_collect(
            heads=[],
            branches=[("main", self.MAIN_HEAD), ("feature", self.BRANCH_HEAD)],
            statuses={self.MAIN_HEAD: "diverged", self.BRANCH_HEAD: "ahead"},
        )
        assert len(result.items) == 1
        assert result.items[0].target.sha == self.BRANCH_HEAD
        assert result.items[0].target.branch == "feature"

    def test_github_pin_in_the_default_history_is_not_a_branch(self) -> None:
        result = self.github_collect(
            heads=[],
            branches=[("feature", self.BRANCH_HEAD)],
            statuses={self.MAIN_HEAD: "ahead", self.BRANCH_HEAD: "ahead"},
        )
        assert len(result.items) == 1
        assert result.items[0].target.branch is None


class ReleaseLineTests(unittest.TestCase):
    """An adapter that declares ``source.line`` follows the newest release in that line."""

    REPO = "example/engine"
    V066 = "6" * 40
    V109 = "9" * 40
    BETA = "b" * 40
    RELEASES: ClassVar[list[dict[str, object]]] = [
        {"tag_name": "v1.0.0-beta.5", "prerelease": True, "draft": False},
        {"tag_name": "v1.0.9", "prerelease": False, "draft": False},
        {"tag_name": "v0.60.1", "prerelease": False, "draft": False},
        {"tag_name": "v0.6.6", "prerelease": False, "draft": False, "body": "0.6.6"},
        {"tag_name": "v0.6.0", "prerelease": False, "draft": False},
    ]
    SHAS: ClassVar[dict[str, str]] = {
        "v1.0.9": V109,
        "v1.0.0-beta.5": BETA,
        "v0.6.6": V066,
        "v0.6.0": OLD,
        "v0.60.1": "a" * 40,
    }

    def collect(self, pin: str, line: str | None = "0.6"):
        releases, shas, repo = self.RELEASES, self.SHAS, self.REPO

        class FakeHttp:
            def repo_facts(self, name: str):
                latest = str(releases[1]["tag_name"])
                return head_facts(name, "e" * 40, release=(latest, shas[latest]))

            def github(self, path: str):
                if path == f"repos/{repo}/releases?per_page=100":
                    return releases
                ref = path.rsplit("/", 1)[1]
                return {
                    "sha": shas.get(ref, ref),
                    "html_url": "u/" + ref,
                    "commit": {"committer": {"date": "2026-10-06T00:00:00Z"}},
                }

        http = FakeHttp()
        with tempfile.TemporaryDirectory() as tmp:
            adapter = Path(tmp) / "adapter"
            adapter.mkdir()
            (adapter / "Dockerfile").write_text("FROM scratch\n")
            source = {"repo": repo, "commit": pin} | ({"line": line} if line else {})
            (adapter / "vendored-upstream.json").write_text(
                json.dumps({"ours": [], "source": source})
            )
            catalog = refresh_catalog_view.Catalog(
                Path(tmp),
                recipes={
                    "recipe": {
                        "identity": {"slug": "recipe"},
                        "provenance": {
                            "attribution": ["Example"],
                            "source_reference": f"https://github.com/{repo}/tree/{pin}",
                        },
                        "release": {"version": "0.6.0", "released_at": "2026-09-30"},
                        "models": [],
                        "execution": {"build": {"context": {"path": "adapter"}}},
                    }
                },
            )
            with patch(
                "recipe_tooling.refresh_upstream.items.compare_commits",
                side_effect=lambda _h, _r, _old, _new: comparison("ahead"),
            ):
                return refresh_items.collect_items(
                    catalog,
                    "recipe",
                    http,  # pyright: ignore[reportArgumentType]
                    lambda _p, r: refresh_pinning.resolve_github(http, r),  # pyright: ignore[reportArgumentType]
                )

    def test_newest_release_inside_the_line_is_the_target(self) -> None:
        result = self.collect(OLD)
        assert [i.target.sha for i in result.items] == [self.V066]
        assert result.items[0].target.version == "0.6.6"
        assert len(result.notes) == 1
        assert "example/engine 1.0" in result.notes[0]

    def test_pin_at_the_newest_of_its_line_is_current(self) -> None:
        result = self.collect(self.V066)
        assert not result.items
        assert not result.drifted
        assert len(result.notes) == 1  # reported, never a move

    def test_without_a_line_the_newest_release_wins(self) -> None:
        result = self.collect(OLD, line=None)
        assert [i.target.sha for i in result.items] == [self.V109]
        assert not result.notes

    def test_newer_line_is_reported_once_and_stays_stable(self) -> None:
        result = self.collect(OLD)
        first = refresh_render.issue_body(result)
        assert first.count("Newer release line available") == 1
        assert refresh_render.issue_body(result, first) == first
        assert "Upstream moved" not in refresh_render.issue_body(result, first)
        later = refresh_model.Target(
            "github", self.REPO, "c" * 40, "", "v1.0.10", "1.0.10", "u"
        )
        newest = refresh_model.Target(
            "github", self.REPO, self.V109, "", "v1.0.9", "1.0.9", "u"
        )
        assert refresh_pinning.newer_line_note(
            self.REPO, "0.6", later
        ) == refresh_pinning.newer_line_note(self.REPO, "0.6", newest)

    def test_a_line_is_a_version_prefix_not_a_string_prefix(self) -> None:
        assert not refresh_pinning.in_line(
            (0, 60, 1), refresh_pinning.line_parts("0.6")
        )
        assert refresh_pinning.in_line((0, 6, 6), refresh_pinning.line_parts("0.6"))
        with pytest.raises(RuntimeError):
            refresh_pinning.line_parts("0.6.x")


def test_a_tags_only_repository_takes_the_newest_tag_of_its_line() -> None:
    tags = (("v1.0.0", "a" * 40), ("v0.6.7", "b" * 40), ("v0.6.10", "c" * 40))

    class FakeHttp:
        def github(self, path: str):
            assert path == "repos/o/r/releases?per_page=100", path
            return []

        def repo_facts(self, repo: str):
            return head_facts(repo, NEW, tags=tags)

    target = refresh_pinning.resolve_github_line(FakeHttp(), "o/r", "0.6")  # pyright: ignore[reportArgumentType]
    assert (target.sha, target.ref) == ("c" * 40, "v0.6.10")

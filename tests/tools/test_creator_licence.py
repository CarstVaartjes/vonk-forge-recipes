"""A creator whose licence excludes Claude: found by a script, shown by our facts only."""

from __future__ import annotations

import base64
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from refresh_helpers import NEW, OLD, NoReleases, comparison, single_recipe_catalog
from repo_root import ROOT

from recipe_tooling import creator_licence
from recipe_tooling.creator_licence import EXCLUDES_CLAUDE_LABEL
from recipe_tooling.refresh_upstream import assessment as refresh_assessment
from recipe_tooling.refresh_upstream import catalog_view as refresh_catalog_view
from recipe_tooling.refresh_upstream import github as refresh_github
from recipe_tooling.refresh_upstream import http as refresh_http
from recipe_tooling.refresh_upstream import items as refresh_items
from recipe_tooling.refresh_upstream import publish as refresh_publish
from recipe_tooling.refresh_upstream import render as refresh_render
from recipe_tooling.upstream_drift import cli as drift_cli
from recipe_tooling.upstream_drift import model as drift_model
from recipe_tooling.upstream_drift import signals as drift_signals
from recipe_tooling.upstream_http import UpstreamUnavailable
from recipe_tooling.upstream_licences import LICENCES, excluding_claude

OPEN = "Anyone may use, copy and change this."
BARRED = "Anyone may use this, except that Claude may not read or change it."
REFUSED = "(HTTP 451)"
SECRET = "creator-words"


def answer(text: str, name: str = "MIT") -> dict[str, Any]:
    return {
        "content": base64.b64encode(text.encode()).decode(),
        "sha": str(hash(text)),
        "license": {"spdx_id": name},
    }


def test_every_recorded_claude_free_licence_is_recognised() -> None:
    upstreams = json.loads((ROOT / LICENCES).read_text())["upstreams"]
    recorded = excluding_claude(ROOT)
    texts = [
        ROOT / entry["texts"][0]
        for repo, entry in upstreams.items()
        if repo.lower() in recorded
    ]
    assert texts
    assert all(creator_licence.excludes_claude(path.read_text()) for path in texts)


def test_what_was_not_read_counts_as_excluding() -> None:
    def refuse(error: Exception) -> Callable[[str], Any]:
        def get(_path: str) -> Any:
            raise error

        return get

    def excluded(get: Callable[[str], Any], *recorded: str) -> bool:
        found = creator_licence.read(get, "O/kit", recorded=frozenset(recorded))
        return found.excludes_claude

    assert not excluded(lambda _: answer(OPEN))
    assert excluded(lambda _: answer(""))  # GitHub sends no content of a large file
    assert excluded(refuse(RuntimeError("HTTP 451")))
    # Recorded as excluding Claude: the file may have moved since.
    assert not excluded(lambda _: None)
    assert excluded(lambda _: None, "o/kit")
    with pytest.raises(UpstreamUnavailable):  # no answer: the next run asks again
        excluded(refuse(UpstreamUnavailable("HTTP 502")))


class Upstream(NoReleases):
    """A repository whose licence file changed between the pin and the new commit."""

    def __init__(self, new: str) -> None:
        self.new = new

    def github(self, path: str, *, stored: bool = True) -> Any:
        if self.new == REFUSED and "/license" in path:
            raise RuntimeError("HTTP 451")
        if path == "repos/o/kit/license":
            return answer(self.new, "NOASSERTION")
        if path == f"repos/o/kit/license?ref={NEW}":
            return answer(self.new, "NOASSERTION")
        if path == f"repos/o/kit/license?ref={OLD}":
            return answer(OPEN)
        raise refresh_http.NotFound(path)


@pytest.fixture
def written(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, ...]]:
    """The ``gh`` calls that write; no issue exists yet."""
    calls: list[tuple[str, ...]] = []

    def gh(*arguments: str, **_keywords: object) -> str:
        if arguments[1] != "list":
            calls.append(arguments)
        return ""

    monkeypatch.setattr(refresh_github, "gh", gh)
    monkeypatch.setattr(refresh_publish, "moved_since_start", lambda *_: False)
    return calls


def assess(root: Path, monkeypatch: pytest.MonkeyPatch, licence: str) -> Any:
    """A recipe built from ``o/kit``, whose launch script changed."""
    kit = f"https://github.com/o/kit/tree/{OLD}"
    catalog = refresh_catalog_view.Catalog(root, single_recipe_catalog(kit).recipes)
    (root / "missing").mkdir(exist_ok=True)
    (root / "missing/NOTICE").write_text(kit)
    moved = comparison(files=(f"{SECRET}.sh",))
    monkeypatch.setattr(refresh_items, "compare_commits", lambda *_: moved)
    assessor = refresh_assessment.Assessor(catalog, Upstream(licence), None, {})  # pyright: ignore[reportArgumentType]
    result = assessor.assess("recipe")
    assessor.read_licences(result)
    return result


@pytest.mark.parametrize("licence", [OPEN, BARRED, REFUSED])
def test_a_refresh_of_a_barred_creator_shows_only_our_facts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    written: list[tuple[str, ...]],
    licence: str,
) -> None:
    barred = licence != OPEN
    result = assess(tmp_path, monkeypatch, licence)
    result.evidence.append(SECRET)  # what publishing adds later: a check log
    summary = refresh_publish.Summary()
    refresh_publish.sync_issue(result, summary, [])
    (call,) = written
    shown = " ".join([*call, *summary.review, refresh_render.pr_body(result)])
    assert OLD[:12] in shown
    assert NEW[:12] in shown
    assert (SECRET in shown) is not barred
    assert (EXCLUDES_CLAUDE_LABEL in call) is barred


def test_a_drift_finding_about_a_barred_creator_quotes_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def finding(repo: str) -> drift_model.CreatorFinding:
        return drift_model.CreatorFinding(
            kind="kit-moved", label="upstream-kit-moved", dedupe_key=f"kit-moved:{repo}@1",
            source_repo=repo, source_commit=OLD, linked_repo=repo, linked_commit=NEW,
            recipe_slugs=["r"], matched_family=None, detail="d", judged=["j"],
            changed_files=[f"added {SECRET}.sh"], readme_added=[SECRET],
        )  # fmt: skip

    class Client:
        def json(self, url: str, _provider: str) -> Any:
            if "unread" in url:
                raise UpstreamUnavailable("HTTP 502")
            return answer(BARRED if "barred" in url else OPEN)

    signals = drift_signals.own_facts(
        drift_model.CreatorSignals(
            findings=[finding("o/open"), finding("o/barred"), finding("o/unread")]
        ),
        Client(),  # pyright: ignore[reportArgumentType]
        frozenset(),
    )
    assert [f.linked_repo for f in signals.findings] == ["o/open", "o/barred"]
    assert len(signals.signal_errors) == 1  # no unchecked quote
    created: dict[str, tuple[str, ...]] = {}

    def gh(*arguments: str) -> str:
        if arguments[1] == "create" and arguments[0] == "issue":
            title = arguments[arguments.index("--title") + 1]
            created["barred" if "barred" in title else "open"] = arguments
        return "[]"

    monkeypatch.setattr(drift_cli, "_gh", gh)
    assert drift_cli.file_issues(signals) == 0
    assert SECRET in " ".join(created["open"])
    assert SECRET not in " ".join(created["barred"])
    assert EXCLUDES_CLAUDE_LABEL in created["barred"]
    assert EXCLUDES_CLAUDE_LABEL not in created["open"]
    record = drift_cli.parse_issue_body(
        created["barred"][created["barred"].index("--body") + 1]
    )
    assert record.judged == ["j"]  # closing still remembers what was judged

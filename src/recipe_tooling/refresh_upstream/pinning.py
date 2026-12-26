"""Resolving the newest upstream pin."""

from __future__ import annotations

import json
import re
from collections.abc import Iterable
from dataclasses import replace
from pathlib import Path
from typing import Any
from urllib.parse import quote

from recipe_tooling import github_facts
from recipe_tooling.refresh_upstream import catalog_view as refresh_catalog_view
from recipe_tooling.refresh_upstream import http as refresh_http
from recipe_tooling.refresh_upstream import model as refresh_model
from recipe_tooling.upstream_http import UpstreamUnanswered


def pick_version_tag(tags: Iterable[dict[str, Any]]) -> dict[str, Any] | None:
    """The highest plain version tag (v1.2.3); pre-release spellings are not versions."""
    best: tuple[tuple[int, ...], dict[str, Any]] | None = None
    for tag in tags:
        match = refresh_model.VERSION_TAG.match(str(tag.get("name", "")))
        if match is None:
            continue
        key = tuple(int(part) for part in match.group(1).split("."))
        if best is None or key > best[0]:
            best = (key, tag)
    return None if best is None else best[1]


def _date(value: str | None) -> str:
    return (value or "")[:10]


def resolve_github(http: refresh_http.Http, repo: str) -> refresh_model.Target:
    """The newest published version of ``repo``, else its default-branch head.

    Read from the run's ``RepoFacts`` (one GraphQL batch for every repository): the
    latest release, else the highest plain version tag, else the default-branch head.
    """
    facts = http.repo_facts(repo)
    release = facts.latest_release
    if release is not None and release.commit is not None:
        return _facts_target(
            repo,
            facts,
            release.commit,
            release.tag,
            notes=release.notes,
            released=release.published_at,
        )
    tags = dict(facts.tags)
    found = pick_version_tag({"name": name} for name in tags)
    if found is not None:
        return _facts_target(repo, facts, tags[found["name"]], found["name"])
    if facts.head is None:
        raise RuntimeError(f"{repo}: the repository has no default-branch head")
    return _facts_target(repo, facts, facts.head, None)


def _facts_target(
    repo: str,
    facts: github_facts.RepoFacts,
    commit: github_facts.Commit,
    tag: str | None,
    *,
    notes: str | None = None,
    released: str | None = None,
    branch: str | None = None,
) -> refresh_model.Target:
    if not refresh_model.SHA.match(commit.oid):
        raise RuntimeError(f"{repo}: provider returned a non-Git revision")
    return refresh_model.Target(
        provider="github",
        repo=repo,
        sha=commit.oid,
        date=_date(released or commit.committed_at),
        ref=tag,
        version=tag.removeprefix("v") if tag else None,
        url=f"https://github.com/{repo}/commit/{commit.oid}",
        notes=notes,
        branch=branch,
        committed_at=commit.committed_at,
        archived=facts.archived,
    )


# ---------------------------------------------------------------------------
# Release lines
# ---------------------------------------------------------------------------
#
# An adapter may declare the upstream release line its source pin follows
# (``vendored-upstream.json`` ``source.line``, e.g. ``"0.6"``): "newest" is then the
# newest published release inside that line, even when the repository's newest
# release is a later line (TensorFold 1.x is a native binary; the Python engine our
# adapters install stays on 0.6.x). A newer line is reported, never followed.

RELEASE_LINE = re.compile(r"^\d+(?:\.\d+)*$")


def version_key(tag: str | None) -> tuple[int, ...] | None:
    match = refresh_model.VERSION_TAG.match(tag or "")
    return None if match is None else tuple(int(p) for p in match.group(1).split("."))


def line_parts(line: str) -> tuple[int, ...]:
    if not RELEASE_LINE.match(line):
        raise RuntimeError(f"release line {line!r} is not a version prefix like 0.6")
    return tuple(int(part) for part in line.split("."))


def in_line(key: tuple[int, ...], parts: tuple[int, ...]) -> bool:
    return key[: len(parts)] == parts


def release_line(directory: Path) -> str | None:
    """The release line the adapter's source pin follows, when it declares one."""
    line = (refresh_catalog_view.adapter_manifest(directory).get("source") or {}).get(
        "line"
    )
    return line if isinstance(line, str) else None


def resolve_github_line(
    http: refresh_http.Http, repo: str, line: str
) -> refresh_model.Target:
    """The newest published release of ``repo`` inside ``line`` (``0.6`` is 0.6.x)."""
    parts = line_parts(line)
    best: tuple[tuple[int, ...], dict[str, Any]] | None = None
    releases = http.github(f"repos/{repo}/releases?per_page=100")
    for release in releases:
        key = version_key(release.get("tag_name"))
        if release.get("draft") or release.get("prerelease") or key is None:
            continue
        if in_line(key, parts) and (best is None or key > best[0]):
            best = (key, release)
    if best is not None:
        release = best[1]
        return _github_target(
            http,
            repo,
            release["tag_name"],
            release.get("body"),
            release.get("published_at"),
        )
    if not releases:  # a repository that publishes only tags
        facts = http.repo_facts(repo)
        tags = dict(facts.tags)
        found = pick_version_tag(
            {"name": name}
            for name in tags
            if (k := version_key(name)) and in_line(k, parts)
        )
        if found is not None:
            return _facts_target(repo, facts, tags[found["name"]], found["name"])
    raise RuntimeError(f"{repo} publishes no release in the declared {line} line")


def newer_line_note(repo: str, line: str, newest: refresh_model.Target) -> str | None:
    """A stable note when upstream's newest release is a later line than ``line``.

    It names the line (``1.0``), not the release, so the issue or pull request that
    carries it does not change with every patch release of that line.
    """
    parts = line_parts(line)
    key = version_key(newest.ref)
    if key is None or in_line(key, parts) or key[: len(parts)] < parts:
        return None
    newer = ".".join(str(part) for part in key[: len(parts)])
    return (
        f"Newer release line available: {repo} {newer} (this recipe follows the "
        f"declared {line} line; moving to another line is engine work, not a refresh)."
    )


SERIES_TAG = re.compile(r"([A-Za-z][\w.-]*-)\d+")


def newest_in_series(
    http: refresh_http.Http, repo: str, version: str
) -> refresh_model.Target | None:
    """The newest tag of the series a recipe's version is a tag of; None: no series.

    A creator may publish by name and number (``spark-ds41f-1221``) without a GitHub
    release for each. A recipe at such a version follows those tags, not the commits
    between them. The newest is the one with the newest commit: the number may be a date.
    """
    series = SERIES_TAG.fullmatch(version)
    if series is None:
        return None
    facts = http.repo_facts(repo)
    if version not in dict(facts.tags):
        return None
    found = [
        (commit.committed_at, name, commit)
        for name, commit in facts.tags
        if (tag := SERIES_TAG.fullmatch(name)) and tag[1] == series[1]
    ]
    _, name, commit = max(found, key=lambda tag: tag[:2])
    return _facts_target(repo, facts, commit, name)


def github_head(
    http: refresh_http.Http, repo: str, branch: str | None
) -> refresh_model.Target:
    """The head of ``branch`` (the default branch when None).

    Where a pin already past the newest published version goes: a stale release or tag
    (a creator's one-off release months behind the branch the pin follows) is no newer
    than the pin, so the branch head is.
    """
    if branch is None:
        facts = http.repo_facts(repo)
        if facts.head is None:
            raise RuntimeError(f"{repo}: the repository has no default-branch head")
        return _facts_target(repo, facts, facts.head, None)
    return _github_target(http, repo, None, None, None, branch)


def _github_target(
    http: refresh_http.Http,
    repo: str,
    tag: str | None,
    notes: str | None,
    released: str | None,
    branch: str | None = None,
) -> refresh_model.Target:
    ref = tag or branch
    if ref is None:
        raise RuntimeError(f"{repo}: a tag or a branch is needed")
    commit = http.github(f"repos/{repo}/commits/{quote(ref, safe='')}")
    sha = commit["sha"]
    if not refresh_model.SHA.match(sha):
        raise RuntimeError(f"{repo}: provider returned a non-Git revision")
    version = tag.removeprefix("v") if tag else None
    return refresh_model.Target(
        provider="github",
        repo=repo,
        sha=sha,
        date=_date(released or commit["commit"]["committer"]["date"]),
        ref=tag,
        version=version,
        url=commit["html_url"],
        notes=notes,
        branch=branch,
        committed_at=commit["commit"]["committer"]["date"],
        archived=_archived(http, repo),
    )


def _archived(http: refresh_http.Http, repo: str) -> bool:
    """Advisory: a failed lookup means "not known to be archived", never a failed target."""
    try:
        return http.repo_facts(repo).archived
    except (refresh_http.NotFound, RuntimeError, AttributeError):
        return False


def resolve_huggingface(http: refresh_http.Http, repo: str) -> refresh_model.Target:
    """The default-branch commit, from the resolver first (its quota is six times the
    API's); the API only when the resolver does not say (gated, private, disabled,
    missing); a model that moved reads its date at that commit (``detailed``)."""
    sha = http.huggingface_commit(repo)
    if sha is None:
        return huggingface_api(http, repo)
    return refresh_model.Target(
        provider="huggingface",
        repo=repo,
        sha=sha,
        date="",
        ref=None,
        version=None,
        url=f"https://huggingface.co/{repo}/tree/{sha}",
        access_status="public",
        detailed=False,
    )


def detailed(
    http: refresh_http.Http, target: refresh_model.Target, current: str
) -> refresh_model.Target:
    """``target`` with its date when it moved from ``current``.

    A resolver answer carries the commit only (public: its access is known); every
    reader of a moved one (a proposal, the kit's information line) goes through here.
    The date is the commit's own, read at that commit: one answer forever, kept in the
    cache, so a model that stays moved costs no API read on later runs.
    """
    if target.detailed or target.sha == current:
        return target
    document = http.json(
        f"https://huggingface.co/api/models/{quote(target.repo, safe='/')}"
        f"/revision/{target.sha}",
        "huggingface",
        anonymous=True,
    )
    return replace(target, date=_date(document.get("lastModified")), detailed=True)


def huggingface_api(http: refresh_http.Http, repo: str) -> refresh_model.Target:
    """The default-branch commit with its date and access, from the model API."""
    document = http.json(
        f"https://huggingface.co/api/models/{quote(repo, safe='/')}",
        "huggingface",
        anonymous=True,
    )
    sha = document["sha"]
    if not refresh_model.SHA.match(sha):
        raise RuntimeError(f"{repo}: provider returned a non-Git revision")
    gated = document.get("gated")
    if document.get("disabled") is True:
        access_status = "disabled"
    elif document.get("private") is True:
        access_status = "private"
    elif gated not in (None, False, "false", ""):
        access_status = "gated"
    elif document.get("private") is False and gated in (None, False, "false", ""):
        access_status = "public"
    else:
        access_status = "unknown"
    return refresh_model.Target(
        provider="huggingface",
        repo=repo,
        sha=sha,
        date=_date(document.get("lastModified")),
        ref=None,
        version=None,
        url=f"https://huggingface.co/{repo}/tree/{sha}",
        access_status=access_status,
    )


# ---------------------------------------------------------------------------
# Branch-following pins
# ---------------------------------------------------------------------------
#
# A pin that sits on a non-default branch (a per-bpw branch of an EXL3 repository whose
# ``main`` holds only a README, a feature branch of a Docker recipe) follows that branch,
# not the default branch. The branch is derived from the pin itself: the branch whose head
# is the pinned commit, or whose history contains it when the pin is not the head. A pin
# the default branch's history contains follows the default branch.

# Branches probed for containing a pin (GitHub compare, Hugging Face history).
BRANCH_SEARCH_LIMIT = 30
HF_HISTORY_PAGES = 3  # 50 commits a page


def _github_compare_status(
    http: refresh_http.Http, repo: str, old: str, new: str
) -> str:
    document = http.github(f"repos/{repo}/compare/{old}...{new}?per_page=1")
    return str(document.get("status", "unknown"))


def follow_github_branch(
    http: refresh_http.Http, repo: str, current: str
) -> refresh_model.Target | None:
    """The non-default branch a GitHub pin follows, as a Target at that branch's head."""
    try:
        facts = http.repo_facts(repo)
        default = facts.default_branch
        if facts.head is None:
            return None
        if _github_compare_status(http, repo, current, facts.head.oid) in {
            "ahead",
            "identical",
        }:
            return None  # the default branch's own history
        chosen: tuple[str, str] | None = None
        heads = http.github(f"repos/{repo}/commits/{current}/branches-where-head")
        names = sorted(b["name"] for b in heads if b["name"] != default)
        if names:
            chosen = (names[0], current)
        else:
            candidates: list[tuple[int, str, str]] = []
            for branch in http.github(f"repos/{repo}/branches?per_page=100"):
                name = branch["name"]
                if name == default:
                    continue
                if len(candidates) >= BRANCH_SEARCH_LIMIT:
                    break
                head = branch["commit"]["sha"]
                document = http.github(
                    f"repos/{repo}/compare/{current}...{head}?per_page=1"
                )
                if document.get("status") == "ahead":
                    candidates.append((int(document.get("ahead_by", 0)), name, head))
            if candidates:
                _, name, head = min(candidates)
                chosen = (name, head)
        if chosen is None:
            return None
        name, head = chosen
        commit = http.github(f"repos/{repo}/commits/{head}")
        target = refresh_model.Target(
            provider="github",
            repo=repo,
            sha=head,
            date=_date(commit["commit"]["committer"]["date"]),
            ref=None,
            version=None,
            url=commit["html_url"],
            branch=name,
            committed_at=commit["commit"]["committer"]["date"],
        )
        return _prefer_branch_release(http, repo, target, facts)
    except UpstreamUnanswered:
        raise  # not checked this run: the caller lists the item as unreachable
    except (refresh_http.NotFound, RuntimeError, KeyError, TypeError, AttributeError):
        return None


def _prefer_branch_release(
    http: refresh_http.Http,
    repo: str,
    target: refresh_model.Target,
    facts: github_facts.RepoFacts,
) -> refresh_model.Target:
    """The newest published version tag inside the branch, else the branch head."""
    try:
        tags = dict(facts.tags)
        found = pick_version_tag({"name": name} for name in tags)
        if found is None:
            return target
        commit = tags[found["name"]]
        if commit.oid != target.sha and _github_compare_status(
            http, repo, commit.oid, target.sha
        ) not in {"ahead", "identical"}:
            return target  # the tag is not on this branch
        return _facts_target(repo, facts, commit, found["name"], branch=target.branch)
    except UpstreamUnanswered:
        raise  # not checked this run: the caller lists the item as unreachable
    except (refresh_http.NotFound, RuntimeError, KeyError, TypeError):
        return target


def follow_huggingface_branch(
    http: refresh_http.Http, repo: str, current: str, default: refresh_model.Target
) -> refresh_model.Target | None:
    """The non-default branch a Hugging Face pin follows, as a Target at its head."""
    base = f"https://huggingface.co/api/models/{quote(repo, safe='/')}"

    def get(url: str) -> Any:
        return http.json(url, "huggingface", anonymous=True)

    def history(head: str) -> list[dict[str, Any]]:
        # Asked by the branch's head commit, not its name: a commit's history is one
        # answer forever (kept in the cache), so an unmoved branch costs no API read.
        commits: list[dict[str, Any]] = []
        for page in range(HF_HISTORY_PAGES):
            batch = get(f"{base}/commits/{quote(head, safe='')}?p={page}")
            commits.extend(batch)
            if len(batch) < 50:
                break
        return commits

    try:
        branches = get(f"{base}/refs")["branches"]
        others = sorted(
            (b for b in branches if b["targetCommit"] != default.sha),
            key=lambda b: b["name"],
        )
        chosen: tuple[str, str, str] | None = None
        for branch in others:
            if branch["targetCommit"] == current:
                chosen = (branch["name"], current, default.date)
                break
        if chosen is None:
            main = next((b for b in branches if b["targetCommit"] == default.sha), None)
            if main is not None and any(
                c["id"] == current for c in history(main["targetCommit"])
            ):
                return None  # the default branch's own history
            found: list[tuple[str, str, str]] = []
            for branch in others[:BRANCH_SEARCH_LIMIT]:
                commits = history(branch["targetCommit"])
                if any(c["id"] == current for c in commits):
                    found.append(
                        (
                            branch["name"],
                            branch["targetCommit"],
                            _date(commits[0].get("date")),
                        )
                    )
            if len(found) != 1:
                return None  # none, or ambiguous: leave it to review
            chosen = found[0]
        name, head, date = chosen
        return refresh_model.Target(
            provider="huggingface",
            repo=repo,
            sha=head,
            date=date,
            ref=None,
            version=None,
            url=f"https://huggingface.co/{repo}/tree/{head}",
            access_status=default.access_status,
            branch=name,
        )
    except UpstreamUnanswered:
        raise  # not checked this run: the caller lists the item as unreachable
    except (refresh_http.NotFound, RuntimeError, KeyError, TypeError, AttributeError):
        return None


def resolve(http: refresh_http.Http, provider: str, repo: str) -> refresh_model.Target:
    if provider == "github":
        return resolve_github(http, repo)
    return resolve_huggingface(http, repo)


# ---------------------------------------------------------------------------
# Catalog view
# ---------------------------------------------------------------------------


def canonical(document: object) -> bytes:
    return (
        json.dumps(document, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    ).encode()

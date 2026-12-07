"""What a GitHub repository is now: one GraphQL read per batch of repositories.

The refresh (newest release, version tags, default-branch head, archived) and the drift
audit (watched heads, latest releases, embedded-source heads, creator READMEs) ask the
same few facts of a few hundred repositories every run. Asked one REST call at a time
that is several reads per repository per run, and a ``GITHUB_TOKEN`` is new every job,
so its ETags do not carry over. One GraphQL query answers ``BATCH`` repositories at about one point of
GraphQL's own quota; the batches go out with bounded fan-out (``WORKERS``).

Explicit state per repository: ``RepoFacts`` (answered), ``RepositoryMissing`` (GitHub
says there is no such repository) or the error that left it unanswered this run (no
answer, a partial answer, or a rate limit; raised to every caller; the next run asks
again). A repository not prefetched is asked on first use as a batch of one, through the
same query.
"""

from __future__ import annotations

import http.client
import json
import threading
import urllib.request
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

from recipe_tooling.upstream_http import (
    LEDGER,
    UpstreamBusy,
    UpstreamUnanswered,
    fetch,
    mark_busy,
)

GRAPHQL_URL = "https://api.github.com/graphql"
BATCH = 25  # 50 x 100 tags hit a 502 (timeout) once in 5 live queries
WORKERS = 4
TAGS = 100

FACTS = f"""
fragment facts on Repository {{
  nameWithOwner
  isArchived
  defaultBranchRef {{ name target {{ ... on Commit {{ oid committedDate }} }} }}
  latestRelease {{
    databaseId tagName publishedAt description url
    tagCommit {{ oid committedDate }}
  }}
  refs(refPrefix: "refs/tags/", first: {TAGS},
       orderBy: {{field: TAG_COMMIT_DATE, direction: DESC}}) {{
    nodes {{
      name
      target {{
        ... on Commit {{ oid committedDate }}
        ... on Tag {{ target {{ ... on Commit {{ oid committedDate }} }} }}
      }}
    }}
  }}
}}
"""


@dataclass(frozen=True, slots=True)
class Commit:
    oid: str
    committed_at: str


@dataclass(frozen=True, slots=True)
class Release:
    id: int
    tag: str
    published_at: str | None
    notes: str | None
    url: str
    commit: Commit | None


@dataclass(frozen=True, slots=True)
class RepoFacts:
    repository: str
    archived: bool
    default_branch: str | None
    head: Commit | None
    latest_release: Release | None
    tags: tuple[tuple[str, Commit], ...]  # newest first (by tag commit date)


class RepositoryMissing(LookupError):
    """GitHub answered that the repository does not exist (or is not visible)."""


def _commit(node: Any) -> Commit | None:
    if not isinstance(node, dict):
        return None
    if isinstance(node.get("target"), dict):  # an annotated tag: its commit
        node = node["target"]
    oid, date = node.get("oid"), node.get("committedDate")
    return Commit(oid, date) if isinstance(oid, str) and isinstance(date, str) else None


def parse(node: dict[str, Any]) -> RepoFacts:
    """``RepoFacts`` from one repository node of the ``facts`` fragment."""
    branch = node.get("defaultBranchRef") or {}
    release = node.get("latestRelease")
    tags = tuple(
        (tag["name"], commit)
        for tag in (node.get("refs") or {}).get("nodes") or []
        if isinstance(tag, dict)
        and isinstance(tag.get("name"), str)
        and (commit := _commit(tag.get("target"))) is not None
    )
    return RepoFacts(
        repository=str(node["nameWithOwner"]),
        archived=node.get("isArchived") is True,
        default_branch=branch.get("name"),
        head=_commit(branch.get("target")),
        latest_release=None
        if not isinstance(release, dict)
        else Release(
            id=int(release["databaseId"]),
            tag=str(release["tagName"]),
            published_at=release.get("publishedAt"),
            notes=release.get("description"),
            url=str(release["url"]),
            commit=_commit(release.get("tagCommit")),
        ),
        tags=tags,
    )


def query(repositories: list[str]) -> tuple[str, dict[str, str]]:
    """One query for ``repositories`` (aliases ``r0``…), with its variables."""
    names = []
    fields = []
    variables: dict[str, str] = {}
    for index, repository in enumerate(repositories):
        owner, name = repository.split("/", 1)
        names.append(f"$o{index}: String!, $n{index}: String!")
        fields.append(
            f"r{index}: repository(owner: $o{index}, name: $n{index}) {{ ...facts }}"
        )
        variables[f"o{index}"] = owner
        variables[f"n{index}"] = name
    text = f"query({', '.join(names)}) {{\n" + "\n".join(fields) + "\n}\n" + FACTS
    return text, variables


class GitHubFacts:
    """``RepoFacts`` per repository, asked in batches; one instance per run."""

    def __init__(
        self,
        token: str | None,
        *,
        opener: Callable[..., Any] | None = None,
        sleep: Callable[[float], None] | None = None,
    ) -> None:
        self.token = token
        self.opener = opener
        self.sleep = sleep
        self.lock = threading.Lock()
        self.known: dict[str, RepoFacts | BaseException] = {}

    def prefetch(self, repositories: Iterable[str]) -> None:
        """Ask every repository not yet known, ``BATCH`` per query, ``WORKERS`` at once."""
        wanted: dict[str, str] = {}
        with self.lock:
            for repository in repositories:
                key = repository.lower()
                if key not in self.known and "/" in repository:
                    wanted.setdefault(key, repository)
        ordered = sorted(wanted.values(), key=str.lower)
        batches = [ordered[i : i + BATCH] for i in range(0, len(ordered), BATCH)]
        if not batches:
            return
        with ThreadPoolExecutor(max_workers=min(WORKERS, len(batches))) as pool:
            list(pool.map(self._ask, batches))

    def get(self, repository: str) -> RepoFacts:
        """The facts of ``repository``; raises what left it unanswered this run."""
        key = repository.lower()
        with self.lock:
            found = self.known.get(key)
        if found is None:
            # Not prefetched: asked alone. Two callers may both ask; the read is
            # idempotent and about one point, so no lock is held across the network.
            self._ask([repository])
            with self.lock:
                found = self.known[key]
        if isinstance(found, BaseException):
            raise found
        return found

    def _ask(self, batch: list[str]) -> None:
        try:
            document = self._post(*query(batch))
        except (
            UpstreamUnanswered,
            RuntimeError,
            OSError,  # HTTPError, and a body read that timed out or was reset
            http.client.HTTPException,  # IncompleteRead
            ValueError,
            TypeError,
        ) as error:
            unanswered: BaseException = (
                error
                if isinstance(error, UpstreamUnanswered)
                else RuntimeError(f"GitHub GraphQL request failed: {error}")
            )
            with self.lock:
                for repository in batch:
                    self.known[repository.lower()] = unanswered
            self._unanswered()
            return
        data = document.get("data") or {}
        errors = {
            str((error.get("path") or [""])[0]): error
            for error in document.get("errors") or []
            if isinstance(error, dict)
        }
        found: dict[str, RepoFacts | BaseException] = {}
        for index, repository in enumerate(batch):
            node = data.get(f"r{index}")
            error = errors.get(f"r{index}")
            if error is not None and not (
                node is None and error.get("type") == "NOT_FOUND"
            ):
                # Part of its answer failed (a release or the tags): unknown is not
                # "none", so the repository is unanswered this run.
                found[repository.lower()] = RuntimeError(
                    f"GitHub GraphQL answered {repository} in part: "
                    f"{str(error.get('message', 'error'))[:200]}"
                )
                continue
            if isinstance(node, dict):
                try:
                    found[repository.lower()] = parse(node)
                except (KeyError, TypeError, ValueError) as error:
                    found[repository.lower()] = RuntimeError(
                        f"GitHub GraphQL answer for {repository} is malformed: {error}"
                    )
                continue
            if error is not None:  # NOT_FOUND with no node
                found[repository.lower()] = RepositoryMissing(repository)
            else:
                found[repository.lower()] = RuntimeError(
                    f"GitHub GraphQL gave no answer for {repository}"
                )
        with self.lock:
            self.known.update(found)
        if any(
            not isinstance(value, RepoFacts | RepositoryMissing)
            for value in found.values()
        ):
            self._unanswered()

    def _unanswered(self) -> None:
        """Tell the run that GitHub left something unanswered: the provider cache keeps
        that origin's entries whole (the recipes that stopped here used none of them)."""
        LEDGER.mark_unanswered(("api.github.com", bool(self.token)))

    def _post(self, text: str, variables: dict[str, str]) -> dict[str, Any]:
        headers = {
            "Accept": "application/vnd.github+json",
            "Content-Type": "application/json",
            "User-Agent": "vonk-forge-recipes/1",
        }
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        request = urllib.request.Request(
            GRAPHQL_URL,
            data=json.dumps({"query": text, "variables": variables}).encode(),
            headers=headers,
            method="POST",
        )
        stated, answer = fetch(
            request,
            lambda response: (response.headers, json.loads(response.read())),
            opener=self.opener,
            sleep=self.sleep,
        )
        if not isinstance(answer, dict):
            raise TypeError("GitHub GraphQL answer is not an object")
        if any(
            isinstance(error, dict) and error.get("type") == "RATE_LIMITED"
            for error in answer.get("errors") or []
        ):
            LEDGER.rate_limited((request.host, request.has_header("Authorization")))
            mark_busy(request, stated)  # the rest of the run does not ask GraphQL
            raise UpstreamBusy("GitHub GraphQL is rate limited; not checked this run")
        return answer

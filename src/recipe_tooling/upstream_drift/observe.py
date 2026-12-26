"""Observing the upstream heads of the watches and of the embedded references."""

from __future__ import annotations

import threading
from collections import Counter
from collections.abc import Callable, Iterable
from contextlib import AbstractContextManager
from dataclasses import asdict
from typing import Any, Protocol
from urllib.parse import quote

from recipe_tooling.github_facts import GitHubFacts, RepoFacts, RepositoryMissing
from recipe_tooling.upstream_clients import (
    ProviderDecodeError,
    ProviderHttpError,
    ProviderJson,
    ProviderTooLarge,
    huggingface_commit,
)
from recipe_tooling.upstream_drift.model import (
    MAX_RESPONSE_BYTES,
    SHA,
    CreatorSignals,
    Observation,
    RemoteNotFound,
    Watch,
)
from recipe_tooling.upstream_http import UpstreamBusy, UpstreamUnanswered


class JsonClient(Protocol):
    """What the head observations need of a client: one provider JSON read."""

    def json(self, url: str, provider: str, /) -> object: ...


class ProviderClient:
    def __init__(
        self,
        *,
        github_token: str | None = None,
        huggingface_token: str | None = None,
        opener: Callable[..., AbstractContextManager[Any]] | None = None,
        sleep: Callable[[float], None] | None = None,
        cache: dict[str, dict[str, Any]] | None = None,
    ) -> None:
        self.github_token = github_token
        self.huggingface_token = huggingface_token
        self.opener = opener  # None: the default opens (no redirect for the resolver)
        self.lock = threading.Lock()
        # The Hugging Face resolver's answers, per run.
        self.resolved: dict[tuple[str, str], str | None] = {}
        self.sleep = sleep
        self.client = ProviderJson(
            user_agent="vonk-forge-upstream-drift/1",
            timeout=20,
            tokens={"github": github_token, "huggingface": huggingface_token},
            max_bytes=MAX_RESPONSE_BYTES,
            cache=cache,
            github_api_version="2022-11-28",
            opener=opener,
            sleep=sleep,
        )
        # What each watched GitHub repository is now: one GraphQL batch per many.
        self.facts = GitHubFacts(github_token, opener=opener, sleep=sleep)

    def huggingface_commit(self, repository: str, revision: str) -> str | None:
        """A public model's commit from the resolver; None: ask the API.

        Asked once per run for each (repository, revision): many watches share one.
        """
        key = (repository, revision)
        with self.lock:
            if key in self.resolved:
                return self.resolved[key]
        found = huggingface_commit(
            repository, revision, opener=self.opener, sleep=self.sleep
        )
        with self.lock:
            self.resolved[key] = found
        return found

    def json(self, url: str, provider: str, *, stored: bool = True) -> object:
        token = self.github_token if provider == "github" else self.huggingface_token
        try:
            return self.client.get(url, provider, stored=stored)
        except ProviderHttpError as error:
            # Hugging Face answers an anonymous request for a deleted or
            # private repository with 401, not 404 (gated ones still list).
            if error.code == 404 or (
                error.code == 401 and provider == "huggingface" and not token
            ):
                raise RemoteNotFound(url) from error.error
            raise RuntimeError(f"provider returned HTTP {error.code}") from error.error
        except ProviderTooLarge as error:
            raise RuntimeError(str(error)) from error
        except ProviderDecodeError as error:
            raise RuntimeError(f"provider request failed: {error}") from error


def _required_string(document: object, key: str, context: str) -> str:
    value = document.get(key) if isinstance(document, dict) else None
    if not isinstance(value, str) or not value:
        raise RuntimeError(f"provider response is missing {context}.{key}")
    return value


def repo_facts(client: ProviderClient, repository: str) -> RepoFacts:
    """The audit's facts of ``repository``; one GitHub does not know is ``RemoteNotFound``."""
    try:
        return client.facts.get(repository)
    except RepositoryMissing as error:
        raise RemoteNotFound(f"https://github.com/{repository}") from error


class RenamedRepository(RemoteNotFound):
    """The provider answers the declared name under another one (renamed or transferred)."""

    def __init__(self, declared: str, current: str) -> None:
        super().__init__(f"{declared} is now {current}")
        self.current = current


class PinGone(RemoteNotFound):
    """The repository no longer has the pinned release or its assets."""


def renamed_to(facts: RepoFacts, declared: str) -> str | None:
    """The current name when GitHub answered ``declared`` under another one (a rename
    or transfer), else None."""
    return facts.repository if facts.repository.lower() != declared.lower() else None


def watch_facts(client: ProviderClient, watch: Watch) -> RepoFacts:
    """The facts of a watch's repository. GitHub answers a renamed repository under its
    new name, which the Controller refuses to follow when it downloads a Model, so a
    Model's declared name must be current; recipe and kit references are never fetched."""
    facts = repo_facts(client, watch.repository)
    current = renamed_to(facts, watch.repository)
    if current is not None and watch.entity.startswith("model/"):
        raise RenamedRepository(watch.repository, current)
    return facts


def _github_commit(
    client: ProviderClient, repository: str, ref: str, *, stored: bool = True
) -> tuple[str, str | None, str]:
    encoded = quote(ref, safe="")
    document = client.json(
        f"https://api.github.com/repos/{repository}/commits/{encoded}",
        "github",
        stored=stored,
    )
    revision = _required_string(document, "sha", "commit")
    url = _required_string(document, "html_url", "commit")
    commit = document.get("commit") if isinstance(document, dict) else None
    committer = commit.get("committer") if isinstance(commit, dict) else None
    observed_at = committer.get("date") if isinstance(committer, dict) else None
    return revision, observed_at if isinstance(observed_at, str) else None, url


def _pinned_exists(client: ProviderClient, watch: Watch) -> bool:
    """Whether the pin still exists; asked every run, never from the kept cache (a
    force-pushed commit, a deleted release or asset vanishes although its URL is fixed)."""
    try:
        if watch.release_source is not None:
            release = client.json(
                f"https://api.github.com/repos/{watch.repository}/releases/{watch.release_source.release_id}",
                "github",
                stored=False,
            )
            assets = release.get("assets") if isinstance(release, dict) else None
            if not isinstance(assets, list):
                raise RuntimeError("provider response is missing release.assets")
            asset_ids = {asset.get("id") for asset in assets if isinstance(asset, dict)}
            return all(
                asset.asset_id in asset_ids for asset in watch.release_source.assets
            )
        if watch.provider == "github":
            _github_commit(
                client, watch.repository, watch.pinned_revision, stored=False
            )
        elif watch.provider == "huggingface":
            repository = quote(watch.repository, safe="/")
            client.json(
                f"https://huggingface.co/api/models/{repository}/revision/{watch.pinned_revision}",
                "huggingface",
                stored=False,
            )
        else:
            return True
    except RemoteNotFound:
        return False
    return True


def observe(watch: Watch, client: ProviderClient) -> Observation:
    common = {
        "entity": watch.entity,
        "source_path": watch.source_path,
        "provider": watch.provider,
        "repository": watch.repository,
        "policy": watch.policy,
        "ref": watch.ref,
        "pinned_revision": watch.pinned_revision,
        "pinned_version": watch.pinned_version,
    }
    if watch.policy == "manual" or watch.provider not in {"github", "huggingface"}:
        return Observation(
            **common,
            observed_revision=None,
            observed_version=None,
            observed_at=None,
            upstream_url=None,
            status="untracked",
            detail="no automated upstream policy",
        )
    try:
        observed_version: str | None = None
        if watch.release_source is not None:
            # The repository first: one missing as a whole is not a gone pin.
            latest = watch_facts(client, watch).latest_release
            if not _pinned_exists(client, watch):
                raise PinGone("pinned release or selected assets are missing")
            if latest is None:
                raise RemoteNotFound("the repository has no latest release")
            if latest.id <= 0:
                raise RuntimeError("provider response is missing release.id")
            revision = str(latest.id)
            observed_version = latest.tag
            upstream_url = latest.url
            observed_at = latest.published_at
        elif watch.provider == "github":
            facts = watch_facts(client, watch)
            if watch.policy == "latest-release":
                latest = facts.latest_release
                if latest is None or latest.commit is None:
                    raise RemoteNotFound("the repository has no latest release")
                observed_version = latest.tag
                revision, observed_at = latest.commit.oid, latest.commit.committed_at
                upstream_url = (
                    f"https://github.com/{watch.repository}/commit/{revision}"
                )
            elif watch.ref is None:
                if facts.head is None:
                    raise RuntimeError("the repository has no default-branch head")
                revision, observed_at = facts.head.oid, facts.head.committed_at
                upstream_url = (
                    f"https://github.com/{watch.repository}/commit/{revision}"
                )
            else:
                revision, observed_at, upstream_url = _github_commit(
                    client, watch.repository, watch.ref
                )
        else:
            # The resolver first (not the API's quota); the API only when it does not
            # say (gated, private, missing) or the model moved (its date).
            resolved = client.huggingface_commit(watch.repository, watch.ref or "main")
            if resolved is not None and resolved == watch.pinned_revision:
                revision, observed_at = resolved, None
            else:
                repository = quote(watch.repository, safe="/")
                # The commit the resolver saw, not a head that moved since.
                asked = resolved or watch.ref
                suffix = f"/revision/{quote(asked, safe='')}" if asked else ""
                document = client.json(
                    f"https://huggingface.co/api/models/{repository}{suffix}",
                    "huggingface",
                )
                revision = _required_string(document, "sha", "model")
                # A renamed Model repository reaches this read: the resolver names no
                # commit for the old name.
                name = document.get("id") if isinstance(document, dict) else None
                if (
                    isinstance(name, str)
                    and name.lower() != watch.repository.lower()
                    and watch.entity.startswith("model/")
                ):
                    raise RenamedRepository(watch.repository, name)
                modified = (
                    document.get("lastModified") if isinstance(document, dict) else None
                )
                observed_at = modified if isinstance(modified, str) else None
            upstream_url = f"https://huggingface.co/{watch.repository}/tree/{revision}"
        if watch.release_source is None and not SHA.fullmatch(revision):
            raise RuntimeError("provider returned a non-Git revision")
        status = "current" if revision == watch.pinned_revision else "advanced"
        detail = None
        if (
            status == "advanced"
            and watch.release_source is None  # its pin was asked above
            and not _pinned_exists(client, watch)
        ):
            status = "missing"
            detail = "pinned revision is no longer resolvable"
        return Observation(
            **common,
            observed_revision=revision,
            observed_version=observed_version,
            observed_at=observed_at,
            upstream_url=upstream_url,
            status=status,
            detail=detail,
            pin_gone=status == "missing",
        )
    except RemoteNotFound as error:
        return Observation(
            **common,
            observed_revision=None,
            observed_version=None,
            observed_at=None,
            upstream_url=None,
            status="missing",
            detail=(
                str(error)
                if isinstance(error, RenamedRepository | PinGone)
                else "upstream repository, release, or revision was not found"
            ),
            renamed_to=(
                error.current if isinstance(error, RenamedRepository) else None
            ),
            pin_gone=isinstance(error, PinGone),
        )
    except RuntimeError as error:
        # A rate-limited or unreachable provider is "not checked this run", not a fault.
        return Observation(
            **common,
            observed_revision=None,
            observed_version=None,
            observed_at=None,
            upstream_url=None,
            status="unchecked" if isinstance(error, UpstreamBusy) else "error",
            detail=str(error)[:256],
        )


def report(
    observations: list[Observation],
    checked_at: str,
    embedded: dict[str, object] | None = None,
    signals: CreatorSignals | None = None,
) -> dict[str, object]:
    counts = Counter(observation.status for observation in observations)
    return {
        "schema_version": 2,
        "checked_at": checked_at,
        "counts": {
            status: counts.get(status, 0)
            for status in (
                "current",
                "advanced",
                "missing",
                "untracked",
                "unchecked",
                "error",
            )
        },
        "observations": [asdict(observation) for observation in observations],
        "embedded_inputs": embedded
        or {"coverage": {"scope": "not collected"}, "recipes": []},
        "creator_signals": (signals or CreatorSignals()).model_dump(mode="json"),
    }


def _items(inventory: dict[str, object]) -> Iterable[dict[str, object]]:
    records = inventory.get("recipes", [])
    for recipe in records if isinstance(records, list) else []:
        if isinstance(recipe, dict) and isinstance(recipe.get("inputs"), list):
            for item in recipe["inputs"]:
                if isinstance(item, dict) and isinstance(item.get("repository"), str):
                    yield item


def embedded_repositories(inventory: dict[str, object]) -> set[str]:
    """The GitHub repositories the embedded inputs name (to prefetch their facts)."""
    return {str(item["repository"]) for item in _items(inventory)}


def observe_embedded_heads(
    inventory: dict[str, object], facts: Callable[[str], RepoFacts]
) -> None:
    """Attach advertised GitHub default-branch candidates without retargeting pins.

    ``facts`` is the run's repository lookup (one GraphQL batch per many repositories,
    read with the run's own token).
    """
    memo: dict[str, tuple[str | None, str | None, str | None, str | None, bool]] = {}
    candidate_counts: Counter[str] = Counter()
    for item in _items(inventory):
        repository = str(item["repository"])
        if repository not in memo:
            try:
                found = facts(repository)
                if found.head is None:
                    raise RuntimeError("the repository has no default-branch head")
                memo[repository] = (
                    found.head.oid,
                    found.head.committed_at,
                    f"https://github.com/{repository}/commit/{found.head.oid}",
                    None,
                    found.archived,
                )
            except (RepositoryMissing, UpstreamUnanswered, RuntimeError) as error:
                detail = (
                    f"repository not found: {repository}"
                    if isinstance(error, RepositoryMissing)
                    else str(error)
                )
                memo[repository] = (None, None, None, detail[:256], False)
        observed, observed_at, url, error_text, archived = memo[repository]
        item["candidate_channel"] = "advertised-default-branch"
        item["candidate_revision"] = observed
        item["candidate_observed_at"] = observed_at
        item["candidate_url"] = url
        pinned = item.get("revision")
        if error_text:
            item["candidate_status"] = "unknown"
            item["candidate_reason"] = (
                "default-branch observation failed; retained the embedded pin: "
                + error_text
            )
        elif observed is None:
            item["candidate_status"] = "unknown"
            item["candidate_reason"] = "provider returned no advertised head"
        elif not isinstance(pinned, str):
            item["candidate_status"] = "no-immutable-pin"
            item["candidate_reason"] = (
                "default-branch head is review evidence; the Dockerfile source has no recognized immutable commit"
            )
        elif observed == pinned:
            item["candidate_status"] = "same"
            item["candidate_reason"] = (
                "advertised default branch is at the embedded commit"
            )
        else:
            item["candidate_status"] = "advanced"
            item["candidate_reason"] = (
                "default branch advanced; candidate is review evidence only. Retain specialized behavior until compatibility is established; no embedded pin was changed"
            )
        if archived:
            # Keep the candidate evidence of an advanced pin; mark the rest.
            note = "the repository is archived upstream"
            if item["candidate_status"] == "advanced":
                item["candidate_reason"] += "; " + note
            else:
                item["candidate_status"] = "archived"
                item["candidate_reason"] = note
        candidate_counts[str(item["candidate_status"])] += 1
    coverage = inventory.get("coverage")
    if isinstance(coverage, dict):
        coverage["counts_by_candidate_status"] = dict(sorted(candidate_counts.items()))

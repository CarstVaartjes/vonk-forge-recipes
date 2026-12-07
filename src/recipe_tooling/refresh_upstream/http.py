"""The HTTP client of the upstream refresh."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from recipe_tooling import github_facts
from recipe_tooling.kit_pins import upstream as kit_providers
from recipe_tooling.upstream_clients import (
    ProviderDecodeError,
    ProviderHttpError,
    ProviderJson,
    huggingface_commit,
)

# ---------------------------------------------------------------------------
# HTTP with conditional requests
# ---------------------------------------------------------------------------


class NotFound(RuntimeError):
    """HTTP 404; ``message`` is the provider's own explanation when it gave one."""

    def __init__(self, url: str, message: str = "") -> None:
        super().__init__(url)
        self.message = message


def _error_message(error: ProviderHttpError) -> str:
    """The ``message`` of a provider's JSON error body ('' when there is none)."""
    try:
        body = json.loads(error.body)
        return str(body.get("message", "")) if isinstance(body, dict) else ""
    except ValueError:
        return ""


class AccessRestricted(RuntimeError):
    """An anonymous provider request requires access the catalog does not bind."""


class Http:
    """GET JSON through one ``ProviderJson`` whose cache persists between runs.

    Answers of commit-addressed URLs are kept forever, others by ETag; ``save`` keeps
    only what a complete run used (``ProviderJson.kept_cache``).
    """

    def __init__(
        self,
        *,
        github_token: str | None,
        hf_token: str | None,
        cache_path: Path | None,
    ) -> None:
        self.cache_path = cache_path
        self.cache: dict[str, dict[str, Any]] = {}
        if cache_path and cache_path.is_file():
            try:
                self.cache = json.loads(cache_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                self.cache = {}
        self.client = ProviderJson(
            user_agent="vonk-forge-refresh-upstream/1",
            timeout=30,
            tokens={"github": github_token, "huggingface": hf_token},
            cache=self.cache,
        )
        self.kit_source: Any = None  # kit_upstream: one per run
        self.commits: dict[str, str | None] = {}  # the resolver's answers this run
        # What each GitHub repository is now (release, tags, head, archived): one
        # GraphQL batch per BATCH repositories, prefetched by the run.
        self.facts = github_facts.GitHubFacts(github_token)

    def save(self, *, complete: bool) -> None:
        """Persist the cache; ``complete``: every recipe was assessed this run."""
        if self.cache_path is None:
            return
        kept = self.client.kept_cache(complete=complete)
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.cache_path.write_text(json.dumps(kept), encoding="utf-8")

    def json(
        self, url: str, provider: str, *, anonymous: bool = False, stored: bool = True
    ) -> Any:
        try:
            return self.client.get(url, provider, anonymous=anonymous, stored=stored)
        except ProviderHttpError as error:
            if anonymous and error.code in {401, 403}:
                raise AccessRestricted(
                    f"anonymous provider request returned HTTP {error.code}"
                ) from error.error
            if error.code == 404:
                raise NotFound(url, _error_message(error)) from error.error
            raise RuntimeError(f"HTTP {error.code} for {url}") from error.error
        except ProviderDecodeError as error:
            raise RuntimeError(f"request failed for {url}: {error}") from error

    def huggingface_commit(self, repo: str) -> str | None:
        """A public model's default-branch commit from the resolver; None: ask the API.

        Asked once per repository per run (a Model and the kits that declare it).
        """
        key = repo.lower()
        if key not in self.commits:
            self.commits[key] = huggingface_commit(repo)
        return self.commits[key]

    def repo_facts(self, repo: str) -> github_facts.RepoFacts:
        """The run's facts of ``repo``; a repository GitHub does not know is ``NotFound``."""
        try:
            return self.facts.get(repo)
        except github_facts.RepositoryMissing as error:
            raise NotFound(f"https://github.com/{repo}") from error

    def github(self, path: str, *, stored: bool = True) -> Any:
        return self.json(f"https://api.github.com/{path}", "github", stored=stored)


def kit_upstream(http: Http) -> Any:
    """Where a kit's declared dependencies are resolved: GitHub, Hugging Face, registries.

    One per run (kept on ``http``), so a registry answer is fetched once for every recipe.
    """
    found = getattr(http, "kit_source", None)
    if found is None:
        found = kit_providers.Upstream(
            kit_providers.GitHub(http.github),
            kit_providers.HuggingFace(
                lambda path: http.json(
                    f"https://huggingface.co/api/{path}", "huggingface", anonymous=True
                ),
                commit=http.huggingface_commit,
            ),
            kit_providers.Registry(kit_providers.fetch),
        )
        http.kit_source = found
    return found

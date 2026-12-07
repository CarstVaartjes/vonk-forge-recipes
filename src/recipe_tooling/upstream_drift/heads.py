"""Observing the heads of the embedded references."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterable

from recipe_tooling.github_facts import RepoFacts, RepositoryMissing
from recipe_tooling.upstream_http import UpstreamUnanswered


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

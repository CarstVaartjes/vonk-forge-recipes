"""Creator signals: supersession and new repositories."""

from __future__ import annotations

import base64
import binascii
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

from recipe_tooling import creator_licence
from recipe_tooling.qualification.documents import creators
from recipe_tooling.upstream_drift.model import (
    GITHUB_REPO_LINK,
    LISTING_PAGE_SIZE,
    MAX_LISTING_PAGES,
    MODEL_NAME_REACH,
    NEW_REPO_WINDOW,
    NON_OWNER_SEGMENTS,
    NON_REPO_PAGES,
    NOTICE_HEAD_LINES,
    NOTICE_WORDS,
    SIGNAL_WORKERS,
    VERSION_OR_SIZE,
    CreatorFinding,
    CreatorSignals,
    Observation,
    RemoteNotFound,
    SignalError,
    Watch,
)
from recipe_tooling.upstream_drift.observe import (
    ProviderClient,
    _required_string,
    repo_facts,
)


def _finding(
    kind: Literal["supersession", "new-repo"],
    source: str,
    linked: str,
    **fields: Any,
) -> CreatorFinding:
    return CreatorFinding(
        kind=kind,
        dedupe_key=f"{kind}:{source}:{linked}".lower(),
        linked_repo=linked,
        **fields,
    )


def find_supersession(
    readme: str, source_repo: str, commit: str
) -> CreatorFinding | None:
    """Return the first notice block in the README head that links another repo."""
    head = "\n".join(readme.splitlines()[:NOTICE_HEAD_LINES])
    for block in re.split(r"\n\s*\n", head):
        if not NOTICE_WORDS.search(block):
            continue
        for owner, name, page in GITHUB_REPO_LINK.findall(block):
            linked = f"{owner}/{name}"
            if (
                owner in NON_OWNER_SEGMENTS
                or page in NON_REPO_PAGES
                or linked.lower() == source_repo.lower()
            ):
                continue
            return _finding(
                "supersession",
                source_repo,
                linked,
                source_repo=source_repo,
                source_commit=commit,
                linked_commit=None,
                recipe_slugs=[],
                matched_family=None,
                detail=re.sub(r"[>#*\s]+", " ", block).strip()[:200],
            )
    return None


def _tokens(text: str) -> set[str]:
    return set(_ordered_tokens(text))


def _ordered_tokens(text: str) -> list[str]:
    return [t for t in re.split(r"[^a-z0-9]+", text.lower()) if t]


def _names_slug_token(token: str, slug_token: str) -> bool:
    """A repo token names a slug token when equal or followed by a digit (qwen4, qwen4spark)."""
    return token == slug_token or (
        token.startswith(slug_token) and token[len(slug_token)].isdigit()
    )


def _as_model_name(tokens: list[str], slug_token: str) -> bool:
    """Whether any naming of the slug token reads as a model name, not a word in prose."""
    return any(
        _names_slug_token(token, slug_token)
        and (
            any(c.isdigit() for c in token)
            or any(
                VERSION_OR_SIZE.match(t)
                for t in tokens[i + 1 : i + 1 + MODEL_NAME_REACH]
            )
        )
        for i, token in enumerate(tokens)
    )


def _first_naming(name: list[str], description: list[str], family: str) -> int | None:
    """Index of the first repo token naming the family, name before description.

    None unless every slug token is named, and one in the repository name or as a
    model name in the description.
    """
    parts = _tokens(family)
    if not any(
        any(_names_slug_token(t, part) for t in name)
        or _as_model_name(description, part)
        for part in parts
    ):
        return None
    tokens = name + description
    firsts: list[int] = []
    for part in parts:
        hit = next(
            (i for i, t in enumerate(tokens) if _names_slug_token(t, part)), None
        )
        if hit is None:
            return None
        firsts.append(hit)
    return min(firsts)


def match_new_repos(
    owner: str,
    listing: object,
    now: datetime,
    families: set[str],
    pinned: set[str],
) -> list[CreatorFinding]:
    """Flag repos created inside the window that name a carried family.

    A family matches when every token of its slug is a token of the repo name or
    description, or the start of one that continues with a digit (``qwen4``), and it is
    named in the repository name, or in the description with a digit or a version or
    size closely after it (``Mistral 5``), so a plain word in prose ("no build step") is
    no match. The longest matching slug wins; among equals, the family named first
    (name before description).
    """
    if not isinstance(listing, list):
        raise TypeError("repository listing is not a list")
    found: list[CreatorFinding] = []
    for item in listing:
        if not isinstance(item, dict) or item.get("fork"):
            continue
        name, created = item.get("name"), item.get("created_at")
        if not isinstance(name, str) or not isinstance(created, str):
            continue
        if now - datetime.fromisoformat(created) > NEW_REPO_WINDOW:
            continue
        linked = f"{owner}/{name}"
        if linked.lower() in pinned:
            continue
        description = item.get("description")
        named = _ordered_tokens(name)
        described = _ordered_tokens(description if isinstance(description, str) else "")
        matches = {
            f: i
            for f in families
            if (i := _first_naming(named, described, f)) is not None
        }
        if matches:
            family = min(matches, key=lambda f: (-len(_tokens(f)), matches[f], f))
            found.append(
                _finding(
                    "new-repo",
                    owner,
                    linked,
                    source_repo=None,
                    source_commit=None,
                    linked_commit=None,
                    recipe_slugs=[],
                    matched_family=family,
                    detail=f"created {created}: {description or '-'}"[:200],
                )
            )
    return found


def _recent_repos(
    client: ProviderClient, owner: str, now: datetime
) -> tuple[list[object], bool]:
    """Newest-first listing, paged until a repo falls outside the window.

    The flag is True when MAX_LISTING_PAGES ended the paging instead.
    """
    repos: list[object] = []
    for page in range(1, MAX_LISTING_PAGES + 1):
        batch = client.json(
            f"https://api.github.com/users/{owner}/repos?sort=created&direction=desc"
            f"&per_page={LISTING_PAGE_SIZE}&page={page}&type=owner",
            "github",
        )
        if not isinstance(batch, list):
            raise TypeError("repository listing is not a list")
        repos.extend(batch)
        oldest = (
            batch[-1].get("created_at")
            if batch and isinstance(batch[-1], dict)
            else None
        )
        if (
            len(batch) < LISTING_PAGE_SIZE
            or not isinstance(oldest, str)
            or now - datetime.fromisoformat(oldest) > NEW_REPO_WINDOW
        ):
            return repos, False
    return repos, True


def _head(client: ProviderClient, repository: str) -> str:
    """The default-branch head, from the audit's repository facts (one GraphQL batch)."""
    head = repo_facts(client, repository).head
    if head is None:
        raise RuntimeError(f"{repository} has no default-branch head")
    return head.oid


def _readme_notice(client: ProviderClient, repository: str) -> CreatorFinding | None:
    commit = _head(client, repository)
    document = client.json(
        f"https://api.github.com/repos/{repository}/readme?ref={commit}", "github"
    )
    content = _required_string(document, "content", "readme")
    try:
        text = base64.b64decode(content).decode("utf-8", errors="replace")
    except binascii.Error as error:
        raise RuntimeError(f"readme is not base64: {error}") from error
    return find_supersession(text, repository, commit)


def _creator_owners(root: Path) -> list[str]:
    """The GitHub accounts the creator displays claim: the accounts we follow."""

    owners: dict[str, str] = {}
    for creator in creators(root).values():
        for owner in creator.owners:
            host, _, account = owner.partition("/")
            if host == "github.com" and account:
                owners.setdefault(account.lower(), account)
    return sorted(owners.values(), key=str.lower)


def model_source_findings(
    observations: list[Observation], watches: list[Watch]
) -> list[CreatorFinding]:
    """One finding per Model repository that has another name now, and per pinned
    revision that is gone: the Controller fetches a Model by both. Recipe and kit
    references are never fetched, so they file nothing."""
    moved: dict[tuple[str, str | None], list[Observation]] = {}
    for seen in observations:
        if seen.entity.startswith("model/") and (seen.renamed_to or seen.pin_gone):
            pin = seen.pinned_revision if seen.pin_gone else None
            moved.setdefault((seen.repository.lower(), pin), []).append(seen)
    found: list[CreatorFinding] = []
    for (_, pin), group in moved.items():
        first = group[0]
        models = {seen.entity for seen in group}
        if pin:
            kind, label, told = "pin-gone", "upstream-pin-gone", "no longer has"
        else:
            kind, label, told = "renamed", "upstream-renamed", "is now"
        linked = first.renamed_to or first.repository
        gone_or_new = pin or linked
        found.append(
            CreatorFinding(
                kind=kind,
                label=label,
                dedupe_key=f"{kind}:{first.repository}:{gone_or_new}".lower(),
                source_repo=first.repository,
                source_commit=pin,
                linked_repo=linked,
                linked_commit=first.observed_revision,
                recipe_slugs=sorted(
                    w.entity.rsplit("/", 1)[1]
                    for w in watches
                    if w.entity.startswith("recipe/") and models.intersection(w.models)
                ),
                matched_family=None,
                detail=(
                    f"{first.repository} {told} {gone_or_new} "
                    f"({', '.join(sorted(models))})"
                ),
            )
        )
    return found


def own_facts(
    signals: CreatorSignals, client: ProviderClient, recorded: frozenset[str]
) -> CreatorSignals:
    """``signals`` as anyone may read them: a finding about a repository whose licence
    excludes Claude keeps our own facts and drops what it quotes from upstream. One
    whose licence gets no answer is an error this run, never an unchecked quote. A
    renamed or vanished Model source quotes nothing."""

    def get(path: str) -> object:
        try:
            return client.json(f"https://api.github.com/{path}", "github")
        except RemoteNotFound:
            return None

    findings: list[CreatorFinding] = []
    errors = list(signals.signal_errors)
    for finding in signals.findings:
        if finding.kind not in {"supersession", "new-repo", "kit-moved"}:
            findings.append(finding)
            continue
        repos = sorted(
            {finding.source_repo or finding.linked_repo, finding.linked_repo}
        )
        try:
            barred = [
                repo
                for repo in repos
                if creator_licence.read(get, repo, recorded=recorded).excludes_claude
            ]
        except (RuntimeError, KeyError, TypeError, ValueError) as error:
            errors.append(
                SignalError(
                    subject=finding.dedupe_key, detail=f"licence: {error}"[:256]
                )
            )
            continue
        findings.append(
            finding.model_copy(
                update={
                    "excludes_claude": True,
                    "detail": "what changed is withheld, because the licence of "
                    f"{', '.join(barred)} excludes Claude or could not be read; only the "
                    "Gemini agent opens that repository",
                    "changed_files": [],
                    "readme_added": [],
                }
            )
            if barred
            else finding
        )
    return CreatorSignals(findings=findings, signal_errors=errors)


def scan_creator_signals(
    root: Path, watches: list[Watch], client: ProviderClient, now: datetime
) -> CreatorSignals:
    """Report creator findings; a failure is recorded per item and never hides the rest."""
    repositories = sorted({w.repository for w in watches if w.provider == "github"})
    pinned = {repository.lower() for repository in repositories}
    family_models: dict[str, set[str]] = {}
    for watch in watches:
        if watch.family:
            family_models.setdefault(watch.family, set()).add(watch.entity)
    try:
        owners = _creator_owners(root)
    except (OSError, ValueError) as error:
        owners = []
        owner_error = SignalError(subject="display/creators", detail=str(error)[:256])
    else:
        owner_error = None

    def head(repository: str) -> str | None:
        try:
            return _head(client, repository)
        except (RemoteNotFound, RuntimeError, KeyError, TypeError):
            return None

    def notice(repository: str) -> list[CreatorFinding | SignalError]:
        slugs = sorted(
            w.entity.rsplit("/", 1)[1]
            for w in watches
            if w.entity.startswith("recipe/")
            and w.repository.lower() == repository.lower()
        )
        try:
            found = _readme_notice(client, repository)
        except (RemoteNotFound, RuntimeError, KeyError, TypeError) as error:
            return [SignalError(subject=repository, detail=str(error)[:256])]
        if found is None:
            return []
        return [
            found.model_copy(
                update={
                    "recipe_slugs": slugs,
                    "linked_commit": head(found.linked_repo),
                }
            )
        ]

    def recent(owner: str) -> list[CreatorFinding | SignalError] | SignalError:
        try:
            repos, capped = _recent_repos(client, owner, now)
            found = match_new_repos(
                owner,
                repos,
                now,
                set(family_models),
                pinned,
            )
        except (RemoteNotFound, RuntimeError, TypeError, ValueError, KeyError) as error:
            return SignalError(subject=owner, detail=str(error)[:256])
        matched: list[CreatorFinding | SignalError] = [
            f.model_copy(
                update={
                    "recipe_slugs": sorted(
                        w.entity.rsplit("/", 1)[1]
                        for w in watches
                        if w.entity.startswith("recipe/")
                        and family_models[str(f.matched_family)].intersection(w.models)
                    ),
                    "linked_commit": head(f.linked_repo),
                }
            )
            for f in found
        ]
        if capped:
            matched.append(
                SignalError(
                    subject=owner,
                    detail=f"listing stopped at {MAX_LISTING_PAGES} pages; older repos in the window were not seen",
                )
            )
        return matched

    # Independent sources: one bounded pool; each item keeps its own outcome.
    with ThreadPoolExecutor(max_workers=SIGNAL_WORKERS) as pool:
        jobs = [pool.submit(notice, repository) for repository in repositories]
        jobs += [pool.submit(recent, owner) for owner in owners]
        outcomes = [job.result() for job in jobs]
    result = CreatorSignals()
    if owner_error is not None:
        result.signal_errors.append(owner_error)
    for outcome in outcomes:
        for item in [outcome] if isinstance(outcome, SignalError) else outcome:
            if isinstance(item, SignalError):
                result.signal_errors.append(item)
            else:
                result.findings.append(item)
    return result

"""One JSON client for the provider APIs (GitHub, Hugging Face) over ``upstream_http.fetch``.

The refresh and the drift check each read provider JSON with the same request shape,
token handling, bounded read and decoding; they differ only in the user agent, the
timeout, the size bound and whether a cache is kept. Those are arguments here, so
each caller passes the values it always used. A failed answer raises ``ProviderHttpError``
or ``ProviderDecodeError`` and the caller words it as it always did.

The cache (when kept) holds two kinds of entry. A URL that names only full commit SHAs
(``IMMUTABLE_URL``: a commit, a compare of two commits, a file or tree at a commit) has
one answer forever, so its 200 is stored and never asked again (a 404 is not stored: a
commit can be published later). Any other URL keeps its ETag and is revalidated. Within
a run each URL is asked once (single-flight): concurrent callers wait for the first
caller's answer, and a definitive refusal is remembered for the run too.
"""

from __future__ import annotations

import json
import re
import threading
import urllib.error
import urllib.request
from collections.abc import Callable
from concurrent.futures import Future
from contextlib import AbstractContextManager
from typing import Any
from urllib.parse import quote

from recipe_tooling.upstream_http import fetch, open_unredirected

_SHA = r"[0-9a-f]{40}"
_COMMIT = re.compile(_SHA)
#: A provider URL whose answer is fixed: it names only full commit SHAs.
IMMUTABLE_URL = re.compile(
    r"^https://api\.github\.com/repos/[^/?]+/[^/?]+/(?:"
    rf"commits/{_SHA}"
    rf"|compare/{_SHA}\.\.\.{_SHA}(?:\?[^?]*)?"
    rf"|contents/[^?]+\?ref={_SHA}"
    rf"|readme\?ref={_SHA}"
    rf"|git/(?:trees|blobs)/{_SHA}(?:\?[^?]*)?"
    r")$"
    rf"|^https://huggingface\.co/api/models/[^?]+/revision/{_SHA}$"
)
# Answers above this size are not kept in the cache (a run still uses them).
MAX_CACHED_BYTES = 2_000_000


class ProviderHttpError(RuntimeError):
    """The provider answered with an HTTP error status."""

    def __init__(self, url: str, error: urllib.error.HTTPError) -> None:
        super().__init__(f"HTTP {error.code} for {url}")
        self.url = url
        self.code = error.code
        self.error = error
        # Read once: a refusal remembered for the run is raised to later callers too.
        try:
            self.body = error.read()
        except (OSError, ValueError):
            self.body = b""


class ProviderDecodeError(RuntimeError):
    """The provider's answer is not JSON."""


class ProviderTooLarge(ProviderDecodeError):
    """The provider's answer exceeds the size bound."""


class ProviderJson:
    """GET JSON with an optional cache, a size bound and a single-flight per-run memo.

    Explicit per-run state: ``memo`` (answered), ``refused`` (a definitive refusal),
    ``pending`` (being asked), ``touched`` (cache keys this run used) and ``unanswered``
    (some read got no answer: the run is incomplete, so its cache is not pruned).
    """

    def __init__(
        self,
        *,
        user_agent: str,
        timeout: float,
        tokens: dict[str, str | None] | None = None,
        max_bytes: int | None = None,
        cache: dict[str, dict[str, Any]] | None = None,
        github_api_version: str | None = None,
        opener: Callable[..., AbstractContextManager[Any]] | None = None,
        sleep: Callable[[float], None] | None = None,
    ) -> None:
        self.user_agent = user_agent
        self.timeout = timeout
        self.tokens = tokens or {}
        self.max_bytes = max_bytes
        self.cache = cache
        self.github_api_version = github_api_version
        self.opener = opener
        self.sleep = sleep
        self.lock = threading.Lock()
        self.memo: dict[str, object] = {}
        self.refused: dict[str, RuntimeError] = {}
        self.pending: dict[str, Future[object]] = {}
        self.touched: set[str] = set()
        self.unanswered = False

    def headers(self, provider: str, token: str | None) -> dict[str, str]:
        headers = {
            "Accept": "application/vnd.github+json"
            if provider == "github"
            else "application/json",
            "User-Agent": self.user_agent,
        }
        if token:
            headers["Authorization"] = f"Bearer {token}"
        if provider == "github" and self.github_api_version:
            headers["X-GitHub-Api-Version"] = self.github_api_version
        return headers

    def get(self, url: str, provider: str, *, anonymous: bool = False) -> Any:
        """The answer for ``url``, asked at most once per run however many callers ask."""
        key = f"{url}#anonymous" if anonymous else url
        with self.lock:
            if key in self.memo:
                return self.memo[key]
            if key in self.refused:
                raise self.refused[key]
            waiting = self.pending.get(key)
            asking: Future[object] = Future()
            if waiting is None:
                self.pending[key] = asking
        if waiting is not None:
            return waiting.result()  # the first caller's answer, or its error
        try:
            value = self._ask(key, url, provider, anonymous=anonymous)
        except (ProviderHttpError, ProviderDecodeError) as error:
            with self.lock:
                self.refused[key] = error
                del self.pending[key]
            asking.set_exception(error)
            raise
        except BaseException as error:
            with self.lock:
                self.unanswered = True
                del self.pending[key]
            asking.set_exception(error)
            raise
        with self.lock:
            self.memo[key] = value
            del self.pending[key]
        asking.set_result(value)
        return value

    def _ask(self, key: str, url: str, provider: str, *, anonymous: bool) -> Any:
        immutable = IMMUTABLE_URL.match(url) is not None
        with self.lock:
            cached = self.cache.get(key) if self.cache is not None else None
            if cached is not None:
                self.touched.add(key)
        if cached is not None and "etag" not in cached:
            return cached["body"]  # an immutable answer: never asked again
        token = None if anonymous else self.tokens.get(provider)
        headers = self.headers(provider, token)
        if cached:
            headers["If-None-Match"] = cached["etag"]
        request = urllib.request.Request(url, headers=headers)
        limit = self.max_bytes

        def read(response: Any) -> tuple[bytes, str | None]:
            payload = response.read() if limit is None else response.read(limit + 1)
            etag = response.headers.get("ETag") if self.cache is not None else None
            return payload, etag

        try:
            payload, etag = fetch(
                request,
                read,
                timeout=self.timeout,
                opener=self.opener,
                sleep=self.sleep,
            )
        except urllib.error.HTTPError as error:
            if error.code == 304 and cached:
                return cached["body"]
            raise ProviderHttpError(url, error) from error
        if limit is not None and len(payload) > limit:
            raise ProviderTooLarge(f"provider response exceeds {limit} bytes")
        try:
            value = json.loads(payload)
        except json.JSONDecodeError as error:
            raise ProviderDecodeError(str(error)) from error
        if self.cache is not None and len(payload) < MAX_CACHED_BYTES:
            entry = (
                {"body": value}
                if immutable
                else {"etag": etag, "body": value}
                if etag
                else None
            )
            if entry is not None:
                with self.lock:
                    self.cache[key] = entry
                    self.touched.add(key)
        return value

    def kept_cache(self, *, complete: bool) -> dict[str, dict[str, Any]]:
        """What to persist: after a complete run only what it used, else everything.

        A run that got no answer somewhere (or that the caller knows stopped short)
        used less than it needs, so it never shrinks the cache the next run relies on.
        """
        with self.lock:
            if self.cache is None:
                return {}
            if self.unanswered or not complete:
                return dict(self.cache)
            return {k: v for k, v in self.cache.items() if k in self.touched}


#: A file every Hugging Face repository has from its creation.
RESOLVER_FILE = ".gitattributes"


def huggingface_commit(
    repo: str,
    revision: str = "main",
    *,
    opener: Callable[..., Any] | None = None,
    sleep: Callable[[float], None] | None = None,
    timeout: float = 20,
) -> str | None:
    """The commit ``revision`` of a public Hugging Face model is at, from the resolver.

    ``HEAD /{repo}/resolve/{revision}/.gitattributes`` answers a public repository with a
    redirect that carries ``x-repo-commit``, from the resolver's quota (six times the
    API's). None when it does not say (gated 401, private, disabled, missing, no such
    file): the caller asks the API. A busy or unavailable resolver raises as ``fetch``
    does.
    """
    request = urllib.request.Request(
        f"https://huggingface.co/{quote(repo, safe='/')}/resolve/"
        f"{quote(revision, safe='')}/{RESOLVER_FILE}",
        headers={"User-Agent": "vonk-forge-recipes/1"},
        method="HEAD",
    )
    try:
        headers = fetch(
            request,
            lambda response: response.headers,
            opener=opener or open_unredirected,
            sleep=sleep,
            timeout=timeout,
        )
    except urllib.error.HTTPError as error:
        if not 300 <= error.code < 400:
            return None
        headers = error.headers
    commit = headers.get("x-repo-commit") if headers is not None else None
    return commit if isinstance(commit, str) and _COMMIT.fullmatch(commit) else None

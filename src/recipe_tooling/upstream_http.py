"""The one place the tools open a provider URL: bounded retry, never a false finding.

Every failed open is classified once (``classify``, ``Failure``):

- rate limited: 429, 503, or GitHub's 403 rate limit (``x-ratelimit-remaining: 0``,
  ``Retry-After``, or a "rate limit" message). Retried with exponential backoff and jitter,
  honouring ``Retry-After`` (seconds or an HTTP date) or ``x-ratelimit-reset``. If it
  persists the item is "not checked this run" (``UpstreamBusy``) and the host is remembered
  as busy for the advised time, so the rest of the run does not queue behind it.
- unavailable: 500, 502, 504, or a dropped or timed-out connection. Retried the same way;
  if it persists, ``UpstreamUnavailable``. The drift check reports it as an error (an
  outage is worth seeing); the refresh and the kit pins catch both as
  ``UpstreamUnanswered`` and leave the item for the next run.
- definitive: any other answer (404, a refusal such as a 403 on a private repository, a
  certificate error). Raised at once, for the caller to judge.

Every open is also counted (``LEDGER``): by host, with or without a credential, and by
answer (304s and errors included), with the quota the provider last reported. A 304 is
free on GitHub only when authorized; a 404 is never cached, so it is billed every run.
``ledger_report`` gives the run summary its lines and its warnings.
"""

from __future__ import annotations

import http.client
import io
import random
import re
import socket
import ssl
import threading
import time
import urllib.request
from collections import Counter
from collections.abc import Callable
from email.utils import parsedate_to_datetime
from enum import StrEnum
from typing import Any, NamedTuple
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit

UNAVAILABLE_CODES = frozenset({500, 502, 504})
BUSY_CODES = frozenset({429, 503})
ATTEMPTS = 4
MAX_WAIT_SECONDS = 30.0
# GitHub's advice for a secondary rate limit that names no wait: at least a minute.
SECONDARY_LIMIT_WAIT_SECONDS = 60.0
MAX_ERROR_BODY = 65536

# The warning threshold: a provider quota with less than this share left at the end of a
# run is reported (the pool is shared with every other reader of the same credential).
LOW_QUOTA_SHARE = 0.25
# The answer recorded for an open that got no HTTP status (a dropped connection) and for
# a read refused before sending because the host was rate limited earlier in the run.
NO_ANSWER = "no answer"
NOT_SENT_BUSY = "not sent (busy)"

# Busy memory per quota pool: (host, authorized, pool). One pool's limit never stops
# another (GitHub REST vs GraphQL, the Hugging Face API vs its resolver).
_busy_until: dict[tuple[str, bool, str], float] = {}
_lock = threading.Lock()


class Quota(NamedTuple):
    """What a provider said of its rate limit in one answer (None: not stated)."""

    resource: str | None
    limit: int | None
    remaining: int | None
    used: int | None


_HF_RATE = re.compile(r'"(?P<resource>[^"]+)"\s*;\s*r=(?P<remaining>\d+)')
_HF_POLICY = re.compile(r";\s*q=(?P<limit>\d+)")


def _number(value: str | None) -> int | None:
    return int(value) if value is not None and value.isdigit() else None


def read_quota(headers: Any) -> Quota | None:
    """GitHub's ``x-ratelimit-*`` or Hugging Face's ``RateLimit`` headers, if present."""
    if not headers:
        return None
    if headers.get("x-ratelimit-limit") is not None:
        used = _number(headers.get("x-ratelimit-used"))
        return Quota(
            headers.get("x-ratelimit-resource"),
            _number(headers.get("x-ratelimit-limit")),
            _number(headers.get("x-ratelimit-remaining")),
            used,
        )
    rate = _HF_RATE.search(headers.get("RateLimit") or "")
    if rate is None:
        return None
    policy = _HF_POLICY.search(headers.get("RateLimit-Policy") or "")
    limit = None if policy is None else int(policy["limit"])
    remaining = int(rate["remaining"])
    return Quota(
        rate["resource"],
        limit,
        remaining,
        None if limit is None else limit - remaining,
    )


Origin = tuple[str, bool]  # (host, authorized)
Pool = tuple[str, bool, str]  # (host, authorized, quota resource): one rate-limit pool


class Ledger:
    """Every provider open of this run: by origin and answer, and the quota last stated.

    Explicit state per origin: the counted answers, the first and the last quota the
    provider stated, and how many opens were rate limited (or not sent because the host
    was). ``forget_busy`` clears it with the busy memory (a new run, or a test).
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.answers: Counter[tuple[str, bool, str]] = Counter()
        self.first_quota: dict[Pool, Quota] = {}
        self.last_quota: dict[Pool, Quota] = {}
        self.limited: Counter[Origin] = Counter()
        # Origins a reader found unanswered although the open itself succeeded (a body
        # that could not be read, a partial GraphQL answer).
        self.short: set[Origin] = set()

    def record(self, origin: Origin, answer: str, headers: Any = None) -> None:
        quota = read_quota(headers)
        with self._lock:
            self.answers[(*origin, answer)] += 1
            if quota is not None:
                pool = (*origin, quota.resource or "-")
                self.first_quota.setdefault(pool, quota)
                self.last_quota[pool] = quota

    def rate_limited(self, origin: Origin) -> None:
        with self._lock:
            self.limited[origin] += 1

    def clear(self) -> None:
        with self._lock:
            self.answers.clear()
            self.first_quota.clear()
            self.last_quota.clear()
            self.limited.clear()
            self.short.clear()

    def mark_unanswered(self, origin: Origin) -> None:
        """A reader got no usable answer from ``origin`` although the open succeeded."""
        with self._lock:
            self.short.add(origin)

    def unanswered(self) -> set[Origin]:
        """The origins where some read got no answer this run: rate limited, not sent
        (busy), no connection, a provider error (5xx), or marked by a reader."""
        with self._lock:
            return (
                set(self.limited)
                | self.short
                | {
                    (host, authorized)
                    for host, authorized, answer in self.answers
                    if answer == NO_ANSWER or answer.startswith("5")
                }
            )

    def snapshot(
        self,
    ) -> tuple[
        dict[tuple[str, bool, str], int],
        dict[Pool, Quota],
        dict[Pool, Quota],
        dict[Origin, int],
    ]:
        with self._lock:
            return (
                dict(self.answers),
                dict(self.first_quota),
                dict(self.last_quota),
                dict(self.limited),
            )

    def low_quota(self) -> list[tuple[Pool, Quota]]:
        """The pools whose last stated quota has less than ``LOW_QUOTA_SHARE`` left."""
        with self._lock:
            return [
                (pool, quota)
                for pool, quota in sorted(self.last_quota.items())
                if quota.limit
                and quota.remaining is not None
                and quota.remaining < LOW_QUOTA_SHARE * quota.limit
            ]


LEDGER = Ledger()


def _origin_name(host: str, *, authorized: bool) -> str:
    return f"`{host}` ({'authorized' if authorized else 'anonymous'})"


def ledger_report(ledger: Ledger = LEDGER) -> tuple[list[str], list[str]]:
    """The run summary's lines (one per origin) and its warnings.

    A warning is due when one of our credentials' quotas ended the run below
    ``LOW_QUOTA_SHARE``, or when any authorized open was rate limited: the next run then
    starts short, and other readers of the same pool (the drift audit, validation) are
    affected too. Anonymous origins are listed, never warned about.
    """
    answers, first, last, limited = ledger.snapshot()
    origins = sorted({(host, authorized) for host, authorized, _ in answers})
    lines: list[str] = []
    for origin in origins:
        counts = {a: n for (h, z, a), n in answers.items() if (h, z) == origin}
        line = (
            f"- {_origin_name(origin[0], authorized=origin[1])}: {sum(counts.values())} opens ("
            + ", ".join(f"{a}: {n}" for a, n in sorted(counts.items()))
            + ")"
        )
        for pool in sorted(p for p in last if p[:2] == origin):
            start, end = first[pool], last[pool]
            line += (
                f"; quota `{pool[2]}`: limit {end.limit}, used "
                f"{start.used} -> {end.used}, remaining {end.remaining}"
            )
        lines.append(line + ".")
    # Only our credentials' pools warn: an anonymous quota is per runner IP, shared
    # with strangers, and expected to run short; it shows in the lines above only.
    warnings = [
        f"{_origin_name(pool[0], authorized=pool[1])} ended the run with {quota.remaining} of "
        f"{quota.limit} left in its `{pool[2]}` quota"
        for pool, quota in ledger.low_quota()
        if pool[1]
    ]
    warnings += [
        f"{_origin_name(origin[0], authorized=origin[1])} rate limited {count} open(s) this run"
        for origin, count in sorted(limited.items())
        if origin[1]
    ]
    return lines, warnings


class UpstreamUnanswered(RuntimeError):
    """The provider gave no answer this run (rate limited or unavailable): not checked.

    Never a finding: the caller leaves the item as it is and the next run asks again.
    """


class UpstreamBusy(UpstreamUnanswered):
    """The provider kept answering "try later" (a rate limit)."""


class UpstreamUnavailable(UpstreamUnanswered):
    """The provider kept failing (5xx, dropped or timed-out connection) past the bound.

    The drift check reports it as an error (an outage is worth seeing); readers that
    only need "not checked this run" catch ``UpstreamUnanswered``.
    """


class Failure(StrEnum):
    """What a failed open means; ``classify`` is the one place that decides it."""

    # retried in bounds, then the host waits: UpstreamBusy
    RATE_LIMITED = "rate-limited"
    # retried in bounds, then UpstreamUnavailable
    UNAVAILABLE = "unavailable"
    # the provider's answer (or a bad certificate): raised as is
    DEFINITIVE = "definitive"


def forget_busy() -> None:
    """Drop the busy memory and the request ledger (a new run, or a test)."""
    with _lock:
        _busy_until.clear()
    LEDGER.clear()


def quota_pool(request: urllib.request.Request) -> tuple[str, bool, str]:
    """The quota a request spends: host, credential, and the provider's pool name
    (the ``resource`` the ledger reads from the answer: GitHub ``core``/``graphql``,
    Hugging Face ``api``/``resolvers``)."""
    path = urlsplit(request.full_url).path
    if request.host == "api.github.com":
        pool = "graphql" if path == "/graphql" else "core"
    elif request.host == "huggingface.co":
        pool = "api" if path.startswith("/api/") else "resolvers"
    else:
        pool = "-"
    return request.host, request.has_header("Authorization"), pool


def mark_busy(
    request: urllib.request.Request,
    headers: Any,
    clock: Callable[[], float] = time.time,
) -> None:
    """Remember the request's pool as busy for the wait its answer advises.

    For a provider that states a rate limit in a 200 answer (GitHub GraphQL's
    ``RATE_LIMITED`` error): the rest of the run does not ask that pool again.
    """
    advised = _advised(headers, clock())
    with _lock:
        _busy_until[quota_pool(request)] = clock() + (
            advised if advised is not None else MAX_WAIT_SECONDS
        )


def _advised(headers: Any, now: float) -> float | None:
    """The wait the provider asks for: ``Retry-After``, else GitHub's quota reset."""
    if not headers:
        return None
    value = headers.get("Retry-After")
    if not value:
        reset = headers.get("x-ratelimit-reset")
        if headers.get("x-ratelimit-remaining") != "0" or not reset:
            return None
        try:
            # A reset already past (clock skew) advises nothing: the usual backoff.
            return wait if (wait := float(reset) - now) > 0 else None
        except ValueError:
            return None
    try:
        return max(0.0, float(value))
    except ValueError:
        pass
    try:
        return max(0.0, parsedate_to_datetime(value).timestamp() - now)
    except (TypeError, ValueError):
        return None


def _transient(error: BaseException) -> bool:
    """A dropped or timed-out connection (also inside a ``URLError``); not a definitive answer.

    A TLS certificate failure is an answer about the peer, never retried.
    """
    if isinstance(error, URLError) and not isinstance(error, HTTPError):
        return (
            _transient(error.reason)
            if isinstance(error.reason, BaseException)
            else True
        )
    if isinstance(error, ssl.SSLCertVerificationError):
        return False
    return isinstance(
        error,
        (
            http.client.RemoteDisconnected,
            ConnectionError,
            TimeoutError,
            ssl.SSLEOFError,
            socket.gaierror,
        ),
    )


def _github_rate_limit(error: HTTPError) -> tuple[bool, HTTPError]:
    """Whether a 403 is GitHub's rate limit rather than a refusal.

    GitHub answers its primary limit (``x-ratelimit-remaining: 0``) and its secondary
    limits (``Retry-After``, or only a message) with 403 as well as 429. When the body has
    to be read to tell, a refusal comes back as an equal error whose body is still readable.
    """
    headers = error.headers
    if headers and (
        headers.get("Retry-After") or headers.get("x-ratelimit-remaining") == "0"
    ):
        return True, error
    if urlsplit(error.url or "").hostname != "api.github.com":
        return False, error  # another host's refusal, whatever its text says
    try:
        body = error.read(MAX_ERROR_BODY)
    except (OSError, ValueError):  # no body, or already closed
        return False, error
    if b"rate limit" in body.lower():
        return True, error
    return False, HTTPError(error.url, error.code, error.msg, headers, io.BytesIO(body))


def classify(error: BaseException) -> tuple[Failure, BaseException]:
    """The ``Failure`` of a failed open, and the error to raise when it is definitive."""
    if isinstance(error, HTTPError):
        if error.code in BUSY_CODES:
            return Failure.RATE_LIMITED, error
        if error.code in UNAVAILABLE_CODES:
            return Failure.UNAVAILABLE, error
        if error.code == 403:
            limited, error = _github_rate_limit(error)
            if limited:
                return Failure.RATE_LIMITED, error
        return Failure.DEFINITIVE, error
    if _transient(error):
        return Failure.UNAVAILABLE, error
    return Failure.DEFINITIVE, error


def _backoff(attempt: int, jitter: Callable[[], float]) -> float:
    return min(MAX_WAIT_SECONDS, 2.0**attempt) * (0.5 + jitter())


class _SameOriginCredentials(urllib.request.HTTPRedirectHandler):
    """Follow redirects, but send ``Authorization`` only to the origin it was made for.

    urllib copies every header to the redirect target. A provider that redirects to a
    presigned storage URL (Docker Hub blobs) answers 400 when that URL also carries a
    Bearer token; curl, requests and Go all drop the credential across origins.
    """

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        redirected = super().redirect_request(req, fp, code, msg, headers, newurl)
        if redirected is None:
            return None
        origin = urlsplit(req.full_url)
        target = urlsplit(newurl)
        if (origin.scheme, origin.netloc) != (target.scheme, target.netloc):
            for store in (redirected.headers, redirected.unredirected_hdrs):
                for name in [key for key in store if key.lower() == "authorization"]:
                    del store[name]
        return redirected


def open_request(
    request: urllib.request.Request,
    timeout: float,
    opener: Callable[..., Any] | None,
) -> Any:
    if opener is not None:
        return opener(request, timeout=timeout)
    return urllib.request.build_opener(_SameOriginCredentials).open(
        request, timeout=timeout
    )


def open_once(request: urllib.request.Request | str, timeout: float) -> Any:
    """One raw open with no retry and no busy memory.

    For the callers that must not be retried: the App credential exchange (a security
    edge), a download that has its own jittered retry and mirror fallback, and a local
    fixture. Every provider open of the repository is here or in ``fetch``; both count
    in ``LEDGER``.
    """
    if isinstance(request, str):
        request = urllib.request.Request(request)
    origin = (request.host, request.has_header("Authorization"))
    try:
        context = urllib.request.build_opener(_SameOriginCredentials).open(
            request, timeout=timeout
        )
    # Counted without the quota: a raw open is not a read of the quota pool the
    # ledger reports (the App token exchange answers with the App's own pool).
    except HTTPError as error:
        LEDGER.record(origin, str(error.code))
        raise
    except (URLError, OSError, http.client.HTTPException):
        LEDGER.record(origin, NO_ANSWER)
        raise
    LEDGER.record(origin, str(getattr(context, "status", None) or 200))
    return context


class _Unredirected(urllib.request.HTTPRedirectHandler):
    """Follow no redirect: for a provider whose redirect is itself the answer."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # noqa: ARG002
        return None


def open_unredirected(request: urllib.request.Request, timeout: float) -> Any:
    """One raw open that answers a redirect as an ``HTTPError`` (3xx) with its headers.

    The Hugging Face resolver answers a public file with a redirect that carries the
    commit (``x-repo-commit``); following it would download the file from storage.
    """
    return urllib.request.build_opener(_Unredirected).open(request, timeout=timeout)


def fetch[T](
    request: urllib.request.Request,
    read: Callable[[Any], T],
    *,
    timeout: float = 60,
    opener: Callable[..., Any] | None = None,
    sleep: Callable[[float], None] | None = None,
    jitter: Callable[[], float] = random.random,
    clock: Callable[[], float] = time.time,
) -> T:
    """Open ``request`` and return ``read(response)``; retry transient answers in bounds.

    Raises ``UpstreamBusy`` when a rate limit outlasts the bound, ``UpstreamUnavailable``
    when an unavailable provider does; a definitive HTTP answer propagates as its
    ``HTTPError``, any other definitive failure (a certificate error) as ``RuntimeError``.
    """
    # An authenticated read has its own quota: one anonymous 429 must not block it.
    host = (request.host, request.has_header("Authorization"))
    pool = quota_pool(request)
    with _lock:
        waiting = _busy_until.get(pool, 0.0) - clock()
    if waiting > 0:
        LEDGER.record(host, NOT_SENT_BUSY)
        LEDGER.rate_limited(host)
        raise UpstreamBusy(f"{host[0]} is rate limited; not checked this run")
    for attempt in range(ATTEMPTS):
        last = attempt == ATTEMPTS - 1
        try:
            context = open_request(request, timeout, opener)
        except (URLError, OSError, http.client.HTTPException) as error:
            if isinstance(error, HTTPError):
                LEDGER.record(host, str(error.code), error.headers)
            else:
                LEDGER.record(host, NO_ANSWER)
            failure, answer = classify(error)
            if failure is Failure.RATE_LIMITED:
                LEDGER.rate_limited(host)
            code = answer.code if isinstance(answer, HTTPError) else None
            what = (
                f"provider returned HTTP {code}"
                if code is not None
                else f"provider request failed: {error}"
            )
            if failure is Failure.DEFINITIVE:
                if code is None:
                    raise RuntimeError(what) from error
                if answer is error:
                    raise
                raise answer from None  # a refusal whose body was read: readable again
            advised = (
                _advised(answer.headers, clock())
                if isinstance(answer, HTTPError)
                else None
            )
            if advised is None and failure is Failure.RATE_LIMITED and code == 403:
                advised = SECONDARY_LIMIT_WAIT_SECONDS
            if last or (advised is not None and advised > MAX_WAIT_SECONDS):
                if failure is Failure.UNAVAILABLE:
                    raise UpstreamUnavailable(what) from error
                with _lock:
                    _busy_until[pool] = clock() + (
                        advised if advised is not None else MAX_WAIT_SECONDS
                    )
                raise UpstreamBusy(what) from error
            wait = advised if advised is not None else _backoff(attempt, jitter)
        else:
            LEDGER.record(
                host,
                str(getattr(context, "status", None) or 200),
                getattr(context, "headers", None),
            )
            # Only opening is retried: a failure while reading the body is the caller's.
            with context as response:
                return read(response)
        (sleep or time.sleep)(wait)
    raise AssertionError("unreachable")

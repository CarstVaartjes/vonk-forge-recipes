import http.client
import socket
import ssl
import urllib.request
from email.message import Message
from io import BytesIO
from urllib.error import HTTPError, URLError

import pytest

from recipe_tooling.upstream_http import (
    ATTEMPTS,
    LEDGER,
    NOT_SENT_BUSY,
    UpstreamBusy,
    UpstreamUnavailable,
    fetch,
    ledger_report,
    open_once,
    read_quota,
)


class _Response:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _run(errors):
    calls = []
    waits = []

    def opener(request, timeout):
        calls.append(request)
        if len(calls) <= len(errors):
            raise errors[len(calls) - 1]
        return _Response()

    request = urllib.request.Request("https://ghcr.io/v2/x")
    return (
        calls,
        waits,
        lambda: fetch(
            request,
            lambda response: "ok",
            opener=opener,
            sleep=waits.append,
            jitter=lambda: 0.0,
        ),
    )


def test_dropped_connection_is_retried_then_succeeds():
    calls, waits, run = _run([http.client.RemoteDisconnected("closed")])
    assert run() == "ok"
    assert len(calls) == 2
    assert len(waits) == 1


def test_wrapped_reset_is_retried():
    calls, _, run = _run([URLError(ConnectionResetError("reset"))])
    assert run() == "ok"
    assert len(calls) == 2


def test_always_dropping_raises_after_the_bound():
    calls, waits, run = _run([http.client.RemoteDisconnected("closed")] * ATTEMPTS)
    with pytest.raises(RuntimeError, match="provider request failed"):
        run()
    assert len(calls) == ATTEMPTS
    assert len(waits) == ATTEMPTS - 1


def test_certificate_error_is_definitive():
    error = URLError(ssl.SSLCertVerificationError("bad cert"))
    calls, waits, run = _run([error])
    with pytest.raises(RuntimeError, match="provider request failed") as raised:
        run()
    assert raised.value.__cause__ is error
    assert len(calls) == 1
    assert not waits


def test_temporary_dns_failure_is_retried():
    calls, _, run = _run([URLError(socket.gaierror(socket.EAI_AGAIN, "try again"))])
    assert run() == "ok"
    assert len(calls) == 2


def _github_answer(code, headers=None, body=b""):
    message = Message()
    for name, value in (headers or {}).items():
        message[name] = value
    return HTTPError(
        "https://api.github.com/repos/o/r/contents/x", code, "x", message, BytesIO(body)
    )


def _github(answers, now=1000.0):
    calls = []
    waits = []

    def opener(request, timeout):
        calls.append(request)
        answer = answers[min(len(calls), len(answers)) - 1]
        if isinstance(answer, BaseException):
            raise answer
        return _Response()

    request = urllib.request.Request(
        "https://api.github.com/repos/o/r/contents/x",
        headers={"Authorization": "Bearer t"},
    )
    return (
        calls,
        waits,
        lambda: fetch(
            request,
            lambda response: "ok",
            opener=opener,
            sleep=waits.append,
            jitter=lambda: 0.0,
            clock=lambda: now,
        ),
    )


@pytest.mark.parametrize(
    ("headers", "body"),
    [
        ({"x-ratelimit-remaining": "0", "x-ratelimit-reset": "4600"}, b""),
        ({"Retry-After": "120"}, b""),
        ({}, b'{"message": "You have exceeded a secondary rate limit."}'),
    ],
    ids=["primary", "secondary-retry-after", "secondary-message"],
)
def test_a_github_403_rate_limit_is_busy_and_the_run_stops_asking(headers, body):
    calls, waits, run = _github([_github_answer(403, headers, body)])
    with pytest.raises(UpstreamBusy):
        run()
    with pytest.raises(UpstreamBusy):
        run()  # the host is remembered as busy: no second request
    assert len(calls) == 1
    assert not waits


def test_a_short_github_rate_limit_is_waited_out():
    calls, waits, run = _github([_github_answer(403, {"Retry-After": "2"}), None])
    assert run() == "ok"
    assert len(calls) == 2
    assert waits == [2.0]


def test_a_github_refusal_is_definitive_and_keeps_its_body():
    body = b'{"message": "Resource not accessible by integration"}'
    calls, waits, run = _github([_github_answer(403, body=body)])
    with pytest.raises(HTTPError) as raised:
        run()
    assert raised.value.code == 403
    assert raised.value.read() == body
    assert len(calls) == 1
    assert not waits


def test_a_persistent_server_error_is_unavailable_not_busy():
    calls, _, run = _github([_github_answer(502)])
    with pytest.raises(UpstreamUnavailable):
        run()
    assert len(calls) == ATTEMPTS
    calls, _, run = _github([None])
    assert run() == "ok"  # no busy memory: the next read asks


GITHUB = ("api.github.com", True)


def _quota(remaining, used, limit=1000):
    return {
        "x-ratelimit-limit": str(limit),
        "x-ratelimit-remaining": str(remaining),
        "x-ratelimit-used": str(used),
        "x-ratelimit-resource": "core",
    }


def test_the_ledger_counts_every_answer_and_the_quota_span():
    _, _, run = _github([_github_answer(304, _quota(900, 100))])
    with pytest.raises(HTTPError):
        run()
    _, _, run = _github([_github_answer(404, _quota(899, 101))])
    with pytest.raises(HTTPError):
        run()
    _, _, run = _github([None])
    assert run() == "ok"
    answers, first, last, limited = LEDGER.snapshot()
    assert answers == {
        (*GITHUB, "304"): 1,
        (*GITHUB, "404"): 1,
        (*GITHUB, "200"): 1,
    }
    assert (first[(*GITHUB, "core")].used, last[(*GITHUB, "core")].used) == (100, 101)
    assert not limited
    lines, warnings = ledger_report()
    assert len(lines) == 1
    assert not warnings


def test_a_low_quota_at_the_end_of_the_run_warns():
    _, _, run = _github([_github_answer(404, _quota(200, 800))])
    with pytest.raises(HTTPError):
        run()
    _, warnings = ledger_report()
    assert len(warnings) == 1


def test_a_rate_limited_run_warns_and_counts_what_it_did_not_send():
    calls, _, run = _github([_github_answer(403, _quota(0, 1000))])
    for _ in range(2):
        with pytest.raises(UpstreamBusy):
            run()
    assert len(calls) == 1
    answers, _, _, limited = LEDGER.snapshot()
    assert answers[(*GITHUB, NOT_SENT_BUSY)] == 1
    assert limited[GITHUB] == 2
    _, warnings = ledger_report()
    assert len(warnings) == 2  # low quota, and rate limited


def test_hugging_face_states_its_quota_in_ratelimit_headers():
    message = Message()
    message["RateLimit"] = '"api";r=497;t=34'
    message["RateLimit-Policy"] = '"fixed window";"api";q=500;w=300'
    quota = read_quota(message)
    assert quota is not None
    assert (quota.resource, quota.limit, quota.remaining, quota.used) == (
        "api",
        500,
        497,
        3,
    )


def test_an_anonymous_shortage_is_listed_but_never_warned():
    def opener(request, timeout):
        headers = Message()
        for name, value in _quota(0, 60, limit=60).items():
            headers[name] = value
        raise HTTPError(request.full_url, 429, "busy", headers, BytesIO(b""))

    request = urllib.request.Request("https://api.github.com/repos/o/r")
    with pytest.raises(UpstreamBusy):
        fetch(request, lambda r: r, opener=opener, sleep=lambda _s: None)
    lines, warnings = ledger_report()
    assert len(lines) == 1
    assert warnings == []


def test_a_raw_open_is_counted_too(monkeypatch):
    class _Opener:
        def open(self, request, timeout):
            headers = Message()
            for name, value in _quota(10, 4990, limit=5000).items():
                headers[name] = value
            raise HTTPError(request.full_url, 404, "no", headers, BytesIO(b""))

    monkeypatch.setattr(urllib.request, "build_opener", lambda *_h: _Opener())
    with pytest.raises(HTTPError):
        open_once("https://codeload.github.com/o/r/tar.gz/x", timeout=1)
    answers, first, _, _ = LEDGER.snapshot()
    assert answers[("codeload.github.com", False, "404")] == 1
    assert first == {}  # another pool's quota is never taken for the reported one

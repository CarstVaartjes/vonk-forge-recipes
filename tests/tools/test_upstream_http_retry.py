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
    UpstreamBusy,
    UpstreamUnavailable,
    fetch,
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

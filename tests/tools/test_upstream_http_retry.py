import http.client
import json
import socket
import ssl
import threading
import urllib.request
from email.message import Message
from io import BytesIO
from urllib.error import HTTPError, URLError

import pytest

from recipe_tooling import github_facts
from recipe_tooling.upstream_clients import (
    ProviderHttpError,
    ProviderJson,
    huggingface_commit,
)
from recipe_tooling.upstream_http import (
    ATTEMPTS,
    LEDGER,
    NO_ANSWER,
    NOT_SENT_BUSY,
    Failure,
    UpstreamBusy,
    UpstreamUnavailable,
    classify,
    fetch,
    forget_busy,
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


def test_a_past_reset_is_not_an_immediate_retry():
    past = {"x-ratelimit-remaining": "0", "x-ratelimit-reset": "1"}
    calls, waits, run = _github([_github_answer(429, past), None])
    assert run() == "ok"
    assert len(calls) == 2
    assert waits
    assert waits[0] > 0


def test_another_hosts_refusal_is_definitive_whatever_it_says():
    refusal = HTTPError(
        "https://registry.example/x", 403, "", Message(), BytesIO(b"no rate limit")
    )
    assert classify(refusal)[0] is Failure.DEFINITIVE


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


OLD, NEW = "a" * 40, "b" * 40
COMPARE = f"https://api.github.com/repos/o/r/compare/{OLD}...{NEW}?per_page=100&page=1"
HEAD = "https://api.github.com/repos/o/r/commits/HEAD"


class _Json:
    status = 200

    def __init__(self, document, etag=None):
        self.document = document
        self.headers = Message()
        if etag:
            self.headers["ETag"] = etag

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def read(self, *_size):
        return json.dumps(self.document).encode()


def _client(cache, answer):
    asked = []

    def opener(request, timeout):
        asked.append(request.full_url)
        return answer(request)

    client = ProviderJson(
        user_agent="t", timeout=1, cache=cache, opener=opener, sleep=lambda _s: None
    )
    return client, asked


def _not_found(request):
    raise HTTPError(request.full_url, 404, "no", Message(), BytesIO(b"{}"))


def test_a_commit_addressed_answer_is_kept_and_never_asked_again():
    cache = {}
    client, asked = _client(cache, lambda _r: _Json({"status": "ahead"}))
    assert client.get(COMPARE, "github") == {"status": "ahead"}
    next_run, asked_next = _client(client.kept_cache(complete=True), _not_found)
    assert next_run.get(COMPARE, "github") == {"status": "ahead"}
    assert asked == [COMPARE]
    assert asked_next == []


def test_a_missing_commit_is_asked_again_next_run():
    cache = {}
    client, _ = _client(cache, _not_found)
    with pytest.raises(ProviderHttpError):
        client.get(COMPARE, "github")
    with pytest.raises(ProviderHttpError):
        client.get(COMPARE, "github")  # remembered for the run
    next_run, asked = _client(client.kept_cache(complete=True), _not_found)
    with pytest.raises(ProviderHttpError):
        next_run.get(COMPARE, "github")
    assert asked == [COMPARE]


def test_concurrent_callers_of_one_url_share_one_open():
    entered, release = threading.Event(), threading.Event()

    def answer(_request):
        entered.set()
        release.wait(5)
        return _Json({"sha": NEW})

    client, asked = _client(None, answer)
    results = []
    owner = threading.Thread(target=lambda: results.append(client.get(HEAD, "github")))
    owner.start()
    entered.wait(5)
    waiters = [
        threading.Thread(target=lambda: results.append(client.get(HEAD, "github")))
        for _ in range(7)
    ]
    for thread in waiters:
        thread.start()
    release.set()
    for thread in [owner, *waiters]:
        thread.join(5)
    assert asked == [HEAD]
    assert results == [{"sha": NEW}] * 8


def test_a_complete_run_keeps_only_what_it_used():
    cache = {"https://api.github.com/repos/gone/r": {"etag": "x", "body": {}}}
    client, _ = _client(cache, lambda _r: _Json({"sha": NEW}, etag="e"))
    client.get(HEAD, "github")
    assert set(client.kept_cache(complete=True)) == {HEAD}
    assert len(client.kept_cache(complete=False)) == 2


def test_an_origin_without_an_answer_keeps_its_entries_and_only_its_entries():
    github = "https://api.github.com/repos/gone/r"
    hub = "https://huggingface.co/api/models/gone/m"
    cache = {
        github: {"etag": "x", "body": {}},
        hub: {"etag": "y", "body": {}},
    }

    def busy(request):
        raise HTTPError(request.full_url, 429, "busy", Message(), BytesIO(b""))

    client, _ = _client(cache, busy)
    with pytest.raises(UpstreamBusy):
        client.get(HEAD, "github")
    assert set(client.kept_cache(complete=True)) == {github}


def test_another_reader_s_unanswered_read_keeps_that_origin_s_entries():
    github = "https://api.github.com/repos/gone/r"
    hub = "https://huggingface.co/api/models/gone/m"
    client, _ = _client({github: {"body": {}}, hub: {"body": {}}}, _not_found)
    LEDGER.clear()
    LEDGER.record(("api.github.com", False), NO_ANSWER)  # e.g. a busy compare read
    try:
        assert set(client.kept_cache(complete=True)) == {github}
    finally:
        LEDGER.clear()


def _repo_node(name, head, *, release=None, tag=None):
    def commit(oid):
        return {"oid": oid, "committedDate": "2026-12-01T00:00:00Z"}

    return {
        "nameWithOwner": name,
        "isArchived": False,
        "isPrivate": False,
        "defaultBranchRef": {"name": "main", "target": commit(head)},
        "latestRelease": None
        if release is None
        else {
            "databaseId": 7,
            "tagName": release,
            "publishedAt": "2026-12-01T00:00:00Z",
            "description": "notes",
            "url": "u",
            "tagCommit": commit(OLD),
        },
        # an annotated tag points at a Tag object, which points at the commit
        "refs": {
            "nodes": []
            if tag is None
            else [{"name": tag, "target": {"target": commit(OLD)}}]
        },
    }


def _graphql(answer):
    posts = []

    def opener(request, timeout):
        body = json.loads(request.data)
        posts.append(body["variables"])
        return _Json(answer(body["variables"]))

    return github_facts.GitHubFacts("t", opener=opener, sleep=lambda _s: None), posts


def test_repository_facts_are_asked_in_batches_and_a_missing_one_is_named():
    def answer(variables):
        data, errors = {}, []
        for key in (k for k in variables if k.startswith("n")):
            alias, name = f"r{key[1:]}", f"{variables['o' + key[1:]]}/{variables[key]}"
            if name == "o/gone":
                data[alias] = None
                errors.append({"type": "NOT_FOUND", "path": [alias]})
            else:
                data[alias] = _repo_node(name, NEW, release="v2", tag="v1.0")
        return {"data": data, "errors": errors}

    facts, posts = _graphql(answer)
    repositories = [f"o/r{i}" for i in range(120)] + ["o/gone"]
    facts.prefetch(repositories)
    sizes = [len(p) // 2 for p in posts]
    assert sum(sizes) == 121
    assert max(sizes) <= github_facts.BATCH
    assert len(posts) == -(-121 // github_facts.BATCH)
    found = facts.get("o/r7")
    assert found.head == github_facts.Commit(NEW, "2026-12-01T00:00:00Z")
    assert found.latest_release is not None
    assert found.latest_release.tag == "v2"
    assert found.tags[0][1].oid == OLD
    with pytest.raises(github_facts.RepositoryMissing):
        facts.get("o/gone")
    asked = len(posts)
    facts.get("o/late")  # not prefetched: asked alone, once
    facts.get("o/late")
    assert len(posts) == asked + 1


def test_a_rate_limited_batch_leaves_its_repositories_unanswered_this_run():
    forget_busy()
    facts, posts = _graphql(lambda _v: {"errors": [{"type": "RATE_LIMITED"}]})
    facts.prefetch(["o/a", "o/b"])
    for name in ("o/a", "o/b"):
        with pytest.raises(UpstreamBusy):
            facts.get(name)
    assert len(posts) == 1
    assert LEDGER.snapshot()[3] == {("api.github.com", True): 1}
    forget_busy()


def _resolver(code, headers):
    asked = []

    def opener(request, timeout):
        asked.append((request.get_method(), request.full_url))
        answer = Message()
        for name, value in headers.items():
            answer[name] = value
        raise HTTPError(request.full_url, code, "r", answer, BytesIO(b""))

    return asked, opener


def test_a_public_model_commit_comes_from_the_resolver_redirect():
    asked, opener = _resolver(307, {"X-Repo-Commit": NEW, "X-Error-Code": ""})
    assert huggingface_commit("o/m", opener=opener) == NEW
    assert asked == [("HEAD", "https://huggingface.co/o/m/resolve/main/.gitattributes")]


def test_a_repository_without_the_file_still_names_its_commit():
    headers = {"X-Error-Code": "EntryNotFound", "X-Repo-Commit": NEW}
    assert huggingface_commit("o/m", opener=_resolver(404, headers)[1]) == NEW


def test_a_gated_or_missing_model_is_left_to_the_api():
    for code, headers in ((401, {"X-Error-Code": "GatedRepo"}), (404, {})):
        assert huggingface_commit("o/m", opener=_resolver(code, headers)[1]) is None


def test_a_busy_resolver_is_not_a_missing_model():
    forget_busy()
    with pytest.raises(UpstreamBusy):
        huggingface_commit("o/m", opener=_resolver(429, {})[1], sleep=lambda _s: None)
    forget_busy()


def test_a_body_that_cannot_be_read_leaves_only_its_batch_unanswered():
    class _Broken(_Json):
        def read(self, *_size):
            raise TimeoutError("read timed out")

    posts = []

    def opener(request, timeout):
        posts.append(request.full_url)
        variables = json.loads(request.data)["variables"]
        names = [
            f"{variables['o' + k[1:]]}/{variables[k]}" for k in variables if k[0] == "n"
        ]
        if "o/bad" in names:
            return _Broken({})
        return _Json(
            {"data": {f"r{i}": _repo_node(n, NEW) for i, n in enumerate(names)}}
        )

    LEDGER.clear()
    facts = github_facts.GitHubFacts("t", opener=opener, sleep=lambda _s: None)
    good = [f"o/g{i}" for i in range(github_facts.BATCH)]
    facts.prefetch(["o/bad", *good])  # "o/bad" sorts into the first batch only
    with pytest.raises(RuntimeError):
        facts.get("o/bad")
    assert facts.get(max(good)).head == github_facts.Commit(NEW, "2026-12-01T00:00:00Z")
    assert len(posts) == 2  # one per batch: neither repository is asked again
    # The failed batch keeps GitHub's provider-cache entries from being pruned.
    kept = f"https://api.github.com/repos/o/bad/compare/{OLD}...{NEW}"
    client = ProviderJson(
        user_agent="t", timeout=1, tokens={"github": "t"}, cache={kept: {"body": {}}}
    )
    assert set(client.kept_cache(complete=True)) == {kept}
    LEDGER.clear()


def test_a_partly_failed_answer_is_unanswered_not_without_releases():
    def answer(_variables):
        node = _repo_node("o/r", NEW)
        node["latestRelease"] = None  # null because its resolution failed
        return {
            "data": {"r0": node},
            "errors": [{"type": "INTERNAL", "path": ["r0", "latestRelease"]}],
        }

    facts, _posts = _graphql(answer)
    with pytest.raises(RuntimeError):
        facts.get("o/r")


def test_a_graphql_rate_limit_stops_graphql_but_not_rest():
    forget_busy()
    facts, posts = _graphql(lambda _v: {"errors": [{"type": "RATE_LIMITED"}]})
    with pytest.raises(UpstreamBusy):
        facts.get("o/a")
    with pytest.raises(UpstreamBusy):
        facts.get("o/b")  # the GraphQL pool is busy: not asked
    assert len(posts) == 1
    rest = urllib.request.Request(
        "https://api.github.com/repos/o/r", headers={"Authorization": "Bearer t"}
    )
    assert fetch(rest, lambda r: r.status, opener=lambda _r, timeout: _Json({})) == 200
    forget_busy()


def test_a_stored_answer_earlier_in_the_run_never_answers_a_live_read():
    url = f"https://api.github.com/repos/o/r/commits/{OLD}"
    client, asked = _client({url: {"body": {"sha": OLD}}}, _not_found)
    assert client.get(url, "github") == {"sha": OLD}  # e.g. a date lookup
    with pytest.raises(ProviderHttpError):
        client.get(url, "github", stored=False)  # does it still exist? it vanished
    assert asked == [url]


def test_an_existence_check_never_uses_the_kept_cache():
    url = f"https://api.github.com/repos/o/r/commits/{OLD}"
    cache = {url: {"body": {"sha": OLD}}}
    client, asked = _client(cache, _not_found)
    with pytest.raises(ProviderHttpError):
        client.get(url, "github", stored=False)  # the commit vanished
    assert asked == [url]
    assert cache == {url: {"body": {"sha": OLD}}}


def test_immutability_is_the_url_s_not_the_entry_s():
    commit = f"https://api.github.com/repos/o/r/commits/{OLD}"
    cache = {
        commit: {"etag": "old", "body": {"sha": OLD}},  # written before #3665
        HEAD: {"etag": "e", "body": {"sha": OLD}},
    }
    sent = []

    def answer(request):
        sent.append((request.full_url, request.get_header("If-none-match")))
        return _Json({"sha": NEW}, etag="f")

    client, _ = _client(cache, answer)
    assert client.get(commit, "github") == {"sha": OLD}
    assert client.get(HEAD, "github") == {"sha": NEW}
    assert sent == [(HEAD, "e")]  # the mutable URL is revalidated, the commit never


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

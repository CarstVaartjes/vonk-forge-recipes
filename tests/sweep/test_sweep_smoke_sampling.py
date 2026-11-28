"""The smoke harness never fails a recipe for a sampling parameter its model family refuses."""

from __future__ import annotations

import email.message
import io
import json
import urllib.error
from typing import Any

import pytest
from test_sweep_vonkctl_smoke import _ALWAYS_ON, _SWITCH, _facts

from spark_sweep import smoke
from vonk_forge_contracts.api import ApiTokenValue

REFUSAL = (
    "The temperature, min_p, seed, min_tokens, logit_bias, bad_words, and "
    "allowed_token_ids sampling parameters are not yet supported with diffusion models."
)


class _Reply(io.BytesIO):
    status = 200

    def __enter__(self):
        return self

    def __exit__(self, *_) -> None:
        return None


def _server(monkeypatch, refuse: bool, status: int = 500):
    seen: list[dict[str, Any]] = []

    def fake(request, timeout, context):
        body = json.loads(request.data)
        seen.append(body)
        if refuse and any(k in body for k in smoke.SAMPLING_PARAMS):
            raise urllib.error.HTTPError(
                request.full_url,
                status,
                "err",
                email.message.Message(),
                io.BytesIO(REFUSAL.encode()),
            )
        return _Reply(b'{"choices": [{"message": {"content": "hi"}}]}')

    monkeypatch.setattr(smoke, "_open", fake)
    return seen


@pytest.mark.parametrize("status", [400, 500])
def test_a_refused_sampling_parameter_is_retried_without_them(
    monkeypatch, status
) -> None:
    seen = _server(monkeypatch, True, status)
    case = {
        "id": "stream",
        "method": "POST",
        "path": "/chat/completions",
        "body": {"model": "m", "temperature": 0, "seed": 42, "messages": []},
        "assertions": [{"kind": "path.nonempty", "path": "choices"}],
    }
    record = smoke.run_case("http://x/v1", case, smoke.HttpConfig())
    assert record["http_status"] == 200
    assert "temperature" not in seen[-1]
    assert "seed" not in seen[-1]
    assert seen[-1]["model"] == "m"
    assert len(seen) == 2


def test_other_errors_still_fail_and_keep_their_body(monkeypatch) -> None:
    def fake(request, timeout, context):
        raise urllib.error.HTTPError(
            request.full_url,
            500,
            "err",
            email.message.Message(),
            io.BytesIO(b"engine crashed"),
        )

    monkeypatch.setattr(smoke, "_open", fake)
    with pytest.raises(urllib.error.HTTPError) as caught:
        smoke.open_with_body("http://x", {"temperature": 0}, {}, 5, None)
    failure = smoke._transport_failure(caught.value, "stream")
    assert "engine crashed" in failure.evidence["body"]


def test_the_stream_probe_sends_no_sampling_parameters(monkeypatch) -> None:
    sent: list[dict[str, Any]] = []

    def fake(request, timeout, context):
        sent.append(json.loads(request.data))
        return _Reply(
            b'data: {"choices": [{"delta": {"content": "a"}}]}\n\ndata: [DONE]\n'
        )

    monkeypatch.setattr(smoke, "_open", fake)
    smoke.stream_probe("http://x/v1", "m", smoke.HttpConfig())
    assert not set(sent[0]) & smoke.SAMPLING_PARAMS


def _probe_failure(monkeypatch, stream: bytes) -> smoke.Failure:
    monkeypatch.setattr(smoke, "_open", lambda *_: _Reply(stream))
    with pytest.raises(smoke.AssertionFailed) as caught:
        smoke.stream_probe("http://x/v1", "m", smoke.HttpConfig())
    return smoke._assertion_failure(caught.value, "stream")


def test_an_sse_error_event_is_an_engine_error(monkeypatch) -> None:
    failure = _probe_failure(
        monkeypatch, b'data: {"error": {"message": "engine died"}}\n\n'
    )
    assert failure.evidence["assertion"] == "engine-error"
    assert "engine died" in failure.evidence["value"]


def test_a_stream_cut_by_length_with_no_visible_content_is_its_own_cause(
    monkeypatch,
) -> None:
    failure = _probe_failure(
        monkeypatch,
        b'data: {"choices": [{"delta": {}, "finish_reason": "length"}]}\n\n'
        b'data: {"choices": [], "usage": {"completion_tokens": 64, '
        b'"completion_tokens_details": {"reasoning_tokens": 0}}}\n\n'
        b"data: [DONE]\n",
    )
    assert failure.evidence["assertion"] == "token-budget"
    assert "length" in failure.evidence["value"]
    assert "reasoning_tokens" in failure.evidence["value"]


def test_an_empty_stream_stays_a_plain_no_tokens_failure(monkeypatch) -> None:
    failure = _probe_failure(monkeypatch, b"data: [DONE]\n")
    assert failure.evidence["assertion"] == "no-tokens"


def _sent_probe_body(monkeypatch, facts) -> dict[str, Any]:
    sent: list[dict[str, Any]] = []

    def fake(request, timeout, context):
        sent.append(json.loads(request.data))
        return _Reply(b'data: {"choices": [{"delta": {"content": "a"}}]}\n\n')

    monkeypatch.setattr(smoke, "_open", fake)
    smoke.stream_probe("http://x/v1", "m", smoke.HttpConfig(), facts)
    return sent[0]


def test_the_stream_probe_turns_declared_thinking_off(monkeypatch) -> None:
    body = _sent_probe_body(monkeypatch, _facts(reasoning=_SWITCH))
    assert body["chat_template_kwargs"] == {"enable_thinking": False}


def test_the_stream_probe_gives_always_on_reasoning_its_own_allowance(
    monkeypatch,
) -> None:
    facts = _facts(
        reasoning=_ALWAYS_ON,
        default_output=ApiTokenValue(value=4096),
        max_output=ApiTokenValue(value=8192),
    )
    assert _sent_probe_body(monkeypatch, facts)["max_tokens"] == 4096


def test_the_probe_stops_reading_after_its_token_allowance(monkeypatch) -> None:
    piece = b'data: {"choices": [{"delta": {"content": "a"}}]}\n\n'
    reply = _Reply(piece * (smoke.PERF_TOKENS + 50))
    monkeypatch.setattr(smoke, "_open", lambda *_: reply)
    perf = smoke.stream_probe("http://x/v1", "m", smoke.HttpConfig())
    assert perf["tokens"] == smoke.PERF_TOKENS

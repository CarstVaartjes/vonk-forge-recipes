"""The tool lane: one request that should answer with a call of the one tool offered."""

from __future__ import annotations

import json
from typing import Any

from vonk_forge_contracts import QuickProbeGap, QuickProbeLane
from vonk_forge_contracts.api import ApiToolsSupported
from vonk_forge_contracts.quick_probe import CheckMeasure, QuickProbeLaneResult

from . import corpus
from .bodies import answer_body, user
from .budget import Budget
from .client import ProbeClient, ProbeGapError
from .decode import ms
from .plan import ProbePlan

TOOL_SECONDS = 60.0
TOOL_NAME = "get_weather"
TOOL = {
    "type": "function",
    "function": {
        "name": TOOL_NAME,
        "description": "The current weather in a city.",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
    },
}


def _called(document: Any) -> bool:
    try:
        call = document["choices"][0]["message"]["tool_calls"][0]["function"]
        arguments = json.loads(call["arguments"])
    except (KeyError, IndexError, TypeError, ValueError):
        return False
    return call.get("name") == TOOL_NAME and isinstance(arguments, dict)


def _finish_reason(document: dict[str, Any]) -> object:
    try:
        return document["choices"][0].get("finish_reason")
    except (KeyError, IndexError, TypeError, AttributeError):
        return None


def tool_call(
    plan: ProbePlan, client: ProbeClient, budget: Budget
) -> list[QuickProbeLaneResult]:
    tools = getattr(plan.api, "tools", None)
    choices = (
        set(map(str, tools.tool_choice))
        if isinstance(tools, ApiToolsSupported)
        else set()
    )
    body = answer_body(
        plan,
        user(corpus.TOOL_TASK),
        tools=[TOOL],
        tool_choice="required" if "required" in choices else "auto",
    )
    reply = client.post_json("/chat/completions", body, budget.timeout(TOOL_SECONDS))
    if not isinstance(reply.document, dict):
        raise ProbeGapError(QuickProbeGap.INVALID_REPLY, "not a chat completion")
    called = _called(reply.document)
    if not called and _finish_reason(reply.document) == "length":
        # The answer ran out of tokens before it could call: not measured, not failed.
        raise ProbeGapError(QuickProbeGap.NO_OUTPUT, "the token budget ended first")
    measure = CheckMeasure(passed=called, latency_ms=ms(reply.seconds))
    return [QuickProbeLaneResult(lane=QuickProbeLane.TOOL_CALL, measure=measure)]

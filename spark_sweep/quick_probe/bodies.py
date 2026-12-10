"""The chat request bodies the lanes send, shaped by the launch's published facts.

A decode or prefill request leaves the route's reasoning default alone (thinking tokens
are tokens the route decodes). A request whose answer is judged (the needle, a tool
call, an image) asks for a visible answer the way the smoke does (``bounded_chat_body``),
within :data:`ANSWER_TOKENS` even where reasoning is always on.
"""

from __future__ import annotations

from typing import Any

from ..chat_probe import bounded_chat_body
from .plan import ANSWER_TOKENS, ProbePlan

# Greedy decoding: the route's sampling defaults change speculative acceptance.
TEMPERATURE = 0.0


def user(text: str) -> list[dict[str, Any]]:
    return [{"role": "user", "content": text}]


def decode_body(plan: ProbePlan, text: str, max_tokens: int) -> dict[str, Any]:
    return {
        "model": plan.alias,
        "messages": user(text),
        "max_tokens": max_tokens,
        "temperature": TEMPERATURE,
    }


def answer_body(
    plan: ProbePlan, messages: list[dict[str, Any]], **fields: Any
) -> dict[str, Any]:
    body = bounded_chat_body(
        {
            "model": plan.alias,
            "messages": messages,
            "max_tokens": ANSWER_TOKENS,
            "temperature": TEMPERATURE,
            **fields,
        },
        plan.facts,
    )
    declared = body.get("max_tokens")
    if not isinstance(declared, int) or declared > ANSWER_TOKENS:
        body["max_tokens"] = ANSWER_TOKENS
    return body

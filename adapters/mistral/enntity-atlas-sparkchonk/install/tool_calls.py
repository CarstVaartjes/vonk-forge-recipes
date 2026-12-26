# SPDX-License-Identifier: AGPL-3.0-only
"""Map Tekken's tool delimiters to OpenAI calls. Execution belongs to the client."""

import json
import secrets
import string

import vision


def messages_ok(messages, *, vision_enabled=True):
    if not isinstance(messages, list) or not messages:
        raise ValueError("Expected tool conversation")
    count = total = 0
    for m in messages:
        if not isinstance(m, dict) or m.get("role") not in ("user", "assistant", "system", "tool"):
            raise ValueError("Invalid tool conversation")
        content = m.get("content")
        if m["role"] == "assistant" and m.get("tool_calls") and content is None:
            continue
        if isinstance(content, str):
            continue
        if isinstance(content, list) and content:
            count, total = vision.validate_parts(
                m["role"], content, vision_enabled, count=count, total=total
            )
            continue
        raise TypeError("Tool conversations require text content")
    return count


def parse_one(tokenizer, ids):
    """Validate one Tekken tool call starting with token 9. Return call dict or None."""
    clean = [t for t in ids if t not in (2, 34, 35)]
    if not clean or clean[0] != 9 or 32 not in clean[1:]:
        return None
    split = clean.index(32, 1)
    name = tokenizer.decode(clean[1:split]).strip()
    args = tokenizer.decode(clean[split + 1 :]).strip()
    try:
        obj = json.loads(args)
    except ValueError:
        return None
    if not name or not isinstance(obj, dict):
        return None
    call_id = "".join(
        secrets.choice(string.ascii_letters + string.digits) for _ in range(9)
    )
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": args},
    }


def parse(tokenizer, ids, *, truncated=False):
    """Handle several calls and suppress any calls inside internal reasoning.

    When ``truncated`` is True (max_tokens reached without EOS), only calls
    explicitly closed by a subsequent token 9 delimiter are accepted; the
    undelimited trailing call is dropped without leaking raw Tekken tool
    markup into visible content.
    """
    clean = []
    thinking = False
    for token in ids:
        if token in (34, 35):
            thinking = token == 34
        elif not thinking and token != 2:
            clean.append(token)
    starts = [i for i, v in enumerate(clean) if v == 9]
    if not starts:
        return tokenizer.decode(clean).strip(), []
    text = tokenizer.decode(clean[: starts[0]]).strip()
    spans = (
        list(zip(starts[:-1], starts[1:], strict=True))
        if truncated
        else list(zip(starts, starts[1:] + [len(clean)], strict=True))
    )
    calls = []
    for i, end in spans:
        call = parse_one(tokenizer, clean[i:end])
        if call is None:
            if truncated:
                return text, calls
            return tokenizer.decode(clean).strip(), []
        calls.append(call)
    return text, calls

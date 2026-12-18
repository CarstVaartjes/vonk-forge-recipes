# SPDX-License-Identifier: AGPL-3.0-only
"""Map Tekken's tool delimiters to OpenAI calls. Execution belongs to the client."""

import json
import secrets
import string


def messages_ok(messages):
    if not isinstance(messages, list) or not messages:
        raise ValueError("Expected tool conversation")
    for m in messages:
        if not isinstance(m, dict) or m.get("role") not in ("user", "assistant", "system", "tool"):
            raise ValueError("Invalid tool conversation")
        if m["role"] == "assistant" and m.get("tool_calls") and m.get("content") is None:
            continue
        if not isinstance(m.get("content"), str):
            raise TypeError("Tool conversations require text content")


def parse(tokenizer, ids):
    """Handle several calls and suppress any calls inside internal reasoning."""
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
    calls = []
    for i, end in zip(starts, starts[1:] + [len(clean)], strict=True):
        if 32 not in clean[i + 1 : end]:
            return tokenizer.decode(clean).strip(), []
        split = clean.index(32, i + 1, end)
        name = tokenizer.decode(clean[i + 1 : split]).strip()
        args = tokenizer.decode(clean[split + 1 : end]).strip()
        try:
            obj = json.loads(args)
        except ValueError:
            return tokenizer.decode(clean).strip(), []
        if not name or not isinstance(obj, dict):
            return tokenizer.decode(clean).strip(), []
        call_id = "".join(secrets.choice(string.ascii_letters + string.digits) for _ in range(9))
        calls.append(
            {"id": call_id, "type": "function", "function": {"name": name, "arguments": args}}
        )
    return text, calls

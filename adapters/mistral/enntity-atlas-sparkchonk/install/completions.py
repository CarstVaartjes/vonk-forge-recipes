# SPDX-License-Identifier: AGPL-3.0-only
"""Greedy raw completions and causal prompt scoring."""

import array
import base64
import sys
import time

VOCAB = 262144


def _b64_ids(ids):
    if len(ids) < 256:
        return None
    arr = array.array("I", ids)
    if sys.byteorder != "little":
        arr.byteswap()
    return base64.b64encode(arr.tobytes()).decode("ascii")


def tokens(runner, req):
    prompt = req.get("prompt")
    special = req.get("add_special_tokens", isinstance(prompt, str))
    if type(special) is not bool:
        raise ValueError("Expected boolean add_special_tokens")
    if isinstance(prompt, str):
        cache = getattr(runner, "_raw_tok_cache", None)
        if cache is None:
            cache = {}
            runner._raw_tok_cache = cache
            runner._raw_tok_order = []
        key = (special, prompt)
        hit = cache.get(key)
        if hit is not None:
            return hit
        ids = tuple(
            runner.tok.instruct_tokenizer.tokenizer.encode(prompt, bos=special, eos=False)
        )
        entry = (ids, _b64_ids(ids))
        if len(runner._raw_tok_order) >= 32:
            cache.pop(runner._raw_tok_order.pop(0), None)
        cache[key] = entry
        runner._raw_tok_order.append(key)
        return entry
    if (
        isinstance(prompt, list)
        and set(map(type, prompt)) <= {int}
        and (not prompt or (min(prompt) >= 0 and max(prompt) < VOCAB))
    ):
        ids = [1, *prompt] if special else prompt
        return (ids, None)
    raise ValueError("Provide text or a flat list of token IDs")


def prepare(r, req):
    if set(req) - {
        "prompt",
        "model",
        "temperature",
        "max_tokens",
        "seed",
        "top_p",
        "stream",
        "stream_options",
        "ignore_eos",
        "add_special_tokens",
        "cache_salt",
        "echo",
        "logprobs",
    }:
        raise ValueError("Unsupported completion parameters")
    ids, ids_b64 = tokens(r, req)
    limit = req.get("max_tokens", 1)
    if type(limit) is not int or limit < 1 or not ids or len(ids) + limit > r.args.context:
        raise ValueError("Prompt and output must fit the configured context")
    if req.get("temperature", 0) != 0 or req.get("top_p", 1) != 1:
        raise ValueError("Raw completions require greedy decoding")
    echo = req.get("echo", False)
    if type(echo) is not bool or req.get("logprobs") != (1 if echo else None):
        raise ValueError("Use echo=true with logprobs=1 for prompt scores")
    stream = req.get("stream", False)
    salt = req.get("cache_salt")
    if salt is not None and (not isinstance(salt, str) or not 1 <= len(salt) <= 256):
        raise ValueError("Invalid cache salt")
    if echo and (stream or limit != 1 or salt is not None or req.get("ignore_eos")):
        raise ValueError("Echo requires a non-streamed, uncached one-token completion")
    body = {
        "ids": ids,
        "max_tokens": limit,
        "stream": stream,
        "screen": r.args.screen and not echo,
        "eos": VOCAB if req.get("ignore_eos") else r.eos,
        "serial": False,
        "cache": not echo,
        "cache_salt": salt,
        "mtp": False,
        "logprobs": echo,
    }
    if ids_b64 is not None:
        body["_ids_b64"] = ids_b64
    return body


def usage(n, count, cached):
    return {
        "prompt_tokens": n,
        "completion_tokens": count,
        "total_tokens": n + count,
        "prompt_tokens_details": {"cached_tokens": cached},
    }


def response(r, req, body, result):
    ids = result.pop("ids")
    prompt = body["ids"]
    text = r.tok.decode(ids)
    logs = None
    if body["logprobs"]:
        tokenizer = r.tok.instruct_tokenizer.tokenizer
        token_strings = [tokenizer.id_to_piece(i) for i in [*prompt, *ids]]
        top = result.pop("top_ids")
        maxima = result.pop("top_logprobs")
        logs = {
            "tokens": token_strings,
            "token_logprobs": [None, *result.pop("logprobs")],
            "top_logprobs": [
                None,
                *[{tokenizer.id_to_piece(i): v} for i, v in zip(top, maxima, strict=True)],
            ],
        }
        text = r.tok.decode(list(prompt)) + text
    return {
        "id": f"cmpl-{time.time_ns()}",
        "object": "text_completion",
        "created": int(time.time()),
        "model": req.get("model", r.model),
        "choices": [
            {
                "index": 0,
                "text": text,
                "finish_reason": "stop" if ids[-1] == body["eos"] else "length",
                "logprobs": logs,
            }
        ],
        "usage": usage(len(prompt), len(ids), result["cached"]),
        "timings": result,
    }

# SPDX-License-Identifier: AGPL-3.0-only
"""Loopback text and image front end for the native Atlas runner."""

import argparse
import contextlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import completions
import sessions
import tool_calls
import vision
from mistral_common.protocol.instruct.request import ChatCompletionRequest
from mistral_common.tokens.tokenizers.mistral import MistralTokenizer
from serving import serve

MODEL = "sparkchonk-nano"


def answer(tokenizer, ids):
    # Strip reasoning by token id, including a generation truncated mid-thought.
    visible = []
    thinking = False
    for token in ids:
        if token == 34:
            thinking = True
        elif token == 35:
            thinking = False
        elif not thinking and token != 2:
            visible.append(token)
    return tokenizer.decode(visible).strip()


def thought(tokenizer, ids):
    # Extract internal reasoning between Tekken [THINK] (34) and [/THINK] (35).
    hidden = []
    thinking = False
    for token in ids:
        if token == 34:
            thinking = True
        elif token == 35:
            thinking = False
        elif thinking and token != 2:
            hidden.append(token)
    return tokenizer.decode(hidden).strip() if hidden else ""


class Runner:
    model = MODEL

    def __init__(self, args):
        self._encode_cache = {}
        self._encode_order = []
        self._rust_vision_hashes = set()
        self.tok = MistralTokenizer.from_file(args.weights / "tekken.json")
        self._image_cache = vision.install_encoder_cache(self.tok)
        self.eos = self.tok.instruct_tokenizer.tokenizer.eos_id
        self.args = args
        profile = "draft" if args.mtp else "screen" if args.screen else "full"
        env = os.environ.copy()
        env["NANO_LANES"] = str(args.lanes)
        if args.prefill is not None:
            env["NANO_PREFILL"] = str(args.prefill)
        env["NANO_W8A8"] = "0"
        env.pop("NANO_TILED", None)
        drafter = getattr(args, "drafter", None)
        if drafter is not None and args.mtp:
            env["NANO_DFLASH2"] = str(drafter)
        else:
            env.pop("NANO_DFLASH2", None)
        sessions.configure(env, args)
        self.child = subprocess.Popen(
            [args.binary, args.weights, str(args.context), args.engine_mode, profile],
            env=env,
            text=True,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            bufsize=1,
        )
        try:
            self.info = self.read()
            if not self.info.get("ready"):
                raise RuntimeError("Missing Atlas readiness receipt")
        except BaseException:
            self.close()
            raise
        self.info.update(
            instance=str(os.getpid()),
            mode=args.mode,
            vision=args.vision,
            drafter=bool(env.get("NANO_DFLASH2")),
            engine_mode=self.info["mode"],
            port=args.port,
        )
        print(json.dumps(self.info), file=sys.stderr, flush=True)

    def close(self):
        self.child.stdin.close()
        try:
            self.child.wait(timeout=300 if self.args.prefix_cache_dir else 15)
        except subprocess.TimeoutExpired:
            self.child.terminate()
            self.child.wait()

    def sync_vision_cache(self, event):
        if not isinstance(event, dict):
            return
        hashes = getattr(self, "_rust_vision_hashes", None)
        if hashes is None:
            return
        for h in event.pop("vision_evicted", ()):
            hashes.discard(h)
        for h in event.pop("vision_cached", ()):
            hashes.add(h)

    def reset_vision_cache(self):
        hashes = getattr(self, "_rust_vision_hashes", None)
        if hashes is not None:
            hashes.clear()

    def read(self):
        line = self.child.stdout.readline()
        if not line:
            raise RuntimeError(f"Atlas exited with status {self.child.wait()}")
        result = json.loads(line)
        if "error" in result:
            raise RuntimeError(result["error"])
        return result

    def encode(self, messages, effort):
        if all(
            isinstance(m, dict)
            and set(m) <= {"role", "content"}
            and isinstance(m.get("content"), str)
            for m in messages
        ):
            key = (effort, tuple((m.get("role"), m.get("content")) for m in messages))
        else:
            key = (effort, json.dumps(messages, sort_keys=True, separators=(",", ":")))
        cached = self._encode_cache.get(key)
        if cached is not None:
            return list(cached)
        req = ChatCompletionRequest(messages=messages, reasoning_effort=effort)
        tokens = self.tok.encode_chat_completion(req).tokens
        if len(self._encode_order) >= 64:
            self._encode_cache.pop(self._encode_order.pop(0), None)
        self._encode_cache[key] = tuple(tokens)
        self._encode_order.append(key)
        return tokens

    def infer(self, ids, n, *, screen=False, cache=False, serial=False, mtp=False):
        if type(n) is not int or n < 1 or len(ids) + n > self.args.context:
            raise ValueError("Prompt and output must fit the configured context")
        self.child.stdin.write(
            json.dumps(
                {
                    "ids": ids,
                    "max_tokens": n,
                    "eos": self.eos,
                    "screen": screen,
                    "cache": cache,
                    "serial": serial,
                    "mtp": mtp,
                }
            )
            + "\n"
        )
        self.child.stdin.flush()
        return self.read()

    def prepare(self, request, tokenize=False, raw=False):
        if not isinstance(request, dict):
            raise TypeError("Expected request object")
        if "seed" in request and (
            type(request["seed"]) is not int or request.get("temperature", 0) != 0
        ):
            raise ValueError("Integer seeds are accepted only with greedy decoding")
        if type(request.get("ignore_eos", False)) is not bool:
            raise ValueError("Invalid ignore_eos")
        if tokenize and isinstance(request, dict) and "prompt" in request:
            if (
                set(request) - {"model", "prompt", "add_special_tokens"}
                or type(request.get("add_special_tokens", False)) is not bool
                or not isinstance(request["prompt"], str)
                or request.get("model", MODEL) not in (MODEL, "nemochonk-nano")
            ):
                raise ValueError("Expected a text prompt")
            tokenizer = self.tok.instruct_tokenizer.tokenizer
            return {
                "ids": tokenizer.encode(
                    request["prompt"],
                    bos=request.get("add_special_tokens", False),
                    eos=False,
                )
            }
        if not raw and set(request) - {
            "model",
            "messages",
            "max_tokens",
            "temperature",
            "stream",
            "reasoning_effort",
            "stream_options",
            "top_p",
            "min_p",
            "seed",
            "tools",
            "tool_choice",
            "ignore_eos",
            "chat_template_kwargs",
            "session_id",
            "cache_salt",
            "prompt_cache_key",
        }:
            raise ValueError("Unsupported request fields")
        if request.get("model", MODEL) not in (MODEL, "nemochonk-nano"):
            raise ValueError("Unknown model")
        stream = request.get("stream", False)
        opts = request.get("stream_options", {})
        if (
            type(stream) is not bool
            or not isinstance(opts, dict)
            or set(opts) - {"include_usage"}
            or type(opts.get("include_usage", False)) is not bool
            or (opts and not stream)
        ):
            raise ValueError("Invalid stream options")
        if raw:
            return completions.prepare(self, request)
        n = request.get("max_tokens", getattr(self.args, "max_tokens", 256))
        temp = request.get("temperature", 0)
        minimum = request.get("min_p", 0)
        if (
            type(temp) not in (int, float)
            or type(minimum) not in (int, float)
            or not 0 <= temp <= 10
            or not 0 <= minimum <= 1
            or type(request.get("top_p", 1)) not in (int, float)
            or request.get("top_p", 1) != 1
        ):
            raise ValueError("Invalid sampling options")
        if not temp and minimum:
            raise ValueError("min_p requires a positive temperature")
        messages = request.get("messages")
        tools = request.get("tools")
        if request.get("tool_choice", "auto") != "auto" or (
            "tool_choice" in request and not tools
        ):
            raise ValueError("Only automatic tool choice is supported")
        vision_enabled = getattr(self.args, "vision", True)
        if tools is not None:
            if not isinstance(tools, list) or not tools:
                raise ValueError("Supply a nonempty tool list")
            count = tool_calls.messages_ok(messages, vision_enabled=vision_enabled)
        else:
            count = vision.validate(messages, vision_enabled)
        kwargs = request.get("chat_template_kwargs", {})
        if (
            not isinstance(kwargs, dict)
            or set(kwargs) - {"enable_thinking"}
            or type(kwargs.get("enable_thinking", True)) is not bool
        ):
            raise ValueError("Invalid chat template settings")
        effort = request.get("reasoning_effort", self.args.effort)
        if effort not in ("low", "high", "max"):
            raise ValueError("Invalid reasoning_effort")
        normalized = []
        for m in messages:
            if m.get("role") == "assistant":
                m = {
                    k: v
                    for k, v in m.items()
                    if k not in ("reasoning", "reasoning_content")
                }
                if not m.get("tool_calls") and (
                    m.get("content") == ""
                    or (
                        isinstance(m.get("content"), list)
                        and all(
                            p.get("type") == "text" and p.get("text") == ""
                            for p in m["content"]
                        )
                    )
                ):
                    m = {**m, "content": " "}
            normalized.append(m)
        packed_images = []
        image_cache = getattr(self, "_image_cache", None)
        try:
            if tools:
                req = ChatCompletionRequest(
                    messages=normalized, tools=tools, reasoning_effort=effort
                )
                ctx = image_cache.capture() if count and image_cache else contextlib.nullcontext()
                with ctx as captured:
                    encoded = self.tok.encode_chat_completion(req)
                ids = encoded.tokens
                if count:
                    if len(encoded.images) != count:
                        raise ValueError("Inconsistent image count")
                    packed_images = (
                        list(captured)
                        if captured is not None and len(captured) == count
                        else [vision.pack_b64(image) for image in encoded.images]
                    )
            elif count:
                req = ChatCompletionRequest(messages=normalized, reasoning_effort=effort)
                ctx = image_cache.capture() if image_cache else contextlib.nullcontext()
                with ctx as captured:
                    encoded = self.tok.encode_chat_completion(req)
                ids = encoded.tokens
                if len(encoded.images) != count:
                    raise ValueError("Inconsistent image count")
                packed_images = (
                    list(captured)
                    if captured is not None and len(captured) == count
                    else [vision.pack_b64(image) for image in encoded.images]
                )
            else:
                ids = self.encode(normalized, effort)
        except Exception as e:
            raise ValueError("Could not encode the conversation") from e
        # The Nano template has no effort named "none". An explicitly closed
        # empty think block starts generation in the assistant answer channel.
        if not kwargs.get("enable_thinking", True):
            ids = [*ids, 34, 35]
        if not tokenize and (
            type(n) is not int or n < 1 or len(ids) + n > self.args.context
        ):
            raise ValueError("Prompt and output must fit the configured context")
        body = {
            "ids": ids,
            "max_tokens": n,
            "eos": completions.VOCAB if request.get("ignore_eos") else self.eos,
            "screen": False if temp else self.args.screen,
            "cache": self.args.cache,
            "serial": False,
            "mtp": False if temp else self.args.mtp,
            "stream": stream,
        }
        scope_keys = [
            k for k in ("session_id", "cache_salt", "prompt_cache_key") if k in request
        ]
        if len(scope_keys) > 1:
            raise ValueError("Use one session identifier")
        if scope_keys:
            scope = request[scope_keys[0]]
            if not isinstance(scope, str) or not 1 <= len(scope.encode()) <= 256:
                raise ValueError("Session key must contain 1 to 256 UTF-8 bytes")
            if not getattr(self.args, "sessions", False):
                raise ValueError("Session caching requires the Spark session profile")
            body["scope"] = scope
        if count and not tokenize:
            body["images"] = packed_images
        if temp:
            body["sample"] = [temp, minimum]
        return body

    def chat(self, request):
        if isinstance(request, dict) and request.get("stream"):
            raise ValueError("Use HTTP for streaming")
        body = self.prepare(request)
        if "scope" in body:
            raise ValueError("Use the HTTP session dispatcher for scoped requests")
        from serving import encode_wire

        wire = encode_wire(body, getattr(self, "_rust_vision_hashes", None))
        try:
            self.child.stdin.write(json.dumps(wire, separators=(",", ":")) + "\n")
            self.child.stdin.flush()
            result = self.read()
        except Exception:
            self.reset_vision_cache()
            raise
        self.sync_vision_cache(result)
        return self.response(result, request.get("model", MODEL), request)

    def response(self, result, model, request=None):
        ids = result["prompt"]
        tokens = result.pop("ids")
        request = request or {}
        message = {"role": "assistant", "content": answer(self.tok, tokens)}
        reasoning = thought(self.tok, tokens)
        if reasoning:
            message["reasoning"] = reasoning
        reason = (
            "stop"
            if not request.get("ignore_eos") and tokens[-1] == self.eos
            else "length"
        )
        if request.get("tools"):
            content, calls = tool_calls.parse(
                self.tok, tokens, truncated=(reason == "length")
            )
            if calls:
                message.update(content=content or None, tool_calls=calls)
                if reason == "stop":
                    reason = "tool_calls"
            elif reason == "length":
                message["content"] = content
        return {
            "id": f"chatcmpl-{time.time_ns()}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": model,
            "choices": [
                {
                    "index": 0,
                    "message": message,
                    "finish_reason": reason,
                }
            ],
            "usage": {
                "prompt_tokens": ids,
                "completion_tokens": len(tokens),
                "total_tokens": ids + len(tokens),
                "prompt_tokens_details": {"cached_tokens": result["cached"]},
            },
            "timings": result,
        }


def arguments():
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("--binary", type=Path, required=True)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--context", type=int)
    p.add_argument(
        "--mode", choices=["strict", "spark"], default=os.getenv("MODE", "spark")
    )
    p.add_argument(
        "--profile",
        choices=["auto", "1x32k", "1x128k", "1x1m", "4x64k", "16x64k", "32x32k"],
        default=os.getenv("PROFILE", "auto"),
    )
    p.add_argument(
        "--prefill", type=int, help="maximum prompt rows per batch, 8 or 128..32768"
    )
    p.add_argument("--effort", choices=["low", "high", "max"], default="low")
    p.add_argument("--max-tokens", type=int, default=256)
    p.add_argument("--screen", action=argparse.BooleanOptionalAction)
    p.add_argument("--mtp", action=argparse.BooleanOptionalAction)
    p.add_argument(
        "--drafter",
        type=Path,
        default=os.getenv("SPARKCHONK_DRAFTER") or None,
        help="DFlash2 drafter directory (auto-detected beside --weights by default)",
    )
    p.add_argument(
        "--no-drafter",
        action="store_true",
        help="Disable DFlash2 speculative drafting and use built-in MTP only",
    )
    p.add_argument("--vision", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--image", type=Path, action="append")
    p.add_argument("--cache", action="store_true")
    p.add_argument("--port", type=int, default=int(os.getenv("PORT", "8893")))
    p.add_argument("--prompt")
    p.add_argument("--lanes", type=int, choices=range(1, 33))
    p.add_argument(
        "--kv-pool-tokens",
        type=int,
        default=0,
        help="Shared mapped KV budget, 0 for device sizing",
    )
    p.add_argument(
        "--prefix-cache-dir", type=Path, default=os.getenv("PREFIX_CACHE_DIR") or None
    )
    p.add_argument(
        "--prefix-cache-gb", type=int, default=os.getenv("PREFIX_CACHE_GB") or None
    )
    p.add_argument(
        "--session-slots",
        type=int,
        help="Resident session count including idle prompts, up to 64",
    )
    args = p.parse_args()
    compatible = (
        not args.cache
        and args.screen is not False
        and args.mtp is not False
    )
    profiles = {
        "auto": (16, 1048576) if compatible else (1, 32768),
        "1x32k": (1, 32768),
        "1x128k": (1, 131072),
        "1x1m": (1, 1048576),
        "4x64k": (4, 65536),
        "16x64k": (16, 65536),
        "32x32k": (32, 32768),
    }
    if args.profile not in profiles or args.mode not in ("strict", "spark"):
        p.error("Invalid PROFILE or MODE")
    lanes, context = profiles[args.profile]
    if args.context is None:
        args.context = context
    if not 2 <= args.context <= 1048576 or not 1 <= args.port <= 65535:
        p.error("Invalid context or port")
    args.lanes = args.lanes or lanes
    spark = args.mode == "spark"
    args.engine_mode = "flash" if spark else "fidelity"
    if args.mtp is None:
        args.mtp = not args.cache
    if args.screen is None:
        args.screen = True
    if args.lanes > 1 and not (args.mtp and args.screen and args.context >= 8):
        p.error("multiple lanes require MTP and screened head")
    if args.prefill is None:
        args.prefill = 32768 if spark or args.context <= 131072 else 16384
    if args.prefill != 8 and not 128 <= args.prefill <= 32768:
        p.error("--prefill must be 8 or between 128 and 32768")
    if args.mtp and args.cache:
        p.error("--mtp cannot be combined with --cache")
    if args.no_drafter:
        args.drafter = None
    elif args.drafter is not None:
        if not (args.drafter / "model.safetensors").is_file():
            p.error(f"Missing DFlash2 drafter weights in {args.drafter}")
    elif args.mtp:
        for name in (
            "NemoChonk-Nano-95B-A7B-DFlash2-tlwu",
            "NemoChonk-Nano-95B-A7B-DFlash2",
        ):
            default_drafter = args.weights.parent / name
            if (default_drafter / "model.safetensors").is_file():
                args.drafter = default_drafter
                break
    args.sessions = compatible and args.context >= 8
    if args.session_slots is None:
        args.session_slots = (
            max(args.lanes, 32) if args.sessions and args.profile == "auto" else args.lanes
        )
    elif not args.sessions or not args.lanes <= args.session_slots <= 64:
        p.error(
            "--session-slots requires session mode and a count from --lanes through 64"
        )
    if args.kv_pool_tokens and (
        not args.sessions
        or args.kv_pool_tokens < args.context
        or args.kv_pool_tokens % 16384
    ):
        p.error(
            "--kv-pool-tokens requires session mode and a multiple of 16384 covering --context"
        )
    if args.prefix_cache_dir:
        if args.prefix_cache_gb is None:
            args.prefix_cache_gb = 32
        if not args.sessions or not 1 <= args.prefix_cache_gb <= 1024:
            p.error("NVMe offload requires session mode and 1 to 1024 GiB")
    elif args.prefix_cache_gb is not None:
        p.error("--prefix-cache-gb requires --prefix-cache-dir")
    if args.image and (
        not args.vision or args.prompt is None or len(args.image) > vision.MAX_IMAGES
    ):
        p.error(f"--image requires ask with vision and up to {vision.MAX_IMAGES} images")
    return args


if __name__ == "__main__":
    opts = arguments()
    content = vision.prompt(opts.prompt, opts.image)
    with contextlib.closing(Runner(opts)) as runner:
        if opts.prompt is not None:
            print(
                json.dumps(
                    runner.chat({"messages": [{"role": "user", "content": content}]})
                )
            )
        else:
            serve(runner)

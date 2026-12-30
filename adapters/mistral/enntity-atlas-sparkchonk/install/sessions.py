# SPDX-License-Identifier: AGPL-3.0-only
"""Keep one JSONL owner. A tick can admit arrivals while older jobs decode."""

import hashlib
import json
import queue
import time
from pathlib import Path


def configure(env, args):
    for name in (
        "NANO_KV_POOL",
        "NANO_SESSION_SLOTS",
        "NANO_PREFIX_DIR",
        "NANO_PREFIX_GB",
        "NANO_PREFIX_NAMESPACE",
    ):
        env.pop(name, None)
    if not args.sessions:
        return
    env["NANO_SESSION_SLOTS"] = str(args.session_slots)
    env["NANO_KV_POOL"] = str(args.kv_pool_tokens)
    if args.prefix_cache_dir:
        # Match SparkQwen's separate per-recipe cache. Include the executable
        # and verified checkpoint manifest so kernel or model changes cannot hit.
        with args.binary.open("rb") as f:
            h = hashlib.file_digest(f, "sha256")
        h.update(Path(__file__).with_name("fetch.py").read_bytes())
        h.update(str((args.mode, args.prefill, args.screen, args.mtp)).encode())
        env.update(
            NANO_PREFIX_DIR=str(args.prefix_cache_dir.expanduser().resolve()),
            NANO_PREFIX_GB=str(args.prefix_cache_gb),
            NANO_PREFIX_NAMESPACE=h.hexdigest(),
        )


def eligible(body):
    return not body.get("logprobs") and (
        (body.get("mtp") and body.get("screen")) or bool(body.get("sample"))
    )


def run(dispatch):
    r = dispatch.runner
    pending = {}
    sequence = 0
    barrier = None
    closing = False
    limit = max(r.args.lanes * 2, 64)
    while pending or barrier is not None or not closing:
        new = []
        try:
            idle = not pending
            coalesce = None
            while not closing and barrier is None and len(pending) < limit:
                try:
                    if not pending:
                        job = dispatch.jobs.get(block=True)
                    elif coalesce is not None and len(new) < r.args.lanes:
                        rem = coalesce - time.monotonic()
                        if rem <= 0:
                            break
                        job = dispatch.jobs.get(timeout=rem)
                    else:
                        job = dispatch.jobs.get_nowait()
                except queue.Empty:
                    break
                if job is None:
                    closing = True
                    break
                if not eligible(job.body):
                    barrier = job
                    break
                sequence += 1
                pending[sequence] = job
                scope = job.body.pop("scope", None)
                from serving import encode_wire

                new.append(
                    {
                        "tag": sequence,
                        "scope": scope,
                        "req": encode_wire(
                            job.body, getattr(r, "_rust_vision_hashes", None)
                        ),
                    }
                )
                if (
                    idle
                    and r.args.lanes > 1
                    and dispatch.window > 0
                    and job.body.get("max_tokens", 256) > 1
                ):
                    now = time.monotonic()
                    if coalesce is None:
                        coalesce = now + min(dispatch.window, 0.003)
                    elif len(new) == 2:
                        coalesce = max(coalesce, now + dispatch.window)
            if not pending:
                if barrier is not None:
                    dispatch.execute([barrier])
                    barrier = None
                continue
            tick = {"tick": new}
            if gone := [tag for tag, job in pending.items() if job.gone]:
                tick["cancel"] = gone
            r.child.stdin.write(json.dumps(tick, separators=(",", ":")) + "\n")
            r.child.stdin.flush()
            while True:
                event = r.read()
                if "chunk" not in event:
                    break
                job = pending[event["lane"]]
                piece = event["chunk"]
                job.tokens.extend(piece)
                job.events.put(piece)
            if hasattr(r, "sync_vision_cache"):
                r.sync_vision_cache(event)
            r.info.update(
                kv_mapped_tokens=event["kv_mapped_tokens"], queued=event["queued"]
            )
            for item in event["done"]:
                job = pending[item["tag"]]
                row = item["row"]
                if job.body["stream"] and row["ids"] != job.tokens:
                    raise RuntimeError("Stream and final tokens differ")
                job.events.put(row)
                del pending[item["tag"]]
        except Exception as exc:  # noqa: BLE001 - report owner failures to every blocked caller
            if hasattr(r, "reset_vision_cache"):
                r.reset_vision_cache()
            for job in pending.values():
                job.events.put(exc)
            pending.clear()
            if barrier is not None:
                barrier.events.put(exc)
                barrier = None

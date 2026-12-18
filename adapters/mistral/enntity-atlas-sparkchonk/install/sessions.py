# SPDX-License-Identifier: AGPL-3.0-only
"""Keep one JSONL owner. A tick can admit arrivals while older jobs decode."""

import hashlib
import json
import queue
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
    return body.get("mtp") and body.get("screen") and not body.get("images")


def run(dispatch):
    r = dispatch.runner
    pending = {}
    sequence = 0
    barrier = None
    closing = False
    while pending or barrier is not None or not closing:
        new = []
        try:
            while not closing and barrier is None and len(pending) < r.args.lanes:
                try:
                    job = dispatch.jobs.get(block=not pending)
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
                new.append(
                    {
                        "tag": sequence,
                        "scope": job.body.pop("scope", None),
                        "req": job.body,
                    }
                )
            if not pending:
                if barrier is not None:
                    dispatch.execute([barrier])
                    barrier = None
                continue
            r.child.stdin.write(json.dumps({"tick": new}, separators=(",", ":")) + "\n")
            r.child.stdin.flush()
            while True:
                event = r.read()
                if "chunk" not in event:
                    break
                job = pending[event["lane"]]
                piece = event["chunk"]
                job.tokens.extend(piece)
                job.events.put(piece)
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
            for job in pending.values():
                job.events.put(exc)
            pending.clear()
            if barrier is not None:
                barrier.events.put(exc)
                barrier = None

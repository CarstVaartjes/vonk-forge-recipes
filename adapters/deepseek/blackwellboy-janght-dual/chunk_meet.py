#!/usr/bin/env python3
"""Start meeting of the Ocean's 12 recipe (a Vonk platform addition): both ranks agree on one prompt-reading chunk.

The creator's `oceans12 start` (Blackwellboy/dsv41-1214-oceans12-be) reads MemAvailable on the head and on the worker, takes
the smaller, and gives both ranks the same DS41J_PREFILL_CHUNK: 8192 from 119,200 MB, 4096 from 117,200 MB, else 2048 (MB as
it counts them, MemAvailable kB / 1024). Here each rank starts in its own container, so the two meet once over TCP after each
has prepared its pack:

  chunk_meet.py lead ADDR PORT     rank 0: listen on ADDR:PORT, take rank 1's MemAvailable, pick the chunk from the smaller of
                                   the two, send it back and print it
  chunk_meet.py follow ADDR PORT   rank 1: connect to rank 0's ADDR:PORT (retrying), send its MemAvailable, print the chunk it
                                   gets back

The meeting is also the start gate: neither rank returns before the other has prepared its pack, so the two engines start
within moments of each other (the worker retries its connection to the head for only about 20 s). It has no deadline of its
own and logs once when it starts waiting. Rank 0 is the endpoint: a start whose log stops growing for the platform's load-stall
window ends there. Rank 1 is a worker rank, held to no stall window of its own; it ends with the group when rank 0's start
ends. The chunk goes to stdout, the log line to stderr. Standard library only.
"""

from __future__ import annotations

import socket
import sys
import time

MEMINFO = "/proc/meminfo"
RETRY_S = 1.0
REPLY_TIMEOUT_S = 30.0


def mem_available_mb() -> int:
    """MemAvailable as the creator's launcher counts it: kB / 1024, rounded down."""
    with open(MEMINFO, encoding="ascii") as meminfo:
        for line in meminfo:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) // 1024
    raise SystemExit(f"chunk_meet: no MemAvailable in {MEMINFO}")


def pick(mb: int) -> int:
    """The creator's chunk for the smaller MemAvailable of the two Sparks."""
    if mb >= 119200:
        return 8192
    if mb >= 117200:
        return 4096
    return 2048


def log(message: str) -> None:
    print(f"chunk_meet: {message}", file=sys.stderr, flush=True)


def lead(addr: str, port: int) -> int:
    log(f"waiting at {addr}:{port} for the worker to finish preparing")
    with socket.create_server((addr, port), backlog=4) as server:
        while True:
            connection, _ = server.accept()
            with connection:
                connection.settimeout(REPLY_TIMEOUT_S)
                try:
                    worker = int(connection.makefile("r").readline())
                except (OSError, ValueError):
                    continue
                head = mem_available_mb()
                chunk = pick(min(head, worker))
                try:
                    connection.sendall(f"{chunk}\n".encode())
                except OSError:
                    continue
            log(f"reading prompts {chunk} tokens at a time ({head} MB available on the head, {worker} MB on the worker)")
            if chunk != 8192:
                log("8192 needs about 119200 MB available on each Spark")
            return chunk


def follow(addr: str, port: int) -> int:
    log(f"waiting for the head at {addr}:{port} to finish preparing")
    while True:
        try:
            with socket.create_connection((addr, port), timeout=REPLY_TIMEOUT_S) as connection:
                connection.sendall(f"{mem_available_mb()}\n".encode())
                chunk = int(connection.makefile("r").readline())
        except (OSError, ValueError):
            time.sleep(RETRY_S)
            continue
        log(f"reading prompts {chunk} tokens at a time (the head's choice)")
        return chunk


def main(argv: list[str]) -> int:
    if len(argv) == 3 and argv[0] in ("lead", "follow"):
        role = lead if argv[0] == "lead" else follow
        print(role(argv[1], int(argv[2])), flush=True)
        return 0
    print(__doc__, file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

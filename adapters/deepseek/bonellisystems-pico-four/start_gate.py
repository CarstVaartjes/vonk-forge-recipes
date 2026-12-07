#!/usr/bin/env python3
"""Start gate of the dsgb10 recipes (a Vonk platform addition): no rank starts its engine before every rank is ready.

Each rank converts its own share of the checkpoint before its first start, and dsgb10's ring bootstrap waits at most
600 s for a neighbour (engine/comm/ring.h, not configurable). A rank that started ten minutes before a slower peer
would die, the platform would restart the group, the slower conversion would start over, and the ranks that were
done would time out again. So a rank whose pack is complete first opens its gate, then waits until every rank's gate
answers, and only then starts its engine; the ranks then reach the ring within seconds of each other.

  start_gate.py open ADDR PORT     answer connections on ADDR:PORT for as long as the rank runs (in the background)
  start_gate.py wait PORT ADDR...  return once every ADDR:PORT answers; there is no deadline: the platform's start
                                   stall window owns that wait, as for the peer watchdog's beacons

PORT is one above the platform's rendezvous port (VONK_MASTER_PORT), which a worker's peer watchdog beacon holds.
`open` closes every inherited descriptor first, so it never keeps that beacon open after the engine has exited.
Standard library only.
"""

from __future__ import annotations

import os
import socket
import sys
import time

RETRY_S = 1.0
REPORT_S = 60.0


def open_gate(addr: str, port: int) -> None:
    os.closerange(3, os.sysconf("SC_OPEN_MAX"))
    with socket.create_server((addr, port), backlog=16) as server:
        while True:
            connection, _ = server.accept()
            connection.close()


def answers(addr: str, port: int) -> bool:
    try:
        with socket.create_connection((addr, port), timeout=2):
            return True
    except OSError:
        return False


def wait(port: int, addrs: list[str]) -> None:
    pending = list(addrs)
    reported = 0.0
    while True:
        pending = [addr for addr in pending if not answers(addr, port)]
        if not pending:
            return
        now = time.monotonic()
        if now - reported >= REPORT_S:
            print(f"start_gate: waiting for the ranks at {', '.join(pending)} to finish preparing", flush=True)
            reported = now
        time.sleep(RETRY_S)


def main(argv: list[str]) -> int:
    if len(argv) == 3 and argv[0] == "open":
        open_gate(argv[1], int(argv[2]))
        return 0
    if len(argv) >= 3 and argv[0] == "wait":
        wait(int(argv[1]), argv[2:])
        return 0
    print(__doc__, file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

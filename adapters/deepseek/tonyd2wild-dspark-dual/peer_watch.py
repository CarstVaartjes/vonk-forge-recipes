#!/usr/bin/env python3
"""Peer watchdog for a multi-Spark vLLM ``mp`` launch (a Vonk platform addition).

A peer that stays alive but becomes unreachable (a fabric partition, a lost host)
leaves vLLM's ``mp`` executor hanging while rank 0 still answers ``/health``. This
module turns that into a rank 0 exit, which the platform already answers by
restarting the whole group (crash-only).

* Worker rank (``VONK_RANK`` > 0): bind a listening socket, the beacon, on
  ``(VONK_LOCAL_ADDR, VONK_MASTER_PORT)`` and exec the engine with it inherited.
  The beacon is never accepted: the kernel completes rank 0's connection into the
  backlog and resets it when the engine process, its last holder, exits.
* Rank 0: run the engine as a child in its own session and hold one TCP connection
  to each peer's beacon, with keepalive and ``TCP_USER_TIMEOUT``. The event is that
  connection closing or timing out: the child's process group gets SIGTERM, then
  SIGKILL after a grace, and the launcher exits 1. SIGTERM and SIGINT are forwarded
  to the child, and otherwise the launcher exits with the child's code.
* Without ``VONK_PEER_ADDRS`` (one Spark, or a run started before the platform
  provided it) the engine is exec'd exactly as before, with no watchdog.

The beacon sees a dead process, a lost host and a partition of the path to
``VONK_LOCAL_ADDR``. It does not see a wedged but live process, whose sockets the
kernel still answers.

Standard library only, compatible with the adapter images' Python. Every vLLM
``mp`` multi-node adapter carries a byte-identical copy next to its launcher
(``tests/recipes/test_peer_watch.py``).
"""

from __future__ import annotations

import enum
import os
import queue
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time

# Keepalive: 3 s idle, then 3 probes 2 s apart; TCP_USER_TIMEOUT bounds the same
# 9 s for unacknowledged data and for the connect itself.
KEEPALIVE_IDLE_S = 3
KEEPALIVE_INTERVAL_S = 2
KEEPALIVE_PROBES = 3
USER_TIMEOUT_MS = (KEEPALIVE_IDLE_S + KEEPALIVE_INTERVAL_S * KEEPALIVE_PROBES) * 1000
# Between SIGTERM and SIGKILL of the engine's group after a lost peer.
GRACE_S = 10.0
# Between connect attempts before a peer's beacon answers; there is no deadline,
# the platform's start stall window owns that wait.
RETRY_S = 1.0
BACKLOG = 16
FORWARDED = (signal.SIGTERM, signal.SIGINT)

# Holds the worker's beacon until the exec replaces this process.
_BEACON: list[socket.socket] = []


class State(enum.Enum):
    WATCHING = "watching"  # the engine runs; each peer's beacon is dialled and held
    STOPPING = "stopping"  # a stop signal went to the engine; a lost peer is expected
    DRAINING = "draining"  # a peer was lost; the engine's group is being ended
    EXITED = "exited"


class Event(enum.Enum):
    PEER_CONNECTED = "peer-connected"
    PEER_LOST = "peer-lost"
    STOP_REQUESTED = "stop-requested"
    GRACE_EXPIRED = "grace-expired"
    CHILD_EXITED = "child-exited"


EDGES = {
    (State.WATCHING, Event.PEER_CONNECTED): State.WATCHING,
    (State.WATCHING, Event.PEER_LOST): State.DRAINING,
    (State.WATCHING, Event.STOP_REQUESTED): State.STOPPING,
    (State.WATCHING, Event.CHILD_EXITED): State.EXITED,
    (State.STOPPING, Event.STOP_REQUESTED): State.STOPPING,
    (State.STOPPING, Event.CHILD_EXITED): State.EXITED,
    (State.DRAINING, Event.GRACE_EXPIRED): State.DRAINING,
    (State.DRAINING, Event.CHILD_EXITED): State.EXITED,
}


def transition(state: State, event: Event) -> State:
    """The one transition function: an event a state does not handle changes nothing."""
    return EDGES.get((state, event), state)


def _log(message: str) -> None:
    print(f"vonk peer_watch: {message}", file=sys.stderr, flush=True)


def _family(address: str) -> int:
    return socket.AF_INET6 if ":" in address else socket.AF_INET


def placement(environ: dict[str, str]) -> tuple[int, list[str], str, int] | None:
    """(rank, peers, local address, port) from the platform placement, or None."""
    raw = environ.get("VONK_PEER_ADDRS")
    if not raw:
        return None
    try:
        peers = raw.split(",")
        rank = int(environ["VONK_RANK"])
        local = environ["VONK_LOCAL_ADDR"]
        port = int(environ["VONK_MASTER_PORT"])
        if len(peers) < 2 or not 0 <= rank < len(peers) or peers[rank] != local:
            raise ValueError("this rank is not in VONK_PEER_ADDRS")
        if not 0 < port < 65536:
            raise ValueError("VONK_MASTER_PORT is out of range")
    except (KeyError, ValueError) as error:
        _log(f"placement is unusable ({error}); the engine runs without the watchdog")
        return None
    return rank, peers, local, port


def beacon(local: str, port: int) -> socket.socket:
    """A listening socket the engine inherits and never accepts on."""
    sock = socket.socket(_family(local), socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind((local, port))
    sock.listen(BACKLOG)
    sock.set_inheritable(True)
    return sock


def connect(address: str, port: int, local: str, factory=socket.socket) -> socket.socket:
    """One connection to a peer's beacon, from this rank's fabric address."""
    sock = factory(_family(address), socket.SOCK_STREAM)
    try:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
        for name, value in (
            ("TCP_KEEPIDLE", KEEPALIVE_IDLE_S),
            ("TCP_KEEPINTVL", KEEPALIVE_INTERVAL_S),
            ("TCP_KEEPCNT", KEEPALIVE_PROBES),
            ("TCP_USER_TIMEOUT", USER_TIMEOUT_MS),
        ):
            option = getattr(socket, name, None)
            if option is not None:  # Linux has all four
                sock.setsockopt(socket.IPPROTO_TCP, option, value)
        sock.bind((local, 0))
        sock.connect((address, port))
    except OSError:
        sock.close()
        raise
    return sock


def _quiet_thread(target, *args) -> None:
    def body() -> None:
        # Stop signals go to the main thread only, so its event wait wakes for them.
        signal.pthread_sigmask(signal.SIG_BLOCK, FORWARDED)
        target(*args)

    threading.Thread(target=body, daemon=True).start()


def _watch_peer(address, port, local, events, dial, retry_s) -> None:
    waiting = False
    while True:
        try:
            sock = dial(address, port, local)
            break
        except OSError as error:
            if not waiting:
                _log(f"waiting for the beacon of {address}:{port} ({error})")
                waiting = True
            time.sleep(retry_s)
    events.put((Event.PEER_CONNECTED, f"{address}:{port}"))
    try:
        while sock.recv(4096):
            pass  # the beacon never sends; anything else is ignored
        reason = "closed"
    except OSError as error:
        reason = error.strerror or type(error).__name__
    finally:
        sock.close()
    events.put((Event.PEER_LOST, f"{address}:{port} {reason}"))


def _signal_group(pid: int, signum: int) -> None:
    try:
        os.killpg(pid, signum)
    except ProcessLookupError:
        pass


def _exit_code(returncode: int) -> int:
    return 128 - returncode if returncode < 0 else returncode


def supervise(
    path: str,
    argv: list[str],
    peers: list[str],
    local: str,
    port: int,
    dial=connect,
    retry_s: float = RETRY_S,
    grace_s: float = GRACE_S,
) -> int:
    """Run the engine as a child while every peer's beacon holds; return the exit code."""
    events: queue.SimpleQueue = queue.SimpleQueue()
    for signum in FORWARDED:
        signal.signal(signum, lambda number, _frame: events.put((Event.STOP_REQUESTED, number)))
    child = subprocess.Popen(argv, executable=path, start_new_session=True)
    _quiet_thread(lambda: events.put((Event.CHILD_EXITED, child.wait())))
    for address in peers:
        _quiet_thread(_watch_peer, address, port, local, events, dial, retry_s)
    _log(f"engine pid {child.pid}; watching {', '.join(peers)} on port {port}")
    state = State.WATCHING
    deadline = None
    code = 1
    while state is not State.EXITED:
        try:
            wait = None if deadline is None else max(0.0, deadline - time.monotonic())
            event, detail = events.get(timeout=wait)
        except queue.Empty:
            event, detail = Event.GRACE_EXPIRED, None
        edge = (state, event) in EDGES
        if edge and event is Event.PEER_CONNECTED:
            _log(f"holding the beacon of {detail}")
        elif edge and event is Event.PEER_LOST:
            _log(f"lost peer {detail}; ending the engine and exiting 1")
            _signal_group(child.pid, signal.SIGTERM)
            deadline = time.monotonic() + grace_s
        elif edge and event is Event.STOP_REQUESTED:
            try:
                os.kill(child.pid, detail)
            except ProcessLookupError:
                pass
        elif edge and event is Event.GRACE_EXPIRED:
            _signal_group(child.pid, signal.SIGKILL)
            deadline = None
        elif edge and event is Event.CHILD_EXITED:
            code = 1 if state is State.DRAINING else _exit_code(detail)
        state = transition(state, event)
    return code


def exec_engine(path: str, argv: list[str]) -> None:
    """Exec the engine as ``os.execv`` would, under the watchdog on several Sparks."""
    found = placement(dict(os.environ))
    if found is None:
        return os.execv(path, argv)
    rank, peers, local, port = found
    if rank > 0:
        try:
            _BEACON.append(beacon(local, port))
            _log(f"beacon on {local}:{port}")
        except OSError as error:
            _log(f"cannot bind the beacon on {local}:{port} ({error}); rank 0 cannot watch this rank")
        return os.execv(path, argv)
    sys.exit(supervise(path, argv, peers[1:], local, port))


def main(arguments: list[str]) -> None:
    """``peer_watch.py ENGINE [ARGUMENT...]`` for a shell launcher's ``exec``."""
    if not arguments:
        raise SystemExit("usage: peer_watch.py ENGINE [ARGUMENT...]")
    engine = arguments[0]
    path = engine if "/" in engine else shutil.which(engine)
    if path is None:
        raise SystemExit(f"{engine}: not found")
    exec_engine(path, arguments)


if __name__ == "__main__":
    main(sys.argv[1:])

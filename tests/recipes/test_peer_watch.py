"""The vLLM ``mp`` peer watchdog: one byte-identical copy per adapter, and what it does.

A multi-Spark vLLM recipe that is not on Ray runs vLLM's ``mp`` executor, which hangs
while a peer is alive but unreachable. Each such adapter copies ``peer_watch.py`` next to
its launcher; ``test_adapter_rendezvous.py`` proves each launcher execs through it. The
behaviour runs the real module as rank 0 or a worker on loopback, with a fake engine.
"""

from __future__ import annotations

import importlib.util
import os
import posixpath
import select
import signal
import socket
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from pathlib import Path

import pytest
from repo_root import ROOT

from tests.documents import recipe_document
from tests.recipes.test_ray_poll_interpreter import launcher_source


def mp_vllm_slugs() -> list[str]:
    """Every multi-Spark vLLM recipe whose executor is not Ray (vLLM's ``mp``)."""
    found = []
    for path in sorted((ROOT / "recipes").glob("*.json")):
        document = recipe_document(path.stem)
        topology = document["topology"]
        if (
            document["runtime"]["engine"] == "vllm"
            and topology.get("node_count", 1) >= 2
            and topology["parallelism"]["backend"] != "ray"
        ):
            found.append(path.stem)
    return found


MP_VLLM = mp_vllm_slugs()


def _copy(slug: str) -> Path:
    return (
        ROOT
        / recipe_document(slug)["execution"]["build"]["context"]["path"]
        / "peer_watch.py"
    )


REFERENCE = ROOT / "adapters/_shared/peer_watch.py"  # placed in each adapter
_spec = importlib.util.spec_from_file_location("peer_watch", REFERENCE)
assert _spec is not None
assert _spec.loader is not None
peer_watch = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(peer_watch)


def test_every_mp_launcher_carries_the_one_peer_watch() -> None:
    reference = REFERENCE.read_bytes()
    unwatched = []
    for slug in MP_VLLM:
        document = recipe_document(slug)
        target = document["runtime"]["entrypoint"][0]
        wanted = [
            "COPY",
            "peer_watch.py",
            posixpath.join(posixpath.dirname(target), "peer_watch.py"),
        ]
        dockerfile = (ROOT / document["execution"]["build"]["dockerfile"]).read_text()
        copied = any(line.split() == wanted for line in dockerfile.splitlines())
        launcher = launcher_source(document)
        if not copied or launcher is None or _copy(slug).read_bytes() != reference:
            unwatched.append(slug)
    assert not unwatched, (
        f"no byte-identical peer_watch.py next to the launcher: {unwatched}"
    )


def _free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


_LAUNCHED: list[subprocess.Popen[str]] = []


@pytest.fixture(autouse=True)
def _reap() -> Iterator[None]:
    yield
    while _LAUNCHED:
        launcher = _LAUNCHED.pop()
        if launcher.poll() is None:
            launcher.kill()
            launcher.wait()


def _launch(
    rank: int, port: int, engine: str, stdin: int | None = None
) -> subprocess.Popen[str]:
    environment = {
        **os.environ,
        "VONK_RANK": str(rank),
        "VONK_PEER_ADDRS": "127.0.0.1,127.0.0.1",
        "VONK_LOCAL_ADDR": "127.0.0.1",
        "VONK_MASTER_PORT": str(port),
    }
    launcher = subprocess.Popen(
        [sys.executable, str(REFERENCE), sys.executable, "-c", engine],
        env=environment,
        stdin=stdin,
        stdout=subprocess.PIPE,
        text=True,
    )
    _LAUNCHED.append(launcher)
    return launcher


def _line(launcher: subprocess.Popen[str]) -> str:
    """The engine's next output line; a wrong watchdog fails here instead of hanging."""
    assert launcher.stdout is not None
    assert select.select([launcher.stdout], [], [], 10)[0], "no output from the engine"
    return launcher.stdout.readline()


def _dialled(beacon: socket.socket) -> bool:
    """Whether rank 0's connection sits in the never-accepted beacon's backlog."""
    return bool(select.select([beacon], [], [], 10)[0])


SLEEPER = "import os, time; print(os.getpid(), flush=True); time.sleep(30)"


def test_a_lost_peer_ends_the_engine_and_rank_0_exits_1() -> None:
    with socket.create_server(("127.0.0.1", 0)) as beacon:
        launcher = _launch(0, beacon.getsockname()[1], SLEEPER)
        engine = int(_line(launcher))
        assert _dialled(beacon)
    # Closing a beacon resets the connections in its backlog, as a worker's exit does.
    assert launcher.wait(timeout=10) == 1
    with pytest.raises(ProcessLookupError):
        os.kill(engine, 0)


def test_rank_0_exits_with_the_engine_code() -> None:
    launcher = _launch(0, _free_port(), "import sys; sys.exit(3)")
    assert launcher.wait(timeout=10) == 3


# The handler may interrupt the main thread inside print() (a reentrant buffered
# write raises), so it writes with os.write and exits with os._exit instead.
STOPPABLE = """
import os, signal, time
def stop(*_):
    os.write(1, b"stopping\\n")
    time.sleep(0.1)
    os._exit(7)
signal.signal(signal.SIGTERM, stop)
print("up", flush=True)
time.sleep(30)
"""


def test_a_stop_signal_reaches_the_engine_and_a_peer_lost_meanwhile_changes_nothing() -> (
    None
):
    with socket.create_server(("127.0.0.1", 0)) as beacon:
        launcher = _launch(0, beacon.getsockname()[1], STOPPABLE)
        assert _line(launcher) == "up\n"
        assert _dialled(beacon)
        launcher.send_signal(signal.SIGTERM)
        assert _line(launcher) == "stopping\n"
    assert launcher.wait(timeout=10) == 7


def test_a_worker_beacon_lives_exactly_as_long_as_the_engine() -> None:
    port = _free_port()
    engine = "import sys; print('up', flush=True); sys.stdin.read()"
    worker = _launch(1, port, engine, stdin=subprocess.PIPE)
    # The engine runs only after the exec, so a beacon closed on exec refuses this.
    assert _line(worker) == "up\n"
    with socket.create_connection(("127.0.0.1", port), timeout=10) as dial:
        assert worker.stdin is not None
        worker.stdin.close()
        assert worker.wait(timeout=10) == 0
        # The engine's exit closed the never-accepted beacon, which resets the dial.
        with pytest.raises(ConnectionResetError):
            dial.recv(1)


def test_rank_0_dials_from_its_fabric_address_with_keepalive_and_a_user_timeout() -> (
    None
):
    # Keepalive plus TCP_USER_TIMEOUT is what turns a silent partition into an error.
    # Linux answers on all of 127/8, so there the source is 127.0.0.2 only if
    # connect binds it; elsewhere only 127.0.0.1 exists.
    local = "127.0.0.2" if sys.platform == "linux" else "127.0.0.1"
    with socket.create_server(("127.0.0.1", 0)) as beacon:
        dial = peer_watch.connect("127.0.0.1", beacon.getsockname()[1], local)
        with dial:
            assert dial.getsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE)
            for name, value in (
                ("TCP_KEEPIDLE", 3),
                ("TCP_KEEPINTVL", 2),
                ("TCP_KEEPCNT", 3),
                ("TCP_USER_TIMEOUT", 9000),
            ):
                if hasattr(socket, name):  # all four on Linux, where the engines run
                    option = getattr(socket, name)
                    assert dial.getsockopt(socket.IPPROTO_TCP, option) == value, name
            assert dial.getsockname()[0] == local


IGNORES_TERM = """
import os, signal, sys, time
signal.signal(signal.SIGTERM, signal.SIG_IGN)
open(sys.argv[1], "w").write(str(os.getpid()))
time.sleep(30)
"""


def test_an_engine_that_ignores_sigterm_is_killed_after_the_grace(
    tmp_path: Path,
) -> None:
    pid_file = tmp_path / "engine.pid"
    handlers = {number: signal.getsignal(number) for number in peer_watch.FORWARDED}
    with socket.create_server(("127.0.0.1", 0)) as beacon:

        def lose_the_peer() -> None:
            # Once rank 0 holds the beacon and the engine ignores SIGTERM, the
            # peer goes away.
            deadline = time.monotonic() + 10
            while not pid_file.exists() and time.monotonic() < deadline:
                select.select([], [], [], 0.01)
            _dialled(beacon)
            beacon.close()

        loser = threading.Thread(target=lose_the_peer)
        loser.start()
        started = time.monotonic()
        try:
            code = peer_watch.supervise(
                sys.executable,
                [sys.executable, "-c", IGNORES_TERM, str(pid_file)],
                ["127.0.0.1"],
                "127.0.0.1",
                beacon.getsockname()[1],
                grace_s=0.2,
            )
        finally:
            loser.join()
            for number, handler in handlers.items():
                signal.signal(number, handler)
    assert code == 1
    # SIGKILL after the grace, long before the engine's own 30 s would end it.
    assert time.monotonic() - started < 10
    with pytest.raises(ProcessLookupError):
        os.kill(int(pid_file.read_text()), 0)


@pytest.mark.parametrize(
    ("environment", "expected"),
    [
        ({}, None),  # one Spark, or a run started before the platform provided peers
        (
            {
                "VONK_PEER_ADDRS": "192.0.2.1,192.0.2.2",
                "VONK_RANK": "1",
                "VONK_LOCAL_ADDR": "192.0.2.9",
                "VONK_MASTER_PORT": "29500",
            },
            None,
        ),
        (
            {
                "VONK_PEER_ADDRS": "192.0.2.1,192.0.2.2",
                "VONK_RANK": "1",
                "VONK_LOCAL_ADDR": "192.0.2.2",
                "VONK_MASTER_PORT": "29500",
            },
            (1, ["192.0.2.1", "192.0.2.2"], "192.0.2.2", 29500),
        ),
    ],
)
def test_without_a_usable_placement_the_engine_runs_unwatched(
    environment: dict[str, str], expected: object
) -> None:
    assert peer_watch.placement(environment) == expected

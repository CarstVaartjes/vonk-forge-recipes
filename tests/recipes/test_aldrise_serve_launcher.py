"""amarjeet's ALDRISE wrapper (``aldrise-serve``), run with a fake ``taskset``, ``q4_engine`` and ``q4_http``.

The wrapper starts the engine with the creator's flags and settings (``unified_decode.env`` with ``/release/`` pointed at
the sidecars, start.sh's two settings, the caller's ``Q4_*`` last), waits a bounded time for its socket in a run directory
under ``$TMPDIR`` (which also holds a writable copy of the cuBLASLt plan table), then serves ``q4_http``; either process
exiting ends the other and the wrapper.
"""

import json
import os
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

import pytest
from repo_root import ROOT

WRAPPER = ROOT / "adapters/qwen/amarjeet-qwen4-aldrise-single/aldrise-serve"
ARGS = [
    "--served-model-name",
    "qwen4-35b-a3b",
    "--host",
    "0.0.0.0",
    "--port",
    "8017",
    "--max-ctx",
    "1048576",
    "--max-batch",
    "8",
]
FAKE_TASKSET = """#!/bin/bash
echo "taskset $1 $2" >> "$LOG"
shift 2
exec "$@"
"""
# Logs its argv and Q4_* environment as one JSON line; ENGINE_MODE exit (before its socket), hang (no socket), or
# serve: binds the socket (relative to its directory, so a long test path stays under the socket path limit), then
# lives ENGINE_SECONDS. ENGINE_IGNORES_TERM makes it ignore TERM.
FAKE_ENGINE = """import json, os, signal, socket, sys, time
argv = sys.argv[1:]
cache = argv[argv.index("--cache-dir") + 1]
algos = os.path.join(cache, "q4_lt_algos_sm121.bin")
with open(os.environ["LOG"], "a") as log:
    log.write(json.dumps({"argv": argv, "env": {k: v for k, v in os.environ.items() if k.startswith("Q4_")},
                          "algos_writable": os.access(algos, os.W_OK)}) + "\\n")
def stop(*_):
    with open(os.environ["LOG"], "a") as log:
        log.write("q4_engine TERM\\n")
    sys.exit(0)
signal.signal(signal.SIGTERM, signal.SIG_IGN if os.environ.get("ENGINE_IGNORES_TERM") else stop)
mode = os.environ.get("ENGINE_MODE", "serve")
if mode == "exit":
    sys.exit(7)
if mode == "serve":
    sock = argv[argv.index("--ipc-sock") + 1]
    os.chdir(os.path.dirname(sock))
    server = socket.socket(socket.AF_UNIX)
    server.bind(os.path.basename(sock))
    server.listen()
time.sleep(float(os.environ.get("ENGINE_SECONDS", "30")))
sys.exit(5)
"""
FAKE_HTTP = """#!/bin/bash
trap 'echo "q4_http TERM" >> "$LOG"; kill $(jobs -p) 2>/dev/null; exit 0' TERM
echo "q4_http $*" >> "$LOG"
sleep "${HTTP_SECONDS:-0.3}" &
wait
exit "${HTTP_EXIT:-3}"
"""
SETTINGS = """export Q4_ATTN_SPLIT_PV=1
export Q4_PCTREE=1
export Q4_W11_WEIGHTS=/release/models/mix12.bin
"""

Run = Callable[..., tuple[subprocess.CompletedProcess[str], list[str], Path]]


def _fake(path: Path, body: str) -> None:
    path.write_text(body)
    path.chmod(0o755)


@pytest.fixture
def launch(tmp_path: Path) -> Run:
    bin_dir, model, cal, tmp = (tmp_path / n for n in ("bin", "model", "cal", "tmp"))
    for d in (bin_dir, model, cal):
        d.mkdir()
    _fake(bin_dir / "taskset", FAKE_TASKSET)
    _fake(bin_dir / "q4_engine", f"#!{sys.executable}\n{FAKE_ENGINE}")
    _fake(bin_dir / "q4_http", FAKE_HTTP)
    (tmp_path / "unified_decode.env").write_text(SETTINGS)
    algos = cal / "q4_lt_algos_sm121.bin"
    algos.write_bytes(b"plan")
    algos.chmod(0o444)
    script = WRAPPER.read_text()
    for old, new in (
        ("/opt/aldrise/bin", bin_dir),
        ("/opt/aldrise/unified_decode.env", tmp_path / "unified_decode.env"),
        ("/models/target", model),
        ("/models/sidecars", cal),
    ):
        assert old in script
        script = script.replace(old, str(new))
    wrapper = tmp_path / "aldrise-serve"
    _fake(wrapper, script)
    log = tmp_path / "log"

    def run(env: dict[str, str] | None = None):
        log.write_text("")
        done = subprocess.run(
            ["bash", str(wrapper), *ARGS],
            env={
                "PATH": f"{bin_dir}:{os.environ['PATH']}",
                "LOG": str(log),
                "TMPDIR": str(tmp),
                **(env or {}),
            },
            capture_output=True,
            text=True,
            check=False,
            timeout=60,
        )
        return done, log.read_text().splitlines(), tmp

    return run


def _engine(lines: list[str]) -> dict[str, object]:
    return json.loads(next(line for line in lines if line.startswith("{")))


def test_the_engine_starts_with_the_creator_settings_then_the_server(launch) -> None:
    done, lines, tmp = launch({"Q4_PCTREE": "0"})
    engine = _engine(lines)
    argv = engine["argv"]
    assert isinstance(argv, list)
    sock = argv[argv.index("--ipc-sock") + 1]
    cache = argv[argv.index("--cache-dir") + 1]
    assert Path(cache).parent == tmp
    assert sock == f"{cache}/engine.sock"
    assert engine["algos_writable"] is True
    for flag, value in (
        ("--max-ctx", "1048576"),
        ("--max-batch", "8"),
        ("--kv-dtype", "fp8"),
        ("--moe-decode-topk", "12"),
    ):
        assert argv[argv.index(flag) + 1] == value
    assert "--moe-decode-thinking-only" in argv
    assert argv[argv.index("--moe-qtip-w13") + 1].endswith(
        "/cal/q4_qtip_w13_osaq295_tp1.bin"
    )
    env = engine["env"]
    assert isinstance(env, dict)
    assert env["Q4_RC20_FP8_QSA"] == "0"
    assert env["Q4_W82_FUSED_SHORTLIST"] == "1"
    assert env["Q4_ATTN_SPLIT_PV"] == "1"
    assert env["Q4_W11_WEIGHTS"].endswith("/cal/models/mix12.bin")
    assert env["Q4_PCTREE"] == "0"  # the caller's Q4_* wins over the settings file
    http = next(line for line in lines if line.startswith("q4_http ")).split()[1:]
    assert http[http.index("--ipc-sock") + 1] == sock
    assert http[http.index("--tokenizer") + 1].endswith("/model")
    assert http[http.index("--host") + 1 :][:3] == ["0.0.0.0", "--port", "8017"]
    assert lines.count("taskset -c 5-9,15-19") == 2
    # The server's exit ends the engine and the wrapper, with the server's status, and removes the run directory.
    assert done.returncode == 3, done.stderr
    assert "q4_engine TERM" in lines
    assert list(tmp.iterdir()) == []


def test_an_engine_that_exits_while_loading_ends_the_wrapper(launch) -> None:
    done, lines, _ = launch({"ENGINE_MODE": "exit"})
    assert done.returncode != 0
    assert not any(line.startswith("q4_http ") for line in lines)


def test_the_wait_for_the_engine_socket_is_bounded(launch) -> None:
    done, lines, tmp = launch({"ENGINE_MODE": "hang", "WAIT_TIMEOUT": "1"})
    assert done.returncode != 0
    assert not any(line.startswith("q4_http ") for line in lines)
    assert "q4_engine TERM" in lines
    assert list(tmp.iterdir()) == []


def test_an_engine_exit_after_start_ends_the_server(launch) -> None:
    done, lines, _ = launch({"ENGINE_SECONDS": "2", "HTTP_SECONDS": "30"})
    assert done.returncode == 5, done.stderr
    assert "q4_http TERM" in lines


def test_an_engine_that_ignores_term_is_killed(launch) -> None:
    done, _, tmp = launch(
        {"ENGINE_IGNORES_TERM": "1", "ENGINE_SECONDS": "120", "STOP_GRACE": "1"}
    )
    assert done.returncode == 3, done.stderr
    assert list(tmp.iterdir()) == []

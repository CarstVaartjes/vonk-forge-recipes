"""The Italian Job's ALDRISE wrapper (``aldrise-serve``), run with a fake ``taskset``, ``q4_engine`` and ``python3``.

The wrapper starts the engine with the kit's flags and settings (``unified_decode.env`` with ``/release/`` pointed at the
sidecars, then the launcher's overrides, the caller's ``Q4_*`` last), waits for its socket in a run directory under
``$TMPDIR``, then serves ``server_ipc.py`` with vision preloaded; either process exiting ends the other and the wrapper.
The image build's ``patch-image-sources.py`` removes the server's local-file image sources.
"""

import json
import os
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

import pytest
from repo_root import ROOT

ADAPTER = ROOT / "adapters/qwen/blackwellboy-italian-job-aldrise-single"
ARGS = [
    "--served-model-name",
    "qwen4-35b-a3b",
    "--host",
    "0.0.0.0",
    "--port",
    "8014",
    "--max-ctx",
    "1048576",
    "--max-batch",
    "8",
]
FAKE_TASKSET = """#!/bin/bash
shift 2
exec "$@"
"""
# Logs its argv and Q4_* environment as one JSON line and binds its socket (relative to its directory, so a long test path
# stays under the socket path limit). ENGINE_MODE=exit exits before binding; ENGINE_MODE=exit-after-server exits once the
# server has logged its start; otherwise it serves until stopped.
FAKE_ENGINE = """import json, os, signal, socket, sys, time
argv = sys.argv[1:]
with open(os.environ["LOG"], "a") as log:
    log.write(json.dumps({"engine": argv, "env": {k: v for k, v in os.environ.items() if k.startswith("Q4_")}}) + "\\n")
def stop(*_):
    with open(os.environ["LOG"], "a") as log:
        log.write("engine TERM\\n")
    sys.exit(0)
signal.signal(signal.SIGTERM, stop)
if os.environ.get("ENGINE_MODE") == "exit":
    sys.exit(7)
sock = argv[argv.index("--ipc-sock") + 1]
os.chdir(os.path.dirname(sock))
server = socket.socket(socket.AF_UNIX)
server.bind(os.path.basename(sock))
server.listen()
if os.environ.get("ENGINE_MODE") == "exit-after-server":
    while not any(line.startswith("server ") for line in open(os.environ["LOG"])):
        time.sleep(0.02)
    sys.exit(5)
signal.pause()
"""
FAKE_SERVER = """#!/bin/bash
trap 'echo "server TERM" >> "$LOG"; kill $(jobs -p) 2>/dev/null; exit 0' TERM
sock=""; prev=""
for a in "$@"; do [ "$prev" = --ipc-sock ] && sock="$a"; prev="$a"; done
[ -S "$sock" ] && up=1 || up=0
echo "server socket=$up vision=${Q4_REQUIRE_VISION_GPU:-}/${Q4_PRELOAD_VISION:-} $*" >> "$LOG"
sleep "${HTTP_SECONDS:-0.3}" &
wait
exit "${HTTP_EXIT:-3}"
"""
SETTINGS = """export Q4_DISAGG_MIN_M=128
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
    _fake(bin_dir / "python3", FAKE_SERVER)
    (tmp_path / "unified_decode.env").write_text(SETTINGS)
    (cal / "q4_lt_algos_sm121.bin").write_bytes(b"plan")
    script = (ADAPTER / "aldrise-serve").read_text()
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


def test_the_engine_starts_with_the_kit_settings_then_the_vision_server(
    launch,
) -> None:
    done, lines, tmp = launch({"Q4_PCTREE": "0"})
    engine = json.loads(lines[0])
    argv, env = engine["engine"], engine["env"]
    for flag, value in (
        ("--max-ctx", "1048576"),
        ("--max-batch", "8"),
        ("--kv-dtype", "fp8"),
        ("--dense-qtip-keep-out", "4"),
    ):
        assert argv[argv.index(flag) + 1] == value
    assert argv[argv.index("--dense-qtip") + 1].endswith(
        "/model/assets/q4_dense_qtip_swiftsb_tp1.bin"
    )
    assert argv[argv.index("--moe-qtip-w13") + 1].endswith(
        "/cal/q4_qtip_w13_w21_osaq10_tp1.bin"
    )
    # The launcher's override wins over the settings file.
    assert env["Q4_DISAGG_MIN_M"] == "64"
    assert env["Q4_ARCHIVE_MAX_MB"] == "2048"
    assert env["Q4_W11_WEIGHTS"].endswith("/cal/models/mix12.bin")
    assert env["Q4_PCTREE"] == "0"  # the caller's Q4_* wins over both
    assert "Q4_REQUIRE_VISION_GPU" not in env
    server = next(line for line in lines if line.startswith("server "))
    # The server starts only once the engine's socket exists, with vision required on the GPU.
    assert server.startswith(
        "server socket=1 vision=1/1 -Bu /opt/aldrise/server/server_ipc.py"
    )
    assert "--preload-vision" in server.split()
    # The server's exit ends the engine and the wrapper, with the server's status, and removes the run directory.
    assert done.returncode == 3, done.stderr
    assert "engine TERM" in lines
    assert list(tmp.iterdir()) == []


def test_an_engine_that_exits_while_loading_ends_the_wrapper(launch) -> None:
    done, lines, _ = launch({"ENGINE_MODE": "exit"})
    assert done.returncode != 0
    assert not any(line.startswith("server ") for line in lines)


def test_an_engine_exit_after_start_ends_the_server(launch) -> None:
    done, lines, _ = launch({"ENGINE_MODE": "exit-after-server", "HTTP_SECONDS": "30"})
    assert done.returncode == 5, done.stderr
    assert "server TERM" in lines


LOADER = """    def _decode_image_bytes(src: str) -> bytes:
        s = src.strip()
        if s.startswith("file://"):
            with open(s[7:], "rb") as f:
                return f.read()
        if s.startswith("http://") or s.startswith("https://"):
            return fetch(s)
        if os.path.isfile(s):
            with open(s, "rb") as f:
                return f.read()
        return base64.b64decode(s)
"""


def test_the_image_patch_removes_local_file_sources_and_fails_on_moved_source(
    tmp_path: Path,
) -> None:
    server = tmp_path / "server_ipc.py"
    server.write_text(LOADER)
    patch = [sys.executable, str(ADAPTER / "patch-image-sources.py"), str(server)]
    subprocess.run(patch, check=True)
    patched = server.read_text()
    assert "open(" not in patched
    assert "fetch(s)" in patched
    assert "b64decode(s)" in patched
    assert subprocess.run(patch, capture_output=True, check=False).returncode != 0

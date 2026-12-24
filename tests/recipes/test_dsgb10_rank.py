"""The shared per-rank launcher ``dsgb10-rank`` on rank 0 with a vision encoder, run alone with fake programs.

The encoder is started first and the engine only once the encoder has answered its ping frame, which it does after its
warm-up: a CUDA context created after the engine has taken the unified memory fails.
"""

import os
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

import pytest
from repo_root import ROOT
from test_dsgb10_launcher import (
    FAKE_ENGINE,
    FAKE_EVICT,
    FAKE_FRONT,
    _fake,
    _free_port,
    _line,
    _moved,
)

# Like the kit's encoder: it listens at once and answers a ping frame only once it is warm. It logs its arguments and the
# malloc settings it was started with.
FAKE_VISION = """import json, os, signal, socketserver, struct, sys, threading, time
signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
def log(line):
    with open(os.environ["LOG"], "a") as out:
        out.write(line + "\\n")
malloc = sorted(f"{k}={v}" for k, v in os.environ.items() if k.startswith("MALLOC_"))
log(" ".join(["vision_encoder", *sys.argv[1:], *malloc]))
if os.environ.get("VISION_FAILS"):
    sys.exit(3)
class Handler(socketserver.StreamRequestHandler):
    def handle(self):
        while size := self.rfile.read(4):
            assert json.loads(self.rfile.read(struct.unpack("<I", size)[0])) == {"ping": True}
            reply = b'{"ok":true}'
            self.wfile.write(struct.pack("<I", len(reply)) + reply + struct.pack("<Q", 0))
class Server(socketserver.ThreadingTCPServer):
    allow_reuse_address = daemon_threads = True
port = int(sys.argv[sys.argv.index("--port") + 1])
server = Server(("127.0.0.1", port), Handler)
time.sleep(0.5)
log("vision_warm")
threading.Thread(target=server.serve_forever, daemon=True).start()
if os.environ.get("VISION_EXITS_AFTER_FRONT"):  # exit once the front end runs (its TERM trap is set)
    for _ in range(600):
        if any(line.startswith("dsfront") for line in open(os.environ["LOG"])):
            sys.exit(3)
        time.sleep(0.05)
time.sleep(60)
"""


@pytest.fixture
def rank_0(tmp_path: Path) -> Callable[..., tuple[int, list[str]]]:
    src = tmp_path / "src"
    script = src / "engine/server/service.sh"
    rank_text = (ROOT / "adapters/_shared/dsgb10-rank").read_text()
    _fake(script, _moved(rank_text, {"/models/target": tmp_path / "ckpt"}))
    _fake(src / "engine/build/server/dsgb10_rank", FAKE_ENGINE)
    _fake(src / "frontend/target/release/dsfront", FAKE_FRONT)
    _fake(src / "engine/server/tools/evict_cache.py", FAKE_EVICT)
    _fake(src / "tools/vision/vision_encoder.py", FAKE_VISION)
    _fake(tmp_path / "bin/python3", f'#!/bin/sh\nexec "{sys.executable}" "$@"\n')
    fleet = tmp_path / "cache/fleet.conf"
    fleet.parent.mkdir()
    fleet.write_text("RANK0_WEIGHTS=w\nRANK0_HASHMAP=h\nRANK0_ENGRAM=e\n")
    log = tmp_path / "log"

    def run(**env: str) -> tuple[int, list[str]]:
        log.write_text("")
        done = subprocess.run(
            ["bash", str(script), "start"],
            env={
                "PATH": f"{tmp_path / 'bin'}:{os.environ['PATH']}",
                "LOG": str(log),
                "VONK_RANK": "0",
                "FLEET": str(fleet),
                "DSGB10_ENGINE_ARGS": "--slots 16",
                "DSGB10_ADDR": "127.0.0.1",
                "DSGB10_PORT": "8888",
                "VISION": "1",
                "VISION_PORT": str(_free_port()),
                "VISION_MAX_IMAGES": "50",
                "VISION_MAX_ROWS": "55000",
                "VISION_CACHE_MB": "1024",
                "VISION_IDLE_UNLOAD_S": "0",
                **env,
            },
            capture_output=True,
            text=True,
            check=False,
            timeout=50,
        )
        return done.returncode, log.read_text().splitlines()

    return run


def test_the_engine_starts_only_once_the_vision_encoder_is_warm(rank_0) -> None:
    code, log = rank_0()
    assert code == 1
    started = [line.split()[0] for line in log if not line.endswith("got TERM")]
    assert started == [
        "evict_cache",
        "vision_encoder",
        "vision_warm",
        "dsgb10_rank",
        "dsfront",
    ]


def test_an_encoder_that_exits_before_it_is_warm_ends_the_rank(rank_0) -> None:
    code, log = rank_0(VISION_FAILS="1")
    assert code == 1
    assert not any(line.startswith(("dsgb10_rank", "dsfront")) for line in log)


def test_sessions_in_memory_only_write_nothing_to_disk(rank_0) -> None:
    _, log = rank_0(DSGB10_SESSION_DISK="0")
    engine = _line(log, "dsgb10_rank")
    assert "--disk-gib 0 --keep-gib 0" in engine
    assert "--disk-tag" not in engine
    assert "--table-file" not in _line(log, "dsfront")

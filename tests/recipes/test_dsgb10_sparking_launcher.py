"""tu95's sparking launcher chain, run with fake binaries through the creator's real serve-tp4-ring-cu135.sh.

``dsgb10-launch`` prepares this rank's files, writes the fleet file, passes the start gate and execs the creator's script,
whose last step is ``dsgb10-rank``. The arguments and environment are read from the recipe itself; the fakes and helpers are
the other dsgb10 launcher tests'.
"""

import os
import shutil
import sys
from pathlib import Path

import pytest
from documents import recipe
from repo_root import ROOT
from test_dsgb10_launcher import (
    ADDRS,
    FAKE_CONVERT,
    FAKE_ENGINE,
    FAKE_EVICT,
    FAKE_FRONT,
    FAKE_GATE,
    FAKE_HASHMAP,
    FAKE_HOSTNAME,
    FAKE_PACK,
    Launch,
    _fake,
    _line,
    _moved,
    _placement,
)

ADAPTER = ROOT / "adapters/deepseek/tu95-sparking-four"
SLUG = "deepseek-v4-1-flash-1214-tu95-sparking-four"
SCRIPT = "engine/server/serve-tp4-ring-cu135.sh"
COMPAT = "--setenv LD_LIBRARY_PATH=/usr/local/cuda/compat"

# Like the kit's encoder: with VISION_PRELOAD=1 it opens its port only once its weights are loaded, and it knows no ping,
# so it refuses that frame as a request without images.
FAKE_VISION = """import json, os, signal, socketserver, struct, sys, time
signal.signal(signal.SIGTERM, lambda *_: os._exit(0))
def log(line):
    with open(os.environ["LOG"], "a") as out:
        out.write(line + "\\n")
log(" ".join(["vision_encoder", *sys.argv[1:]]))
if os.environ.get("VISION_PRELOAD", "0") == "1":
    time.sleep(0.5)
    log("vision_loaded")
class Handler(socketserver.StreamRequestHandler):
    def handle(self):
        while size := self.rfile.read(4):
            assert "images" not in json.loads(self.rfile.read(struct.unpack("<I", size)[0]))
            reply = json.dumps({"ok": False, "error": "cannot read or decode image"}).encode()
            self.wfile.write(struct.pack("<I", len(reply)) + reply + struct.pack("<Q", 0))
class Server(socketserver.ThreadingTCPServer):
    allow_reuse_address = daemon_threads = True
Server(("127.0.0.1", int(sys.argv[sys.argv.index("--port") + 1])), Handler).serve_forever()
"""


def _recipe_argv_and_env() -> tuple[list[str], dict[str, str]]:
    """The entrypoint's arguments and environment the recipe declares."""
    resolved = recipe(SLUG)
    settings = resolved.settings.model_dump()
    argv: list[str] = []
    for argument in resolved.runtime.arguments:
        value = (
            argument.value
            if argument.setting is None
            else settings[argument.setting]["value"]
        )
        argv += [f"--{argument.name}", str(value)]
    return argv, {item.name: str(item.value) for item in resolved.runtime.environment}


@pytest.fixture
def launch(tmp_path: Path) -> Launch:
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    (ckpt / "config.json").write_text("{}")
    (ckpt / "tokenizer.json").write_text("{}")
    src = tmp_path / "sparking"
    (src / "tools/stack4").mkdir(parents=True)
    (src / "tools/stack4/cfmlp_1214_w58_b15.bin").write_text("gate")
    (src / SCRIPT).parent.mkdir(parents=True)
    shutil.copy2(ADAPTER / SCRIPT, src / SCRIPT)
    (src / SCRIPT).chmod(0o755)
    _fake(src / "engine/build/weights/dsw_convert", FAKE_CONVERT)
    _fake(src / "engine/build/engram/engram_pack", FAKE_PACK)
    _fake(src / "engine/build/server/dsgb10_rank", FAKE_ENGINE)
    _fake(src / "frontend/target/release/dsfront", FAKE_FRONT)
    _fake(src / "engine/engram/py/make_hashmap_stdlib.py", FAKE_HASHMAP)
    _fake(src / "engine/server/tools/evict_cache.py", FAKE_EVICT)
    _fake(src / "tools/vision/vision_encoder.py", FAKE_VISION)
    gate = tmp_path / "start_gate.py"
    _fake(gate, FAKE_GATE)
    rank_text = (ROOT / "adapters/_shared/dsgb10-rank").read_text()
    # The image's one change to the shared per-rank step (Dockerfile): this encoder's option is --cache-mib.
    moves: dict[str, Path | str] = {
        "/models/target": ckpt,
        "--cache-mb ": "--cache-mib ",
    }
    _fake(src / "engine/server/service.sh", _moved(rank_text, moves))
    driver = tmp_path / "driver"
    launcher = tmp_path / "dsgb10-launch"
    launcher.write_text(
        _moved(
            (ADAPTER / "dsgb10-launch").read_text(),
            {
                "/models/target": ckpt,
                "/opt/vonk/bin/start_gate.py": gate,
                "/opt/sparking": src,
                "/proc/driver/nvidia/version": driver,
                "SYSFS=/sys": f"SYSFS={tmp_path / 'sys'}",
            },
        )
    )
    bin_dir = tmp_path / "bin"
    _fake(bin_dir / "hostname", FAKE_HOSTNAME)
    _fake(bin_dir / "python3", f'#!/bin/sh\nexec "{sys.executable}" "$@"\n')
    log = tmp_path / "log"

    def command(rank: int, choices: dict[str, str] | None, env: dict[str, str] | None):
        assert not choices, "the recipe has no options"
        log.write_text("")
        version = (env or {}).get("DRIVER", "580.95.05")
        driver.write_text(
            f"NVRM version: NVIDIA UNIX Open Kernel Module for aarch64  {version}  Release Build\n"
            "GCC version:  gcc version 13.3.0 (Ubuntu 13.3.0-6ubuntu2)\n"
        )
        argv, recipe_env = _recipe_argv_and_env()
        return ["bash", str(launcher), *argv], {
            "PATH": f"{bin_dir}:{os.environ['PATH']}",
            "HOME": str(tmp_path),
            "LOG": str(log),
            "XDG_CACHE_HOME": str(tmp_path / "cache"),
            **recipe_env,
            **_placement(rank),
            **(env or {}),
        }

    return Launch(command, ckpt, src, tmp_path / "cache/dsgb10/ds41f-1214", log, driver)


def _last(words: list[str], option: str) -> str:
    """The value of an option's last occurrence, the one the engine takes."""
    return words[len(words) - words[::-1].index(option)]


def test_rank_0_prepares_then_runs_the_creators_launch(launch) -> None:
    done, log = launch(0)
    assert done.returncode == 1, done.stderr
    staging = f"{launch.cache}/r0.partial"
    assert [line.split()[0] for line in log[:3]] == [
        "dsw_convert",
        "engram_pack",
        "make_hashmap_stdlib",
    ]
    assert f"--rank 0 --out {staging}/weights/rank0.dsw" in log[0]
    settings = recipe(SLUG).settings.model_dump()
    engine = _line(log, "dsgb10_rank")
    words = engine.split()
    assert _last(words, "--fleet") == f"{launch.cache}/fleet.conf"
    assert _last(words, "--max-ctx") == str(settings["context_tokens"]["value"])
    slots = str(settings["concurrency"]["value"])
    assert _last(words, "--slots") == _last(words, "--big-slots") == slots
    assert COMPAT in engine, (
        "a 580 driver runs on the image's CUDA compatibility library"
    )
    assert "DSGB10_RING_DIRECT=0" in words, "the ring relays through the CPU"
    assert f"DSGB10_CF_MLP={launch.pico}/tools/stack4/cfmlp_1214_w58_b15.bin" in words
    front = _line(log, "dsfront").split()
    assert [w for i, w in enumerate(front) if front[i - 1] == "--listen"] == [
        "127.0.0.1:8888",
        "10.0.0.5:8888",
        "192.168.100.11:8888",
    ]
    argv, _ = _recipe_argv_and_env()
    assert _last(front, "--model-name") == _last(argv, "--model-name")
    assert _last(front, "--tokenizer") == f"{launch.ckpt}/tokenizer.json"
    vision = _line(log, "vision_encoder").split()
    assert _last(front, "--vision-addr") == f"127.0.0.1:{_last(vision, '--port')}"
    assert "--cache-mib" in vision
    order = [line.split()[0] for line in log]
    assert order.index("vision_loaded") < order.index("dsgb10_rank"), (
        "the engine takes the memory only once the encoder is loaded"
    )

    _, log = launch(0)
    assert not any(line.startswith("dsw_convert") for line in log), (
        "a complete pack is reused"
    )


def test_a_worker_runs_only_its_engine_and_a_new_driver_needs_no_compatibility_library(
    launch,
) -> None:
    done, log = launch(2, env={"DRIVER": "620.12"})
    assert done.returncode == 0, done.stderr
    assert COMPAT not in _line(log, "dsgb10_rank")
    assert not any(line.startswith(("dsfront", "vision_encoder")) for line in log)
    fleet = dict(
        line.split("=", 1)
        for line in (launch.cache / "fleet.conf").read_text().splitlines()
    )
    assert fleet["RANK2_WEIGHTS"] == f"{launch.cache}/r2/weights/rank2.dsw"
    assert fleet["NEXT_DEV0"] == fleet["PREV_DEV1"] == "roceP2p1s0f1"
    assert fleet["RANK1_NEXT_IP0"] == ADDRS[1]

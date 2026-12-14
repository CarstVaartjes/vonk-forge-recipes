"""MiaAI-Lab's 1214 dsgb10 launcher chain, run with fake binaries through the creator's real scripts/common.sh and config.sh.

``dsgb10-launch`` prepares this rank's files once from the read-only checkpoint, writes the fleet file from the platform
placement, passes the start gate, then lets the creator's ``load_config`` and ``build_service_env`` compose the engine's and
the front end's arguments and execs the service step, ``dsgb10-rank``: ranks 1-3 exec their engine, rank 0 runs its engine,
the vision encoder and dsfront and ends all three when any exits. The arguments, environment and option choices are read from
the recipe itself. The fakes and helpers are the Pico launcher test's.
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
    FAKE_PACK,
    Launch,
    _fake,
    _line,
    _moved,
    _placement,
)

ADAPTER = ROOT / "adapters/deepseek/mia-1214-dsgb10-four"
SLUG = "deepseek-v4-1-flash-1214-mia-dsgb10-four"
FAKE_VISION = """import os, signal, sys, time
signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
with open(os.environ["LOG"], "a") as log:
    log.write("vision_encoder " + " ".join(sys.argv[1:]) + "\\n")
if os.environ.get("VISION_EXITS_AFTER_FRONT"):  # exit once the front end runs (its TERM trap is set)
    for _ in range(600):
        if any(line.startswith("dsfront") for line in open(os.environ["LOG"])):
            sys.exit(3)
        time.sleep(0.05)
time.sleep(60)
"""
# The front end starts once the engine and the vision encoder have (a fixed log order).
FAKE_FRONT_AFTER_VISION = FAKE_FRONT.replace(
    "grep -q '^dsgb10_rank' \"$LOG\" && break",
    "grep -q '^dsgb10_rank' \"$LOG\" && grep -q '^vision_encoder' \"$LOG\" && break",
)
assert FAKE_FRONT_AFTER_VISION != FAKE_FRONT
# `ip -o` lines: a LAN address, the fabric address, docker's bridge and a public address (the creator keeps private ones only).
FAKE_IP = """#!/bin/sh
echo "2: eth0    inet 10.0.0.5/24 brd 10.0.0.255 scope global eth0"
echo "3: roce0    inet 192.168.100.11/24 brd 192.168.100.255 scope global roce0"
echo "4: docker0    inet 172.17.0.1/16 brd 172.17.255.255 scope global docker0"
echo "5: wan0    inet 8.8.8.8/24 scope global wan0"
"""


def _recipe_argv_and_env(choices: dict[str, str]) -> tuple[list[str], dict[str, str]]:
    """The entrypoint's arguments and environment the recipe declares, with the named option choices applied."""
    resolved = recipe(SLUG).with_option_choices(choices)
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
    mia = tmp_path / "mia"
    src = mia / "ds41f-4xgx10-switchless"
    (mia / "scripts").mkdir(parents=True)
    for script in ("common.sh", "config.sh"):
        shutil.copy2(ADAPTER / "scripts" / script, mia / "scripts" / script)
    (src / "tools/stack4").mkdir(parents=True)
    (src / "tools/stack4/cfmlp_cml.bin").write_text("gate")
    _fake(src / "engine/build/weights/dsw_convert", FAKE_CONVERT)
    _fake(src / "engine/build/engram/engram_pack", FAKE_PACK)
    _fake(src / "engine/build/server/dsgb10_rank", FAKE_ENGINE)
    _fake(src / "frontend/target/release/dsfront", FAKE_FRONT_AFTER_VISION)
    _fake(src / "engine/engram/py/make_hashmap_stdlib.py", FAKE_HASHMAP)
    _fake(src / "engine/server/tools/evict_cache.py", FAKE_EVICT)
    _fake(src / "tools/vision/vision_encoder.py", FAKE_VISION)
    gate = tmp_path / "start_gate.py"
    _fake(gate, FAKE_GATE)
    mount: dict[str, Path | str] = {"/models/target": ckpt}
    rank_text = (ADAPTER / "dsgb10-rank").read_text()
    _fake(src / "engine/server/service.sh", _moved(rank_text, mount))
    # A fake sysfs naming the device of tmp_path (the cache's) as a partition of an NVMe namespace.
    sysfs = tmp_path / "sys"
    device = tmp_path.stat().st_dev
    disk = sysfs / "devices/nvme/nvme0/nvme0n1"
    (disk / "nvme0n1p2").mkdir(parents=True)
    (disk / "device").mkdir()
    (sysfs / "dev/block").mkdir(parents=True)
    (sysfs / f"dev/block/{os.major(device)}:{os.minor(device)}").symlink_to(
        disk / "nvme0n1p2"
    )
    launcher = tmp_path / "dsgb10-launch"
    launcher.write_text(
        _moved(
            (ADAPTER / "dsgb10-launch").read_text(),
            {
                **mount,
                "/opt/vonk/bin/start_gate.py": gate,
                "/opt/mia": mia,
                "SYSFS=/sys": f"SYSFS={sysfs}",
            },
        )
    )
    bin_dir = tmp_path / "bin"
    _fake(bin_dir / "ip", FAKE_IP)
    _fake(bin_dir / "python3", f'#!/bin/sh\nexec "{sys.executable}" "$@"\n')
    log = tmp_path / "log"

    def command(rank: int, choices: dict[str, str] | None, env: dict[str, str] | None):
        log.write_text("")
        argv, recipe_env = _recipe_argv_and_env(choices or {})
        return ["bash", str(launcher), *argv], {
            "PATH": f"{bin_dir}:{os.environ['PATH']}",
            "HOME": str(tmp_path),
            "LOG": str(log),
            "XDG_CACHE_HOME": str(tmp_path / "cache"),
            **recipe_env,
            **_placement(rank),
            **(env or {}),
        }

    return Launch(command, ckpt, mia, tmp_path / "cache/dsgb10/ds41f-1214", log, disk)


def test_rank_0_prepares_once_then_runs_engine_vision_encoder_and_front_end(
    launch,
) -> None:
    done, log = launch(0)
    assert done.returncode == 1, done.stderr
    staging = f"{launch.cache}/r0.partial"
    assert log[:3] == [
        f"dsw_convert --ckpt {launch.ckpt} --rank 0 --out {staging}/weights/rank0.dsw",
        f"engram_pack {launch.ckpt} {staging}/engram 0",
        f"make_hashmap_stdlib {launch.ckpt} {staging}/engram/engram_hashmap.bin",
    ]
    assert [line.split() for line in log if line.startswith("start_gate wait")] == [
        ["start_gate", "wait", "29501", *ADDRS]
    ]
    engine = _line(log, "dsgb10_rank")
    assert engine.startswith(
        f"dsgb10_rank --rank 0 --fleet {launch.cache}/fleet.conf --mode serve"
    ), (
        "the fleet file stays where it was written (its paths hold the creator's WEIGHTS_SUBDIR)"
    )
    src = launch.pico / "ds41f-4xgx10-switchless"
    for flags in (
        "--max-ctx 1048576 --slots 16 --big-slots 16",
        f"--setenv DSGB10_CF_MLP={src}/tools/stack4/cfmlp_cml.bin",
        "--setenv DSGB10_RING_DIRECT=2 --setenv DSGB10_RING_RSBAL=1",
    ):
        assert flags in engine
    assert "DSGB10_OEA" not in engine
    assert _line(log, "vision_encoder").split() == [
        "vision_encoder",
        "--model",
        str(launch.ckpt),
        *("--host", "127.0.0.1", "--port", "18950", "--max-images", "50"),
        *("--max-rows", "55000"),
    ]
    words = _line(log, "dsfront").split()
    assert [w for i, w in enumerate(words) if words[i - 1] == "--listen"] == [
        "127.0.0.1:8888",
        "10.0.0.5:8888",
        "192.168.100.11:8888",
    ]
    assert "--api-key-file" not in words
    for flag in (
        f"--tokenizer {launch.ckpt}/tokenizer.json",
        "--encoding 1214",
        "--model-name DeepSeek-V4.1-Flash-1214",
        "--vision-addr 127.0.0.1:18950",
    ):
        assert flag in " ".join(words)

    done, log = launch(0)
    assert not any(line.startswith("dsw_convert") for line in log), (
        "a complete pack is reused"
    )


def test_a_worker_runs_only_its_own_engine(launch) -> None:
    done, log = launch(2)
    assert done.returncode == 0, done.stderr
    assert "--rank 2 --out" in _line(log, "dsw_convert")
    fleet = dict(
        line.split("=", 1)
        for line in (launch.cache / "fleet.conf").read_text().splitlines()
    )
    assert fleet["RANK2_WEIGHTS"] == f"{launch.cache}/r2/weights/rank2.dsw"
    assert fleet["NEXT_DEV0"] == "roceP2p1s0f1"
    assert fleet["RANK1_NEXT_IP0"] == ADDRS[1]
    assert _line(log, "dsgb10_rank").startswith(
        f"dsgb10_rank --rank 2 --fleet {launch.cache}/fleet.conf --mode serve"
    )
    assert not any(line.startswith(("dsfront", "vision_encoder")) for line in log)


def test_the_oea_option_reaches_the_engine(launch) -> None:
    done, log = launch(1, {"oea": "on"})
    assert done.returncode == 0, done.stderr
    assert "--setenv DSGB10_OEA=4,12,9" in _line(log, "dsgb10_rank")


def test_a_vision_encoder_that_exits_ends_the_rank(launch) -> None:
    done, log = launch(0, env={"VISION_EXITS_AFTER_FRONT": "1", "FRONT_SECONDS": "30"})
    assert done.returncode == 1, done.stderr
    assert "dsgb10_rank got TERM" in log
    assert "dsfront got TERM" in log

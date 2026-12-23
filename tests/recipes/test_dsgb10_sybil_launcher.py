"""Sybil Solutions' four-Spark Pico launcher, run with fake binaries and a fake creator entrypoint.

``dsgb10-launch`` prepares this rank's files once from the read-only checkpoint, writes the fleet file from the platform
placement, passes the start gate and hands the creator's ``/opt/pico/entrypoint.sh`` its PICO_* settings: ranks 1-3 exec its
``rank`` step; rank 0 runs ``rank`` and ``front`` side by side (the front end also on the host's addresses) and ends both
when either exits. The arguments and environment are read from the recipe itself. The fakes and helpers are the Pico
launcher test's.
"""

import os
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

ADAPTER = ROOT / "adapters/deepseek/sybil-solutions-pico-four"
SLUG = "deepseek-v4-1-flash-1214-sybil-solutions-dsgb10-four"
CHECKPOINT_MOUNT = "/models/target"
SETTINGS = (
    "PICO_RANK",
    "PICO_FLEET",
    "PICO_TOKENIZER",
    "PICO_MODEL_NAME",
    "PICO_MAX_CTX",
    "PICO_SLOTS",
    "PICO_LISTEN",
    "PICO_TRACK",
)
# The creator's entrypoint, faked: it logs its step, its arguments and the settings it reads, then runs the fake engine
# (`rank`) or front end (`front`).
LOGGED = "".join(f" {name}=${name}" for name in SETTINGS)
FAKE_ENTRYPOINT = f"""#!/bin/bash
step=$1; shift
echo "entrypoint $step $* |{LOGGED}" >> "$LOG"
case "$step" in
  rank) exec "$(dirname "$0")/bin/dsgb10_rank" --rank "$PICO_RANK" ;;
  front) exec "$(dirname "$0")/bin/dsfront" --listen "$PICO_LISTEN" "$@" ;;
esac
exit 2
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


def _entrypoint(log: list[str], step: str) -> tuple[list[str], dict[str, str]]:
    """One logged entrypoint call: its arguments and the settings it read."""
    words, settings = _line(log, f"entrypoint {step}").split(" |")
    return words.split()[2:], dict(item.split("=", 1) for item in settings.split())


@pytest.fixture
def launch(tmp_path: Path) -> Launch:
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    (ckpt / "config.json").write_text("{}")
    pico = tmp_path / "pico"
    _fake(pico / "entrypoint.sh", FAKE_ENTRYPOINT)
    _fake(pico / "bin/dsw_convert", FAKE_CONVERT)
    _fake(pico / "bin/engram_pack", FAKE_PACK)
    _fake(pico / "bin/dsgb10_rank", FAKE_ENGINE)
    _fake(pico / "bin/dsfront", FAKE_FRONT)
    _fake(pico / "tools/evict_cache.py", FAKE_EVICT)
    hashmap = tmp_path / "make_hashmap_stdlib.py"
    _fake(hashmap, FAKE_HASHMAP)
    gate = tmp_path / "start_gate.py"
    _fake(gate, FAKE_GATE)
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
                CHECKPOINT_MOUNT: ckpt,
                "/opt/vonk/bin/start_gate.py": gate,
                "/opt/vonk/bin/make_hashmap_stdlib.py": hashmap,
                "/opt/pico": pico,
                "SYSFS=/sys": f"SYSFS={sysfs}",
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

    return Launch(command, ckpt, pico, tmp_path / "cache/dsgb10/ds41f-1214", log, disk)


def test_rank_0_prepares_once_then_runs_the_creators_rank_and_front_steps(
    launch,
) -> None:
    done, log = launch(0)
    assert done.returncode == 1, done.stderr
    pack = launch.cache / "r0"
    staging = f"{pack}.partial"
    assert log[:3] == [
        f"dsw_convert --ckpt {launch.ckpt} --rank 0 --out {staging}/weights/rank0.dsw",
        f"engram_pack {launch.ckpt} {staging}/engram 0",
        f"make_hashmap_stdlib {launch.ckpt} {staging}/engram/engram_hashmap.bin",
    ]
    assert [line.split() for line in log if line.startswith("start_gate wait")] == [
        ["start_gate", "wait", "29501", *ADDRS]
    ]
    assert _line(log, "evict_cache").split()[1:] == [str(pack), str(launch.ckpt)]
    args, settings = _entrypoint(log, "rank")
    assert args == []
    assert settings == {
        "PICO_RANK": "0",
        "PICO_FLEET": f"{launch.cache}/fleet.conf",
        "PICO_TOKENIZER": f"{launch.ckpt}/tokenizer.json",
        "PICO_MODEL_NAME": "deepseek-v4.1-flash-1214",
        "PICO_MAX_CTX": "1048576",
        "PICO_SLOTS": str(recipe(SLUG).settings.model_dump()["concurrency"]["value"]),
        "PICO_LISTEN": "127.0.0.1:18893",
        "PICO_TRACK": "kld64",
    }
    args, _ = _entrypoint(log, "front")
    assert args == ["--listen", "10.0.0.5:18893", "--listen", "192.168.100.11:18893"]
    words = _line(log, "dsfront").split()
    assert [w for i, w in enumerate(words) if words[i - 1] == "--listen"] == [
        "127.0.0.1:18893",
        "10.0.0.5:18893",
        "192.168.100.11:18893",
    ]
    assert "dsgb10_rank got TERM" in log, "the front end exiting ends the engine"

    done, log = launch(0)
    assert not any(line.startswith("dsw_convert") for line in log), (
        "a complete pack is reused"
    )


def test_a_worker_execs_only_the_creators_rank_step(launch) -> None:
    done, log = launch(2)
    assert done.returncode == 0, done.stderr
    assert "--rank 2 --out" in _line(log, "dsw_convert")
    fleet = dict(
        line.split("=", 1)
        for line in (launch.cache / "fleet.conf").read_text().splitlines()
    )
    assert fleet["RANK2_WEIGHTS"] == f"{launch.cache}/r2/weights/rank2.dsw"
    assert fleet["RANK2_HASHMAP"] == f"{launch.cache}/r2/engram/engram_hashmap.bin"
    assert fleet["NEXT_DEV0"] == fleet["PREV_DEV1"] == "roceP2p1s0f1"
    assert fleet["RANK1_NEXT_IP0"] == ADDRS[1]
    assert _entrypoint(log, "rank")[1]["PICO_RANK"] == "2"
    assert not any(line.startswith(("entrypoint front", "dsfront")) for line in log)


def test_the_engine_exiting_ends_the_front_end_too(launch) -> None:
    done, log = launch(0, env={"EXIT_AFTER_FRONT": "1", "FRONT_SECONDS": "30"})
    assert done.returncode == 1, done.stderr
    assert "dsfront got TERM" in log

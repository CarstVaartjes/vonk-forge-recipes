"""bonellisystems' Pico (dsgb10) launcher chain, run with fake binaries through the creator's real start.sh.

``dsgb10-launch`` prepares this rank's files once from the read-only checkpoint (a staging directory renamed into place;
a stop during it ends it at once), writes the fleet file from the platform placement, passes the start gate and execs
start.sh, whose last step is ``dsgb10-rank``: ranks 1-3 exec their engine, rank 0 runs its engine and dsfront and ends
both when either exits. The recipe's arguments, environment and option choices are read from the recipe itself.
"""

import importlib.util
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import pytest
from repo_root import ROOT

from vonk_forge_contracts import read_recipe

ADAPTER = ROOT / "adapters/deepseek/bonellisystems-pico-four"
RECIPE = ROOT / "recipes/deepseek-v4-1-flash-1017-bonellisystems-dsgb10-four.json"
# A fork of the same kit that runs the same launcher with its own start.sh and looped reasoning.
LOOP_ADAPTER = ROOT / "adapters/deepseek/1890peachypeachy-loop-pico-four"
LOOP_RECIPE = (
    ROOT / "recipes/deepseek-v4-1-flash-1017-loop-1890peachypeachy-dsgb10-four.json"
)
ADDRS = ["192.168.100.11", "192.168.100.12", "192.168.100.13", "192.168.100.14"]
# Each fake appends its argv (one line) to $LOG and acts on its own variables.
FAKE_CONVERT = """#!/bin/bash
echo "dsw_convert $*" >> "$LOG"
while [ $# -gt 0 ]; do case "$1" in --out) out=$2; shift 2 ;; *) shift ;; esac; done
echo weights > "$out"
[ -z "${CONVERT_DIES:-}" ] || { rm "$out"; exit 9; }
[ -z "${CONVERT_HANGS:-}" ] || exec sleep 60
"""
FAKE_PACK = """#!/bin/bash
echo "engram_pack $*" >> "$LOG"
for layer in 1 14; do echo rows > "$2/engram-l$layer-r$3of4.bin"; done
"""
FAKE_HASHMAP = """import os, sys
with open(os.environ["LOG"], "a") as log:
    log.write("make_hashmap_stdlib " + " ".join(sys.argv[1:]) + "\\n")
open(sys.argv[2], "w").write("map")
"""
FAKE_EVICT = """import os, sys
with open(os.environ["LOG"], "a") as log:
    log.write("evict_cache " + " ".join(sys.argv[1:]) + "\\n")
"""
FAKE_ENGINE = """#!/bin/bash
trap 'echo "dsgb10_rank got TERM" >> "$LOG"; kill $(jobs -p) 2>/dev/null; exit 0' TERM
echo "dsgb10_rank $*" >> "$LOG"
[ "$2" = 0 ] || exit 0
if [ -n "${EXIT_AFTER_FRONT:-}" ]; then  # exit once the front end runs (its TERM trap is set)
  for _ in $(seq 600); do grep -q '^dsfront' "$LOG" && exit 0; sleep 0.05; done
fi
sleep "${ENGINE_SECONDS:-30}" &
wait
"""
# The front end logs once the engine has (a fixed log order), then exits with 3 after $FRONT_SECONDS.
FAKE_FRONT = """#!/bin/bash
trap 'echo "dsfront got TERM" >> "$LOG"; kill $(jobs -p) 2>/dev/null; exit 0' TERM
for _ in $(seq 100); do grep -q '^dsgb10_rank' "$LOG" && break; sleep 0.05; done
echo "dsfront $*" >> "$LOG"
sleep "${FRONT_SECONDS:-0}" &
wait
exit 3
"""
FAKE_GATE = """import os, sys
with open(os.environ["LOG"], "a") as log:
    log.write("start_gate " + " ".join(sys.argv[1:]) + "\\n")
"""
FAKE_HOSTNAME = """#!/bin/sh
echo "10.0.0.5 192.168.100.11 fe80::1"
"""


@dataclass(frozen=True)
class Launch:
    """Runs the launcher on a rank (``launch(rank, choices, env)``) and names its fake paths."""

    command: Callable[..., tuple[list[str], dict[str, str]]]
    ckpt: Path
    pico: Path
    cache: Path
    log: Path
    disk: Path  # the fake sysfs directory of the drive under the cache

    def __call__(
        self,
        rank: int,
        choices: dict[str, str] | None = None,
        env: dict[str, str] | None = None,
    ) -> tuple[subprocess.CompletedProcess[str], list[str]]:
        argv, environ = self.command(rank, choices, env)
        done = subprocess.run(
            argv, env=environ, capture_output=True, text=True, check=False, timeout=60
        )
        return done, self.log.read_text().splitlines()


def _fake(path: Path, body: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body)
    path.chmod(0o755)


def _moved(text: str, moves: dict[str, Path | str]) -> str:
    """A script with each image path replaced by its place under the test's directory."""
    for path, place in moves.items():
        assert path in text
        text = text.replace(path, str(place))
    return text


def _recipe_argv_and_env(
    source: Path, choices: dict[str, str]
) -> tuple[list[str], dict[str, str]]:
    """The entrypoint's arguments and environment the recipe declares, with the named option choices applied."""
    recipe = read_recipe(json.loads(source.read_text(encoding="utf-8")))
    resolved = recipe.with_option_choices(choices)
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


def _placement(rank: int) -> dict[str, str]:
    """The placement the platform helper exports: the fabric device first, its GID index."""
    return {
        "VONK_WORLD_SIZE": "4",
        "VONK_RANK": str(rank),
        "VONK_LOCAL_ADDR": ADDRS[rank],
        "VONK_PEER_ADDRS": ",".join(ADDRS),
        "VONK_MASTER_PORT": "29500",
        "NCCL_IB_HCA": "=roceP2p1s0f1:1,rocep1s0f1:1",
        "NCCL_IB_GID_INDEX": "3",
    }


@pytest.fixture
def launch(tmp_path: Path) -> Launch:
    return _launch(tmp_path, ADAPTER, RECIPE)


def _launch(tmp_path: Path, adapter: Path, recipe: Path) -> Launch:
    ckpt = tmp_path / "ckpt"
    (ckpt / "inference").mkdir(parents=True)
    (ckpt / "config.json").write_text("{}")
    (ckpt / "tokenizer.json").write_text("{}")
    pico = tmp_path / "pico"
    src = pico / "ds41f-4xgx10-switchless"
    (src / "tools/stack4").mkdir(parents=True)
    shutil.copy2(adapter / "start.sh", pico / "start.sh")
    (pico / "cfmlp_wave12.bin").write_text("gate")
    (src / "tools/stack4/cfmlp_cml.bin").write_text("gate")
    _fake(src / "engine/build/weights/dsw_convert", FAKE_CONVERT)
    _fake(src / "engine/build/engram/engram_pack", FAKE_PACK)
    _fake(src / "engine/build/server/dsgb10_rank", FAKE_ENGINE)
    _fake(src / "frontend/target/release/dsfront", FAKE_FRONT)
    _fake(src / "engine/engram/py/make_hashmap_stdlib.py", FAKE_HASHMAP)
    _fake(src / "engine/server/tools/evict_cache.py", FAKE_EVICT)
    gate = tmp_path / "start_gate.py"
    _fake(gate, FAKE_GATE)
    mount: dict[str, Path | str] = {"/models/target": ckpt}
    rank_text = (adapter / "dsgb10-rank").read_text()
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
    launch_text = (adapter / "dsgb10-launch").read_text()
    launcher = tmp_path / "dsgb10-launch"
    launcher.write_text(
        _moved(
            launch_text,
            {
                **mount,
                "/opt/vonk/bin/start_gate.py": gate,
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
        log.write_text("")
        argv, recipe_env = _recipe_argv_and_env(recipe, choices or {})
        return ["bash", str(launcher), *argv], {
            "PATH": f"{bin_dir}:{os.environ['PATH']}",
            "HOME": str(tmp_path),
            "LOG": str(log),
            "XDG_CACHE_HOME": str(tmp_path / "cache"),
            **recipe_env,
            **_placement(rank),
            **(env or {}),
        }

    return Launch(command, ckpt, pico, tmp_path / "cache/dsgb10", log, disk)


def _line(log: list[str], program: str) -> str:
    return next(line for line in log if line.startswith(program + " "))


def test_rank_0_prepares_once_then_runs_the_engine_and_front_end(launch) -> None:
    done, log = launch(0)
    assert done.returncode == 1, done.stderr
    pack = launch.cache / "r0"
    staging = f"{pack}.partial"
    assert log[:3] == [
        f"dsw_convert --ckpt {launch.ckpt} --rank 0 --out {staging}/weights/rank0.dsw --threads 4 --mem-gib 8",
        f"engram_pack {launch.ckpt} {staging}/engram 0",
        f"make_hashmap_stdlib {launch.ckpt} {staging}/engram/engram_hashmap.bin",
    ]
    assert _line(log, "start_gate open").split() == [
        "start_gate",
        "open",
        ADDRS[0],
        "29501",
    ]
    assert [line.split() for line in log if line.startswith("start_gate wait")] == [
        ["start_gate", "wait", "29501", *ADDRS]
    ]
    engine = _line(log, "dsgb10_rank")
    assert engine.startswith(
        f"dsgb10_rank --rank 0 --fleet {launch.cache}/fleet.conf --mode serve"
    )
    for flags in (
        "--max-ctx 1048576 --slots 126 --big-slots 1",
        f"--setenv DSGB10_CF_MLP={launch.pico}/cfmlp_wave12.bin",
        "--setenv DSGB10_WIDE=640",
    ):
        assert flags in engine
    assert "DSGB10_RING_DIRECT" not in engine, "the hairpin needs host NIC rules"
    front = _line(log, "dsfront")
    words = front.split()
    listens = [words[i + 1] for i, word in enumerate(words) if word == "--listen"]
    assert listens == ["127.0.0.1:8888", "10.0.0.5:8888", "192.168.100.11:8888"]
    assert "--api-key-file" not in front
    assert "--model-name DeepSeek-V4.1-Flash-1017" in front
    assert f"--tokenizer {pack}/ckpt-official/tokenizer.json" in front
    assert "dsgb10_rank got TERM" in log

    done, log = launch(0)
    assert not any(line.startswith("dsw_convert") for line in log), (
        "a complete pack is reused"
    )


def test_the_fleet_file_maps_the_placement_onto_every_rank(launch) -> None:
    launch(0)
    fleet = dict(
        line.split("=", 1)
        for line in (launch.cache / "fleet.conf").read_text().splitlines()
    )
    for key in ("NEXT_DEV0", "NEXT_DEV1", "PREV_DEV0", "PREV_DEV1"):
        assert fleet[key] == "roceP2p1s0f1"
    assert fleet["GID_INDEX"] == "3"
    for rank, addr in enumerate(ADDRS):
        for key in ("NEXT_IP0", "NEXT_IP1", "PREV_IP0", "PREV_IP1"):
            assert fleet[f"RANK{rank}_{key}"] == addr
        assert (
            fleet[f"RANK{rank}_WEIGHTS"]
            == f"{launch.cache}/r{rank}/weights/rank{rank}.dsw"
        )


@pytest.mark.parametrize(
    ("model", "batch"),
    [
        ("SAMSUNG MZALC4T0HBL1-00B07              \n", "8"),
        ("WD PC SN740 SDDPNQD-2T00\n", "1"),
        (None, "1"),
    ],
)
def test_the_read_batch_follows_the_drive_holding_the_cache(
    launch, model: str | None, batch: str
) -> None:
    if model is not None:
        (launch.disk / "device/model").write_text(model)
    launch(1)
    fleet = (launch.cache / "fleet.conf").read_text().splitlines()
    assert [line for line in fleet if "ENGRAM_READ_BATCH" in line] == [
        f"RANK1_ENGRAM_READ_BATCH={batch}"
    ]


def test_a_worker_runs_only_its_own_engine(launch) -> None:
    done, log = launch(2)
    assert done.returncode == 0, done.stderr
    assert "--rank 2 --out" in _line(log, "dsw_convert")
    engine = _line(log, "dsgb10_rank")
    assert engine.startswith(
        f"dsgb10_rank --rank 2 --fleet {launch.cache}/fleet.conf --mode serve"
    )
    assert not any(line.startswith("dsfront") for line in log)
    assert (launch.cache / "r2/weights/rank0.dsw").readlink() == Path("rank2.dsw")


@pytest.mark.parametrize(
    ("choices", "flags"),
    [
        ({"profile": "lossless"}, "DSGB10_CF_MLP={src}/tools/stack4/cfmlp_cml.bin"),
        ({"slots": "two-1m"}, "--slots 82 --big-slots 2"),
        ({"wide-nd": "on"}, "--setenv DSGB10_DRAFT_WIDE_ND=64:4,80:3"),
    ],
)
def test_each_option_reaches_the_engine(
    launch, choices: dict[str, str], flags: str
) -> None:
    done, log = launch(1, choices)
    assert done.returncode == 0, done.stderr
    expected = flags.format(src=launch.pico / "ds41f-4xgx10-switchless")
    assert expected in _line(log, "dsgb10_rank")


def test_the_loop_fork_serves_the_loop_unless_it_is_turned_off(tmp_path: Path) -> None:
    launch = _launch(tmp_path, LOOP_ADAPTER, LOOP_RECIPE)
    engines = []
    for choices in ({}, {"loop": "off"}):
        done, log = launch(1, choices)
        assert done.returncode == 0, done.stderr
        engines.append(_line(log, "dsgb10_rank"))
    looped, plain = engines
    assert "--max-ctx 1048576 --slots 32 --big-slots 4" in looped
    assert "--setenv DSGB10_LOOP_BIN=/opt/pico/r5a_loop.bin" in looped
    assert "--setenv DSGB10_LOOP_DEPTH=2" in looped
    assert "DSGB10_LOOP" not in plain
    for engine in engines:
        assert "/tools/stack4/cfmlp_cml.bin" in engine, "the lossless profile"
        assert "--setenv DSGB10_RING_TC=106" in engine


def test_an_interrupted_preparation_is_redone(launch) -> None:
    done, _ = launch(1, env={"CONVERT_DIES": "1"})
    assert done.returncode == 9
    assert [p.name for p in launch.cache.iterdir() if p.name.startswith("r1")] == [
        "r1.partial"
    ]

    done, log = launch(1)
    assert done.returncode == 0, done.stderr
    assert log[0].startswith("dsw_convert")
    assert sorted(
        p.name for p in launch.cache.iterdir() if p.name.startswith("r1")
    ) == ["r1"]


def test_a_stop_during_the_preparation_ends_it(launch) -> None:
    argv, environ = launch.command(1, None, {"CONVERT_HANGS": "1"})
    process = subprocess.Popen(argv, env=environ, stderr=subprocess.DEVNULL)
    for _ in range(200):
        if "dsw_convert" in launch.log.read_text():
            break
        time.sleep(0.05)
    process.send_signal(signal.SIGTERM)
    assert process.wait(timeout=30) == 143
    assert not (launch.cache / "r1").exists()


def test_the_engine_exiting_ends_the_front_end_too(launch) -> None:
    done, log = launch(0, env={"EXIT_AFTER_FRONT": "1", "FRONT_SECONDS": "30"})
    assert done.returncode == 1, done.stderr
    assert "dsfront got TERM" in log


def test_it_refuses_a_placement_that_is_not_four_sparks(launch) -> None:
    done, log = launch(0, env={"VONK_WORLD_SIZE": "2"})
    assert done.returncode == 2
    assert log == []


def _free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def _start_gate():
    spec = importlib.util.spec_from_file_location(
        "start_gate", ADAPTER / "start_gate.py"
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _Stop(Exception):
    pass


def test_a_gate_that_never_opens_leaves_no_further_output(capsys) -> None:
    rounds = []

    def sleep(_: float) -> None:
        rounds.append(1)
        if len(rounds) == 50:
            raise _Stop

    with pytest.raises(_Stop):
        _start_gate().wait(
            29501, ADDRS, probe=lambda addr, _: addr == ADDRS[0], sleep=sleep
        )
    assert len(capsys.readouterr().out.splitlines()) == 1


def test_the_wait_reports_each_change_and_ends_when_every_rank_answers(capsys) -> None:
    opened: set[str] = set()

    def sleep(_: float) -> None:
        opened.add(ADDRS[len(opened)])  # one more rank opens its gate each round

    _start_gate().wait(29501, ADDRS, probe=lambda addr, _: addr in opened, sleep=sleep)
    assert len(capsys.readouterr().out.splitlines()) == len(ADDRS)


def test_the_gate_answers_a_waiting_rank() -> None:
    gate = ADAPTER / "start_gate.py"
    port = _free_port()
    opened = subprocess.Popen(
        [sys.executable, str(gate), "open", "127.0.0.1", str(port)]
    )
    try:
        waiting = subprocess.run(
            [sys.executable, str(gate), "wait", str(port), "127.0.0.1"],
            capture_output=True,
            timeout=30,
            check=False,
        )
        assert waiting.returncode == 0
    finally:
        opened.kill()
        opened.wait()

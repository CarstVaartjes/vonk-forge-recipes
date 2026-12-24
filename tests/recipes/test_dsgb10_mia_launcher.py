"""MiaAI-Lab's 1214 dsgb10 launcher chain, run with fake binaries through the creator's real scripts/common.sh and config.sh.

``dsgb10-launch`` prepares this rank's files once from the read-only checkpoint, writes the fleet file from the platform
placement, passes the start gate, then lets the creator's ``load_config`` and ``build_service_env`` compose the engine's and
the front end's arguments and execs the service step, ``dsgb10-rank``: ranks 1-3 exec their engine, rank 0 runs its engine,
the vision encoder and dsfront and ends all three when any exits. The arguments, environment and option choices are read from
the recipe itself. The fakes and helpers are the Pico launcher test's.
"""

import os
import shutil
import subprocess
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
    _free_port,
    _line,
    _moved,
    _placement,
)
from test_dsgb10_rank import FAKE_VISION

ADAPTER = ROOT / "adapters/deepseek/mia-1214-dsgb10-four"
SLUG = "deepseek-v4-1-flash-1214-mia-dsgb10-four"
KEYS_SLUG = "deepseek-v4-1-flash-1214-keys-abliterated-drowzeys-dsgb10-four"
# The Keys overlay's patch step: it appends to the staged rank file, as the creator's script writes into it.
FAKE_PATCH = """import os, sys
args = sys.argv[1:]
with open(os.environ["LOG"], "a") as log:
    log.write("patch_dsw_wob " + " ".join(args) + "\\n")
if os.environ.get("PATCH_FAILS"):
    sys.exit(9)
with open(args[args.index("--dsw") + 1], "a") as dsw:
    dsw.write("patched\\n")
"""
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
    _fake(src / "frontend/target/release/dsfront", FAKE_FRONT)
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
    patch = tmp_path / "patch_dsw_wob.py"
    _fake(patch, FAKE_PATCH)
    launcher = tmp_path / "dsgb10-launch"
    launcher.write_text(
        _moved(
            (ADAPTER / "dsgb10-launch").read_text(),
            {
                **mount,
                "/opt/vonk/bin/start_gate.py": gate,
                "/opt/vonk/bin/patch_dsw_wob.py": patch,
                "/opt/mia": mia,
                "SYSFS=/sys": f"SYSFS={sysfs}",
            },
        )
    )
    bin_dir = tmp_path / "bin"
    _fake(bin_dir / "ip", FAKE_IP)
    _fake(bin_dir / "python3", f'#!/bin/sh\nexec "{sys.executable}" "$@"\n')
    vision_port = str(_free_port())
    log = tmp_path / "log"

    def command(rank: int, choices: dict[str, str] | None, env: dict[str, str] | None):
        log.write_text("")
        argv, recipe_env = _recipe_argv_and_env(choices or {})
        return ["bash", str(launcher), *argv], {
            "PATH": f"{bin_dir}:{os.environ['PATH']}",
            "HOME": str(tmp_path),
            "LOG": str(log),
            "XDG_CACHE_HOME": str(tmp_path / "cache"),
            "VISION_PORT": vision_port,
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
    vision = _line(log, "vision_encoder").split()
    vision_port = vision[vision.index("--port") + 1]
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
        f"--vision-addr 127.0.0.1:{vision_port}",
    ):
        assert flag in " ".join(words)

    assert not any(line.startswith("patch_dsw_wob") for line in log), (
        "no overlay variable, no patch"
    )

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


def test_the_vision_encoder_starts_as_the_creator_starts_it(launch, tmp_path) -> None:
    """The creator's own ``start_vision_encoder`` gives the encoder the same arguments and malloc settings."""
    _, log = launch(0)
    ours = _line(log, "vision_encoder")
    _, env = launch.command(0, None, None)
    _fake(tmp_path / "bin/setsid", '#!/bin/sh\nexec "$@"\n')
    subprocess.run(
        [
            "bash",
            "-euo",
            "pipefail",
            "-c",
            'source "$0/scripts/common.sh"; load_config; start_vision_encoder; stop_vision_encoder',
            str(launch.pico),
        ],
        env={
            **env,
            "CHECKPOINT_DIR": str(launch.ckpt),
            "VISION_PYTHON": str(tmp_path / "bin/python3"),
        },
        check=True,
        timeout=60,
    )
    assert ours == _line(launch.log.read_text().splitlines(), "vision_encoder")


def test_a_vision_encoder_that_exits_ends_the_rank(launch) -> None:
    done, log = launch(0, env={"VISION_EXITS_AFTER_FRONT": "1", "FRONT_SECONDS": "30"})
    assert done.returncode == 1, done.stderr
    assert "dsgb10_rank got TERM" in log
    assert "dsfront got TERM" in log


def _keys_env() -> dict[str, str]:
    """The Keys overlay recipe's own environment (the sidecar variable and the cache subdirectory)."""
    return {
        item.name: str(item.value) for item in recipe(KEYS_SLUG).runtime.environment
    }


def test_the_overlay_patches_the_staged_rank_file_before_it_is_renamed(launch) -> None:
    done, log = launch(2, env=_keys_env())
    assert done.returncode == 0, done.stderr
    cache = launch.cache.with_name(_keys_env()["WEIGHTS_SUBDIR"])
    staging = f"{cache}/r2.partial"
    assert [line.split()[0] for line in log[:3]] == [
        "dsw_convert",
        "patch_dsw_wob",
        "engram_pack",
    ]
    assert log[1].startswith(
        f"patch_dsw_wob --dsw {staging}/weights/rank2.dsw "
        f"--sidecar {_keys_env()['KEYS_WO_B_SIDECAR']} --rank 2 --world 4 --crc "
    )
    assert (cache / "r2/weights/rank2.dsw").read_text().endswith("patched\n")


def test_a_failing_patch_leaves_no_renamed_pack(launch) -> None:
    cache = launch.cache.with_name(_keys_env()["WEIGHTS_SUBDIR"])
    done, log = launch(2, env={**_keys_env(), "PATCH_FAILS": "1"})
    assert done.returncode != 0
    assert (cache / "r2.partial").exists()
    assert not (cache / "r2").exists()
    assert not any(line.startswith("engram_pack") for line in log)
    done, log = launch(2, env=_keys_env())
    assert done.returncode == 0, done.stderr
    assert any(line.startswith("dsw_convert") for line in log), (
        "the leftover staging is prepared again"
    )

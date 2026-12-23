"""Ocean's 14's launcher, run with a fake engine and packer on the recipe's own arguments.

``oceans14-launch`` makes this rank's memory tables once (a staging directory renamed into place), passes the start gate and runs
the ALDRISE engine with the preset and the kit's profile, on the RDMA devices the platform names.
"""

import os
import sys
from pathlib import Path

import pytest
from repo_root import ROOT
from test_ds41_fast_launcher import ADDRS, _placement
from test_kimi_fast_launcher import FAKE_GATE, Launch, _fake, _moved

from recipe_tooling.qualification.recipe_source import read_recipe_document
from vonk_forge_contracts import read_recipe

ADAPTER = ROOT / "adapters/deepseek/blackwellboy-oceans14-aldrise-four"
RECIPE = (
    ROOT / "recipes/deepseek-v4-1-flash-1214-oceans14-blackwellboy-aldrise-four.json"
)
FAKE_PACK = """#!/bin/bash
echo "pack $*" >> "$LOG"
echo table > "$4/table.bin"
[ -z "${PACK_DIES:-}" ] || exit 9
"""
FAKE_ENGINE = """#!/bin/bash
echo "engine $*" >> "$LOG"
env | grep '^DSV41_' >> "$LOG"
[ -z "${SERVE_DIES:-}" ] || exit 7
"""


def _argv(options: dict[str, str]) -> list[str]:
    recipe = read_recipe(read_recipe_document(RECIPE)).with_option_choices(options)
    settings = recipe.settings.model_dump()
    argv: list[str] = []
    for argument in recipe.runtime.arguments:
        value = (
            argument.value
            if argument.setting is None
            else settings[argument.setting]["value"]
        )
        argv += [f"--{argument.name}", str(value)]
    return argv


def _gid(sysfs: Path, device: str, value: str) -> None:
    gid = sysfs / f"class/infiniband/{device}/ports/1/gids/3"
    gid.parent.mkdir(parents=True)
    gid.write_text(value + "\n")


@pytest.fixture
def launch(tmp_path: Path) -> Launch:
    ckpt = tmp_path / "target"
    ckpt.mkdir()
    (ckpt / "model.safetensors.index.json").write_text("{}")
    draft = tmp_path / "draft/fp8_u11_spark_super.safetensors"
    draft.parent.mkdir()
    draft.write_text("")
    engine = tmp_path / "aldrise"
    _fake(engine / "bin/pack_engram_checked", FAKE_PACK)
    _fake(engine / "bin/aldrise_dsv41_v2", FAKE_ENGINE)
    (engine / "configs").mkdir()
    for preset, slots in (("golden_w72_flags", 1), ("interactive_agent_flags", 2)):
        (engine / f"configs/{preset}.json").write_text(
            f'{{"DSV41_PREFIX_SLOTS": "{slots}", "DSV41_MAX_BATCH": "1"}}'
        )
    sysfs = tmp_path / "sys"
    _gid(sysfs, "rocep1s0f1", "0000:0000:0000:0000:0000:ffff:c0a8:640b")
    _gid(sysfs, "roceP2p1s0f1", "0000:0000:0000:0000:0000:ffff:c0a8:650b")
    _gid(sysfs, "bare", "fe80:0000:0000:0000:4ebb:47ff:fe2b:1a2c")
    gate = tmp_path / "start_gate.py"
    _fake(gate, FAKE_GATE)
    launch_text = (ADAPTER / "oceans14-launch").read_text()
    launcher = tmp_path / "oceans14-launch"
    launcher.write_text(
        _moved(
            launch_text,
            {
                "/models/target": ckpt,
                "/models/draft": draft.parent,
                "/opt/aldrise": engine,
                "/opt/vonk/bin/start_gate.py": gate,
                "SYSFS=/sys": Path(f"SYSFS={sysfs}"),
            },
        )
    )
    bin_dir = tmp_path / "bin"
    _fake(bin_dir / "python3", f'#!/bin/sh\nexec "{sys.executable}" "$@"\n')
    log = tmp_path / "log"

    def command(rank: int, env: dict[str, str]) -> tuple[list[str], dict[str, str]]:
        log.write_text("")
        options = {"coding_agent": env.pop("OPTION", "off")}
        return ["bash", str(launcher), *_argv(options)], {
            "PATH": f"{bin_dir}:{os.environ['PATH']}",
            "LOG": str(log),
            "XDG_CACHE_HOME": str(tmp_path / "cache"),
            **_placement(rank),
            **env,
        }

    return Launch(command, ckpt, draft, tmp_path / "cache/oceans14", log)


def _engine(log: list[str]) -> tuple[list[str], dict[str, str]]:
    args = next(line for line in log if line.startswith("engine ")).split()[1:]
    return args, dict(line.split("=", 1) for line in log if line.startswith("DSV41_"))


def _value(args: list[str], flag: str) -> str:
    return args[args.index(flag) + 1]


def test_rank_0_prepares_once_and_serves_on_the_platforms_devices(launch) -> None:
    done, log = launch(0)
    assert done.returncode == 0, done.stderr
    tables = launch.cache / "r0"
    assert log[0] == (
        f"pack --model-dir {launch.ckpt} --out-dir {tables}.partial --tp-size 4 --rank 0"
    )
    assert (tables / "table.bin").is_file()
    waits = next(line for line in log if line.startswith("start_gate wait"))
    assert waits.split()[2:] == ["29501", *ADDRS]
    args, env = _engine(log)
    assert _value(args, "--head-ip") == ADDRS[0]
    assert _value(args, "--rdma-port") == "29500"
    assert _value(args, "--engram-dir") == str(tables)
    assert _value(args, "--max-seq-len") == env["DSV41_BATCH_SLOT_MAX_SEQ"] == "270336"
    assert (_value(args, "--host"), _value(args, "--port")) == ("0.0.0.0", "8000")
    assert env["DSV41_ROCE_CIDR"] == "192.168.100.11/32,192.168.101.11/32"
    assert env["DSV41_RDMA_GID_INDEX"] == "3"
    assert env["DSV41_MTP_OVERLAY_HOT"] == str(launch.draft)
    # The kit's profile wins over the engine's preset.
    assert (env["DSV41_MAX_BATCH"], env["DSV41_PREFIX_SLOTS"]) == ("8", "1")

    done, log = launch(0)
    assert done.returncode == 0, done.stderr
    assert not any(line.startswith("pack") for line in log), (
        "finished tables are reused"
    )


def test_a_worker_serves_no_http_and_skips_a_device_without_an_address(launch) -> None:
    done, log = launch(3, {"NCCL_IB_HCA": "=bare:1,rocep1s0f1:1", "OPTION": "on"})
    assert done.returncode == 0, done.stderr
    args, env = _engine(log)
    assert _value(args, "--rank") == "3"
    assert "--port" not in args
    assert env["DSV41_ROCE_CIDR"] == "192.168.100.11/32"
    assert env["DSV41_PREFIX_SLOTS"] == "2", "the coding preset"


def test_a_failed_preparation_starts_nothing_and_is_redone(launch) -> None:
    done, log = launch(1, {"PACK_DIES": "1"})
    assert done.returncode != 0
    assert not any(line.startswith(("start_gate", "engine")) for line in log)

    done, log = launch(1)
    assert done.returncode == 0, done.stderr
    assert log[0].startswith("pack ")


@pytest.mark.parametrize(
    "env",
    [
        {"VONK_WORLD_SIZE": "2"},
        {"VONK_LOCAL_ADDR": "10.0.0.9"},
        {"NCCL_IB_HCA": "=bare:1"},
    ],
    ids=["not-four-sparks", "not-its-own-address", "no-addressed-device"],
)
def test_it_refuses_a_placement_it_cannot_run(launch, env: dict[str, str]) -> None:
    done, log = launch(1, env)
    assert done.returncode == 2
    assert log == []

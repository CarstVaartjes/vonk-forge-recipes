"""knapcio's kimi-fast-tp4 launcher, run with fake binaries on the recipe's own arguments.

``kimi-fast-launch`` packs this rank's TP4 shard and the boot-meta sidecar once from the read-only checkpoint (a staging
directory renamed into place; a stop during it ends it at once), passes the start gate and runs kimi-serve with the
platform placement mapped onto ``--peers``/``--verbs`` and the creator's 512k lossless environment.
"""

import json
import os
import sys
from pathlib import Path

import pytest
from repo_root import ROOT
from test_kimi_fast_launcher import FAKE_GATE, FAKE_SERVE, Launch, _fake, _moved

from vonk_forge_contracts import read_recipe

ADAPTER = ROOT / "adapters/kimi/knapcio-kimi-fast-four"
RECIPE = ROOT / "recipes/kimi-k3-1-pro-exlr8-k1p5-knapcio-kimi-fast-four.json"
ADDRS = [f"192.168.100.{11 + rank}" for rank in range(4)]
# Each fake appends one line to $LOG; the packer writes its shard and its sidecar.
FAKE_PACK = """#!/bin/bash
echo "kimi_pack_v6 $*" >> "$LOG"
while [ $# -gt 0 ]; do case "$1" in --out) out=$2; shift 2 ;; --boot-meta) meta=$2; shift 2 ;; *) shift ;; esac; done
echo shard > "$out"
echo meta > "$meta"
[ -z "${PACK_DIES:-}" ] || { rm "$out" "$meta"; exit 9; }
"""
FAKE_SERVE_TP4 = FAKE_SERVE.replace(
    "PACK_DIR=$KIMI_FAST_PACK_DIR",
    "PACK_DIR=$KIMI_FAST_PACK_DIR CAP=$KIMI_TP4_RESIDENT_CAP PIN=$KIMI_TP4_PIN_HOT"
    " NONUNIFORM=$KIMI_TP4_NONUNIFORM_CAPS HOTSET=$KIMI_TP4_HOTSET_PATH"
    " CHUNK=$KIMI_FAST_PF_V5_CHUNK_M Z2B=$KIMI_FAST_Z2B_DENSE"
    " Z2B_FREE=$KIMI_FAST_Z2B_DENSE_MIN_FREE_MIB",
)


def _recipe_argv() -> list[str]:
    recipe = read_recipe(json.loads(RECIPE.read_text(encoding="utf-8")))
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


def _placement(rank: int) -> dict[str, str]:
    return {
        "VONK_WORLD_SIZE": "4",
        "VONK_RANK": str(rank),
        "VONK_LOCAL_ADDR": ADDRS[rank],
        "VONK_PEER_ADDRS": ",".join(ADDRS),
        "VONK_MASTER_PORT": "29500",
        "NCCL_IB_HCA": "=rocep1s0f1:1,roceP2p1s0f1:1",
        "NCCL_IB_GID_INDEX": "3",
    }


@pytest.fixture
def launch(tmp_path: Path) -> Launch:
    ckpt = tmp_path / "target"
    ckpt.mkdir()
    (ckpt / "tokenizer.json").write_text("{}")
    draft = tmp_path / "draft"
    draft.mkdir()
    (draft / "model.safetensors").write_text("draft")
    kf = tmp_path / "kimi-fast"
    _fake(kf / "kimi_pack_v6", FAKE_PACK)
    _fake(kf / "kimi-serve", FAKE_SERVE_TP4)
    (kf / "tp4_hotset_universal.bin").write_text("hotset")
    gate = tmp_path / "start_gate.py"
    _fake(gate, FAKE_GATE)
    launcher = tmp_path / "kimi-fast-launch"
    launcher.write_text(
        _moved(
            (ADAPTER / "kimi-fast-launch").read_text(),
            {
                "/models/target": ckpt,
                "/models/draft": draft,
                "/opt/kimi-fast": kf,
                "/opt/vonk/bin/start_gate.py": gate,
            },
        )
    )
    bin_dir = tmp_path / "bin"
    _fake(bin_dir / "python3", f'#!/bin/sh\nexec "{sys.executable}" "$@"\n')
    log = tmp_path / "log"

    def command(rank: int, env: dict[str, str]) -> tuple[list[str], dict[str, str]]:
        log.write_text("")
        return ["bash", str(launcher), *_recipe_argv()], {
            "PATH": f"{bin_dir}:{os.environ['PATH']}",
            "LOG": str(log),
            "XDG_CACHE_HOME": str(tmp_path / "cache"),
            **_placement(rank),
            **env,
        }

    return Launch(command, ckpt, draft, tmp_path / "cache/kimi-fast-tp4", log)


def _line(log: list[str], program: str) -> str:
    return next(line for line in log if line.startswith(program + " "))


def test_a_rank_packs_once_then_serves_the_creators_512k_launch(launch) -> None:
    done, log = launch(0)
    assert done.returncode == 0, done.stderr
    pack = launch.cache / "r0"
    assert log[0] == (
        f"kimi_pack_v6 --world-size 4 --rank 0 --model {launch.ckpt}"
        f" --out {pack}.partial/rank0.kimi --boot-meta {pack}.partial/tp4_boot_meta.bin"
    )
    assert (pack / "rank0.kimi").read_text() == "shard\n"
    assert (pack / "tp4_boot_meta.bin").read_text() == "meta\n"
    assert _line(log, "start_gate open").split()[2:] == [ADDRS[0], "29501"]
    assert _line(log, "start_gate wait").split()[2:] == ["29501", *ADDRS]
    serve = _line(log, "kimi-serve").split()
    flags = dict(zip(serve[1::2], serve[2::2], strict=False))
    assert flags["--peers"] == ",".join(f"{addr}:29500" for addr in ADDRS)
    assert flags["--verbs"] == "rocep1s0f1:3,roceP2p1s0f1"
    assert flags["--rank"] == "0"
    assert flags["--draft"] == str(launch.draft)
    assert flags["--model-id"] == "kimi-k3.1-pro"
    assert flags["--host"] == "0.0.0.0"
    assert flags["--max-model-len"] == "524288"
    assert flags["--kv-cache-tokens"] == "524288"
    assert flags["--tree-budget"] == "10"
    assert flags["--spec-len"] == "6"
    assert f"PACK_DIR={pack}" in serve
    assert "MAX_CONCURRENCY=16" in serve
    for setting in (
        "CAP=665",
        "PIN=200",
        "NONUNIFORM=1",
        "CHUNK=4096",
        "Z2B=1",
        "Z2B_FREE=1024",
    ):
        assert setting in serve
    assert f"HOTSET={launch.ckpt.parent}/kimi-fast/tp4_hotset_universal.bin" in serve

    done, log = launch(0)
    assert done.returncode == 0, done.stderr
    assert not any(line.startswith("kimi_pack_v6") for line in log), (
        "a complete pack is reused"
    )


def test_a_worker_packs_its_own_shard_and_one_device_serves_both_rails(
    launch,
) -> None:
    done, log = launch(3, {"NCCL_IB_HCA": "rocep1s0f1:1"})
    assert done.returncode == 0, done.stderr
    assert log[0].startswith("kimi_pack_v6 --world-size 4 --rank 3 ")
    assert "/r3.partial/rank3.kimi" in log[0]
    serve = _line(log, "kimi-serve").split()
    flags = dict(zip(serve[1::2], serve[2::2], strict=False))
    assert flags["--rank"] == "3"
    assert flags["--verbs"] == "rocep1s0f1:3,rocep1s0f1"


def test_a_pack_without_its_sidecar_is_redone(launch) -> None:
    done, _ = launch(0)
    assert done.returncode == 0, done.stderr
    (launch.cache / "r0/tp4_boot_meta.bin").unlink()

    done, log = launch(0)
    assert done.returncode == 0, done.stderr
    assert log[0].startswith("kimi_pack_v6")
    assert (launch.cache / "r0/tp4_boot_meta.bin").read_text() == "meta\n"


def test_a_failed_pack_starts_nothing_and_is_redone(launch) -> None:
    done, log = launch(0, {"PACK_DIES": "1"})
    assert done.returncode != 0
    assert not any(line.startswith(("start_gate", "kimi-serve")) for line in log)
    assert not (launch.cache / "r0").exists()

    done, log = launch(0)
    assert done.returncode == 0, done.stderr
    assert log[0].startswith("kimi_pack_v6")


def test_a_failed_serve_discards_the_pack_and_the_next_start_repacks(launch) -> None:
    done, _ = launch(0, {"SERVE_DIES": "1"})
    assert done.returncode == 7
    assert not (launch.cache / "r0").exists()

    done, log = launch(0)
    assert done.returncode == 0, done.stderr
    assert log[0].startswith("kimi_pack_v6")


@pytest.mark.parametrize(
    "env",
    [
        {"VONK_WORLD_SIZE": "6"},
        {"VONK_LOCAL_ADDR": "10.0.0.9"},
        {"NCCL_IB_HCA": "="},
    ],
    ids=["not-four-sparks", "not-its-own-address", "no-rdma-device"],
)
def test_it_refuses_a_placement_it_cannot_run(launch, env: dict[str, str]) -> None:
    done, log = launch(1, env)
    assert done.returncode == 2
    assert log == []


def test_the_image_runs_the_launcher_under_the_shared_watchdog_and_gate() -> None:
    serve = (ADAPTER / "kimi-fast-serve").read_text()
    assert (
        "exec python3 /opt/vonk/bin/peer_watch.py /opt/vonk/bin/kimi-fast-launch"
        in serve
    )
    shared = ROOT / "adapters/_shared"
    for name in ("peer_watch.py", "start_gate.py"):
        assert (ADAPTER / name).read_bytes() == (shared / name).read_bytes()

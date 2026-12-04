"""blaesus/qwengb10's launcher: the PLE mode, the conversion cache and the placement, run with fake binaries.

``qwengb10-launch`` passes the recipe's PLE mode (``--ple-ram`` or the table on NVMe) and always ``--no-crc``, converts the read-only
checkpoint once per engine commit, checkpoint and rank into a staging directory it renames into place, starts
``qwengb10 serve`` and ``qwenfront`` on rank 0 (ending both when either exits) and ``qwengb10 worker`` on rank 1, and
maps the platform placement onto the engine's ``--tp-*`` flags with the GID index read from the device whose RoCE v2
GID table holds the rank's fabric address.
"""

import os
import subprocess
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import pytest
from documents import recipe
from repo_root import ROOT

from vonk_forge_contracts.recipe import RecipeOpenAIInterface

ADAPTER = ROOT / "adapters/qwen/blaesus-qwengb10"
COMMIT = "c36763a05e2b9f71cd26b7f1c4b53925f07289e3"
# Each fake appends its argv (one line, NUL-free) to $LOG and acts on its own variables.
FAKE_CONVERT = """#!/bin/bash
echo "q4w_convert $*" >> "$LOG"
while [ $# -gt 0 ]; do
  case "$1" in --out) out=$2; shift 2 ;; --ple) ple=$2; shift 2 ;; *) shift ;; esac
done
echo weights > "$out"
[ -z "${CONVERT_DIES:-}" ] || exit 9
echo table > "$ple"
"""
FAKE_ENGINE = """#!/bin/bash
trap 'echo "qwengb10 got TERM" >> "$LOG"; kill "$nap" 2>/dev/null; exit 0' TERM
echo "qwengb10 $*" >> "$LOG"
[ "$1" = worker ] && exit 0
sleep "${ENGINE_SECONDS:-30}" &
nap=$!
wait "$nap"
"""
# The front end logs once the engine has (a fixed log order), then exits with $FRONT_EXIT.
FAKE_FRONT = """#!/bin/bash
for _ in $(seq 100); do grep -q '^qwengb10 serve' "$LOG" && break; sleep 0.05; done
echo "qwenfront $*" >> "$LOG"
exit "${FRONT_EXIT:-3}"
"""
SERVE = [
    "--host",
    "0.0.0.0",
    "--port",
    "8000",
    "--model-name",
    "qwen4-35b-a3b-fp8",
    "--max-seq",
    "65536",
    "--mtp",
    "2",
    "--ple-cache-mb",
    "512",
    "--ple-ram",
    "--no-crc",
]
# A fabric address of rank 1 and its IPv4-mapped GID as sysfs writes it.
LOCAL = "192.168.100.12"
LOCAL_GID = "0000:0000:0000:0000:0000:ffff:c0a8:640c"


def _fake(directory: Path, name: str, body: str) -> None:
    path = directory / name
    path.write_text(body)
    path.chmod(0o755)


@dataclass(frozen=True)
class Launch:
    """Runs the rewritten launcher (``launch(*args, env=...)``) and names its fake host paths."""

    run: Callable[..., tuple[subprocess.CompletedProcess[str], list[str]]]
    ckpt: Path
    sysfs: Path
    cache: Path

    def __call__(
        self, *args: str, env: dict[str, str] | None = None
    ) -> tuple[subprocess.CompletedProcess[str], list[str]]:
        return self.run(*args, env=env)


def _rewritten(script: str, tmp_path: Path) -> str:
    """The launcher with its image and host paths moved under ``tmp_path``."""
    for old, new in (
        ("/models/target", str(tmp_path / "ckpt")),
        ("/sys/class/infiniband", str(tmp_path / "sys")),
        ("/opt/qwengb10/COMMIT", str(tmp_path / "COMMIT")),
    ):
        assert old in script
        script = script.replace(old, new)
    return script


@pytest.fixture
def launch(tmp_path: Path) -> Launch:
    ckpt, sysfs = tmp_path / "ckpt", tmp_path / "sys"
    ckpt.mkdir()
    (ckpt / "config.json").write_text('{"model_type": "qwen4"}')
    (ckpt / "model.safetensors.index.json").write_text('{"weight_map": {}}')
    (tmp_path / "COMMIT").write_text(COMMIT + "\n")
    script = _rewritten((ADAPTER / "qwengb10-launch").read_text(), tmp_path)
    wrapper = tmp_path / "qwengb10-launch"
    wrapper.write_text(script)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    _fake(bin_dir, "q4w_convert", FAKE_CONVERT)
    _fake(bin_dir, "qwengb10", FAKE_ENGINE)
    _fake(bin_dir, "qwenfront", FAKE_FRONT)
    log = tmp_path / "log"

    def call(*args: str, env: dict[str, str] | None = None):
        log.write_text("")
        done = subprocess.run(
            ["bash", str(wrapper), *args],
            env={
                "PATH": f"{bin_dir}:{os.environ['PATH']}",
                "LOG": str(log),
                "XDG_CACHE_HOME": str(tmp_path / "cache"),
                "TMPDIR": str(tmp_path),
                **(env or {}),
            },
            capture_output=True,
            text=True,
            check=False,
            timeout=60,
        )
        return done, log.read_text().splitlines()

    return Launch(call, ckpt, sysfs, tmp_path / "cache/qwengb10")


def _gid(sysfs: Path, device: str, index: int, value: str, kind: str) -> None:
    port = sysfs / device / "ports/1"
    (port / "gids").mkdir(parents=True, exist_ok=True)
    (port / "gid_attrs/types").mkdir(parents=True, exist_ok=True)
    (port / "gids" / str(index)).write_text(value + "\n")
    (port / "gid_attrs/types" / str(index)).write_text(kind + "\n")


def test_the_table_mode_is_the_recipe_s(launch) -> None:
    # Without --ple-ram (the creator's BF16 single-Spark mode) the engine reads ple.bin from the cache.
    done, log = launch(*[a for a in SERVE if a != "--ple-ram"])
    assert done.returncode == 1, done.stderr
    assert "--ple-ram" not in log[1]
    assert "--no-crc" in log[1]
    done, log = launch(*SERVE)
    assert "--ple-ram" in log[0 if log[0].startswith("qwengb10") else 1]


def test_one_spark_converts_once_then_runs_the_engine_and_front_end(launch) -> None:
    done, log = launch(*SERVE)
    assert done.returncode == 1, done.stderr
    packs = list(launch.cache.iterdir())
    assert [p.name for p in packs] == [packs[0].name]
    assert packs[0].name.startswith(COMMIT[:12])
    assert packs[0].name.endswith("-tp1-r0")
    pack = packs[0]
    convert, serve, front = log[0], log[1], log[2]
    assert convert == (
        f"q4w_convert --ckpt {launch.ckpt} --out {pack}.partial/model.q4w --ple {pack}.partial/ple.bin"
    )
    assert serve.split()[:2] == ["qwengb10", "serve"]
    for flag in (
        f"--weights {pack}/model.q4w",
        f"--ple {pack}/ple.bin",
        "--ple-ram",
        "--no-crc",
        "--max-seq 65536",
        "--ple-cache-mb 512",
        "--mtp 2",
        "--model-name qwen4-35b-a3b-fp8",
    ):
        assert flag in serve
    assert "--tp-" not in serve
    assert front.split() == [
        "qwenfront",
        "serve",
        "--ckpt",
        str(launch.ckpt),
        "--socket",
        serve.split("--socket ")[1].split()[0],
        "--listen",
        "0.0.0.0:8000",
    ]
    # The front end exited, so the engine was ended too.
    assert "qwengb10 got TERM" in log

    done, log = launch(*SERVE)
    assert not any(line.startswith("q4w_convert") for line in log), (
        "a complete pack is reused"
    )


def test_an_interrupted_conversion_is_redone_and_a_new_checkpoint_gets_its_own_pack(
    launch,
) -> None:
    done, log = launch(*SERVE, env={"CONVERT_DIES": "1"})
    assert done.returncode == 9
    assert [p.name.endswith(".partial") for p in launch.cache.iterdir()] == [True]

    done, log = launch(*SERVE)
    assert log[0].startswith("q4w_convert")
    assert [p.name.endswith(".partial") for p in launch.cache.iterdir()] == [False]

    (launch.ckpt / "config.json").write_text(
        '{"model_type": "qwen4", "quantization_config": {}}'
    )
    done, log = launch(*SERVE)
    assert log[0].startswith("q4w_convert")
    assert len(list(launch.cache.iterdir())) == 2


def test_either_process_exiting_ends_both_and_exits_1(launch) -> None:
    start = time.monotonic()
    done, log = launch(*SERVE, env={"FRONT_EXIT": "0", "ENGINE_SECONDS": "30"})
    assert done.returncode == 1
    assert time.monotonic() - start < 20
    assert "qwengb10 got TERM" in log

    done, log = launch(*SERVE, env={"ENGINE_SECONDS": "0"})
    assert done.returncode == 1


@pytest.mark.parametrize("rank", [0, 1])
def test_two_sparks_map_the_placement_onto_the_tp_flags(launch, rank: int) -> None:
    peers = ["192.168.100.11", LOCAL] if rank == 1 else [LOCAL, "192.168.100.11"]
    # The address also sits at a RoCE v1 index (2): only the RoCE v2 index (3) is the engine's.
    _gid(
        launch.sysfs,
        "rocep1s0f1",
        3,
        "0000:0000:0000:0000:0000:ffff:c0a8:650c",
        "RoCE v2",
    )
    _gid(launch.sysfs, "roceP2p1s0f1", 2, LOCAL_GID, "IB/RoCE v1")
    _gid(launch.sysfs, "roceP2p1s0f1", 3, LOCAL_GID, "RoCE v2")
    env = {
        "VONK_WORLD_SIZE": "2",
        "VONK_RANK": str(rank),
        "VONK_LOCAL_ADDR": LOCAL,
        "VONK_PEER_ADDRS": ",".join(peers),
        "VONK_MASTER_PORT": "29500",
        "NCCL_IB_HCA": "=rocep1s0f1:1,roceP2p1s0f1:1",
    }
    done, log = launch(*SERVE, env=env)
    convert, engine = log[0], log[1]
    assert f"--tp-size 2 --tp-rank {rank}" in convert
    assert f"-tp2-r{rank}" in convert
    tp = engine.split("--tp-dev0 ")[1]
    assert tp.split() == [
        "roceP2p1s0f1",
        "--tp-local-ip0",
        LOCAL,
        "--tp-peer-ip0",
        "192.168.100.11",
        "--tp-gid-index",
        "3",
        "--tp-port",
        "29500",
        "--tp-dev1",
        "rocep1s0f1",
    ]
    if rank == 1:
        assert done.returncode == 0, done.stderr
        assert engine.split()[:2] == ["qwengb10", "worker"]
        for server_only in ("--mtp", "--socket", "--model-name"):
            assert server_only not in engine
        assert not any(line.startswith("qwenfront") for line in log)
    else:
        assert engine.split()[:2] == ["qwengb10", "serve"]
        assert "--model-name qwen4-35b-a3b-fp8" in engine


def test_two_sparks_refuse_when_no_device_holds_the_fabric_address(launch) -> None:
    _gid(launch.sysfs, "rocep1s0f1", 3, LOCAL_GID, "IB/RoCE v1")
    env = {
        "VONK_WORLD_SIZE": "2",
        "VONK_RANK": "1",
        "VONK_LOCAL_ADDR": LOCAL,
        "VONK_PEER_ADDRS": f"192.168.100.11,{LOCAL}",
        "VONK_MASTER_PORT": "29500",
        "NCCL_IB_HCA": "=rocep1s0f1:1",
    }
    done, log = launch(*SERVE, env=env)
    assert done.returncode == 2
    assert "has a RoCE v2 GID for" in done.stderr
    assert log == []


def test_the_entrypoint_runs_the_launcher_under_the_one_peer_watch() -> None:
    entry = (ADAPTER / "qwengb10-serve").read_text()
    assert (
        "exec python3 /opt/vonk/bin/peer_watch.py /opt/vonk/bin/qwengb10-launch"
        in entry
    )
    reference = ROOT / "adapters/deepseek/0xsero-exl3-vllm-dual/peer_watch.py"
    assert (ADAPTER / "peer_watch.py").read_bytes() == reference.read_bytes()


def test_every_qwengb10_recipe_runs_the_creator_s_table_mode_at_its_context() -> None:
    slugs = sorted(
        p.stem for p in (ROOT / "recipes").glob("*.json") if "qwengb10" in p.stem
    )
    assert len(slugs) == 4
    for slug in slugs:
        document = recipe(slug)
        assert document.runtime.engine == "qwengb10"
        arguments = {a.name: a for a in document.runtime.arguments}
        # The creator's modes: the table on NVMe only for BF16 on one Spark (README table).
        on_disk = slug == "qwen4-35b-a3b-blaesus-qwengb10-single"
        assert ("ple-ram" not in arguments) is on_disk
        assert arguments["no-crc"].value is True
        assert arguments["max-seq"].setting == "context_tokens"
        interface = document.interfaces[0]
        assert isinstance(interface, RecipeOpenAIInterface)
        alias = interface.model_aliases[0]
        assert arguments["model-name"].value == alias

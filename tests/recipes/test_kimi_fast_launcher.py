"""knapcio's kimi-fast launcher, run with fake binaries on the recipe's own arguments.

``kimi-fast-launch`` packs this rank's shard once from the read-only checkpoint and drafter (a staging directory renamed
into place; a stop during it ends it at once), passes the start gate and runs kimi-serve with the platform placement
mapped onto ``--peers``/``--verbs``.
"""

import json
import os
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import pytest
from repo_root import ROOT

from vonk_forge_contracts import read_recipe

ADAPTER = ROOT / "adapters/kimi/knapcio-kimi-fast-six"
RECIPE = ROOT / "recipes/kimi-k3-1-pro-exlr8-k1p5-knapcio-kimi-fast-six.json"
ADDRS = [f"192.168.100.{11 + rank}" for rank in range(6)]
# Each fake appends one line to $LOG.
FAKE_PACK = """#!/bin/bash
echo "kimi_pack_v6 $*" >> "$LOG"
while [ $# -gt 0 ]; do case "$1" in --out) out=$2; shift 2 ;; *) shift ;; esac; done
echo shard > "$out"
[ -z "${PACK_DIES:-}" ] || { rm "$out"; exit 9; }
"""
FAKE_SERVE = """#!/bin/bash
echo "kimi-serve $* PACK_DIR=$KIMI_FAST_PACK_DIR MAX_CONCURRENCY=$KIMI_FAST_MAX_CONCURRENCY" >> "$LOG"
[ -z "${SERVE_DIES:-}" ] || exit 7
"""
FAKE_GATE = """import os, sys
with open(os.environ["LOG"], "a") as log:
    log.write("start_gate " + " ".join(sys.argv[1:]) + "\\n")
"""


@dataclass(frozen=True)
class Launch:
    command: Callable[[int, dict[str, str]], tuple[list[str], dict[str, str]]]
    ckpt: Path
    draft: Path
    cache: Path
    log: Path

    def __call__(
        self, rank: int, env: dict[str, str] | None = None
    ) -> tuple[subprocess.CompletedProcess[str], list[str]]:
        argv, environ = self.command(rank, env or {})
        done = subprocess.run(
            argv, env=environ, capture_output=True, text=True, check=False, timeout=60
        )
        return done, self.log.read_text().splitlines()


def _fake(path: Path, body: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body)
    path.chmod(0o755)


def _moved(text: str, moves: dict[str, Path]) -> str:
    """The launcher with each image path replaced by its place under the test's directory."""
    for path, place in moves.items():
        assert path in text
        text = text.replace(path, str(place))
    return text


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
        "VONK_WORLD_SIZE": "6",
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
    _fake(kf / "kimi-serve", FAKE_SERVE)
    gate = tmp_path / "start_gate.py"
    _fake(gate, FAKE_GATE)
    launch_text = (ADAPTER / "kimi-fast-launch").read_text()
    launcher = tmp_path / "kimi-fast-launch"
    launcher.write_text(
        _moved(
            launch_text,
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

    return Launch(command, ckpt, draft, tmp_path / "cache/kimi-fast", log)


def _line(log: list[str], program: str) -> str:
    return next(line for line in log if line.startswith(program + " "))


def test_a_rank_packs_once_then_serves_the_placement(launch) -> None:
    done, log = launch(0)
    assert done.returncode == 0, done.stderr
    pack = launch.cache / "r0"
    assert log[0] == (
        f"kimi_pack_v6 --model {launch.ckpt} --dspark {launch.draft}"
        f" --out {pack}.partial/rank0.kimi --rank 0"
    )
    assert (pack / "rank0.kimi").read_text() == "shard\n"
    assert _line(log, "start_gate open").split()[2:] == [ADDRS[0], "29501"]
    assert _line(log, "start_gate wait").split()[2:] == ["29501", *ADDRS]
    serve = _line(log, "kimi-serve").split()
    flags = dict(zip(serve[1::2], serve[2::2], strict=False))
    assert flags["--peers"] == ",".join(f"{addr}:29500" for addr in ADDRS)
    assert flags["--verbs"] == "rocep1s0f1:3,roceP2p1s0f1"
    assert flags["--rank"] == "0"
    assert flags["--model-id"] == "kimi-k3.1-pro"
    assert flags["--max-model-len"] == "1048576"
    argv = _recipe_argv()
    recipe_flags = dict(zip(argv[::2], argv[1::2], strict=True))
    assert flags["--kv-cache-tokens"] == recipe_flags["--kv-cache-tokens"]
    assert flags["--max-batch-rows"] == "4096"
    assert flags["--spec-len"] == "8"
    assert f"PACK_DIR={pack}" in serve
    assert "MAX_CONCURRENCY=16" in serve

    done, log = launch(0)
    assert done.returncode == 0, done.stderr
    assert not any(line.startswith("kimi_pack_v6") for line in log), (
        "a complete pack is reused"
    )


def test_a_worker_packs_its_own_shard_and_one_device_serves_both_rails(
    launch,
) -> None:
    done, log = launch(4, {"NCCL_IB_HCA": "=rocep1s0f1:1"})
    assert done.returncode == 0, done.stderr
    assert log[0].endswith("/r4.partial/rank4.kimi --rank 4")
    serve = _line(log, "kimi-serve").split()
    flags = dict(zip(serve[1::2], serve[2::2], strict=False))
    assert flags["--rank"] == "4"
    assert flags["--verbs"] == "rocep1s0f1:3,rocep1s0f1"


def test_a_failed_pack_starts_nothing_and_is_redone(launch) -> None:
    done, log = launch(0, {"PACK_DIES": "1"})
    assert done.returncode != 0
    assert not any(line.startswith(("start_gate", "kimi-serve")) for line in log)
    assert not (launch.cache / "r0").exists()

    done, log = launch(0)
    assert done.returncode == 0, done.stderr
    assert log[0].startswith("kimi_pack_v6")


def test_a_worker_whose_serve_fails_keeps_its_pack_and_reuses_it(launch) -> None:
    # A stop of rank 0 ends every worker's serve non-zero; the pack stays valid.
    done, _ = launch(2, {"SERVE_DIES": "1"})
    assert done.returncode == 7
    assert (launch.cache / "r2").is_dir()

    done, log = launch(2)
    assert done.returncode == 0, done.stderr
    assert not any(line.startswith("kimi_pack_v6") for line in log)


@pytest.mark.parametrize(
    "env",
    [
        {"VONK_WORLD_SIZE": "4"},
        {"VONK_LOCAL_ADDR": "10.0.0.9"},
        {"NCCL_IB_HCA": "="},
    ],
    ids=["not-six-sparks", "not-its-own-address", "no-rdma-device"],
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
    shared = ROOT / "adapters/deepseek/bonellisystems-pico-four"
    for name in ("peer_watch.py", "start_gate.py"):
        assert (ADAPTER / name).read_bytes() == (shared / name).read_bytes()

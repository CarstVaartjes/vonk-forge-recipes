"""knapcio's ds41-fast launcher, run with fake binaries on each recipe's own arguments (one, two and four Sparks).

``ds41-fast-launch`` prepares this rank's files once from the read-only checkpoint (the Engram and INT8-head tables of every
rank, of which it keeps its own, then its weight pack and the Engram hash table; a staging directory renamed into place; a
stop during it ends it at once), passes the start gate and runs ds41-serve with the platform placement mapped onto
``--peers``/``--verbs`` and the creator's environment for the Spark count.
"""

import os
import sys
from pathlib import Path

import pytest
from repo_root import ROOT
from test_kimi_fast_launcher import FAKE_GATE, Launch, _fake, _moved

from recipe_tooling.qualification.recipe_source import read_recipe_document
from vonk_forge_contracts import read_recipe

ADAPTER = ROOT / "adapters/deepseek/knapcio-ds41-fast-four"
RECIPES = {
    sparks: ROOT / f"recipes/deepseek-v4-1-flash-1214-knapcio-ds41-fast-{suffix}.json"
    for sparks, suffix in {1: "single", 2: "dual", 4: "four"}.items()
}
ADDRS = [f"192.168.100.{11 + rank}" for rank in range(4)]
# One fake stands for the venv's python: each packer script appends one line to $LOG and writes what the creator's does
# (the aux exporter writes every rank's tables and the manifests; pack_model_1214 writes one rank's file only, with the
# routed experts in a file of their own on one and two ranks).
FAKE_PYTHON = """#!/bin/bash
script=$(basename "$1")
shift
echo "$script $*" >> "$LOG"
while [ $# -gt 0 ]; do
  case "$1" in --out) out=$2; shift 2 ;; --out-dir) dir=$2; shift 2 ;; --world-size) world=$2; shift 2 ;; *) shift ;; esac
done
case "$script" in
  export_aux_tables_1214.py)
    for ((r = 0; r < world; r++)); do
      for f in engram_L1_rank$r.bin engram_L14_rank$r.bin ds41_cert_int8_head_rank$r.bin; do echo table > "$dir/$f"; done
    done
    echo '{}' > "$dir/engram_manifest.json"
    echo '{}' > "$dir/cert_int8_manifest.json"
    ;;
  pack_model_1214.py)
    echo shard > "$out"
    [ "$world" -gt 2 ] || echo experts > "${out%.ds41}.experts.bin"
    [ -z "${PACK_DIES:-}" ] || { rm "$out"; exit 9; }
    ;;
  export_engram_hash_1214.py) echo meta > "$dir/engram_hash_meta_1214.bin" ;;
esac
"""
FAKE_SERVE = """#!/bin/bash
echo "ds41-serve $* ENV $DS41_MAX_SLOTS $DS41_KV_TOKENS $DS41_MAX_MODEL_LEN $DS41_MIN_FREE_MIB $DS41_RANK $DS41_WORLD_SIZE" \
  "$DS41_ENGRAM_SAFETY_FLOOR_MIB $DS41_SPEC_K $DS41_ENGRAM_CACHE_MIB ${DS41_DRIVER_BURST_CAP_US:--}" \
  "${DS41_TP2_AVG_CAP:--}" >> "$LOG"
[ -z "${SERVE_DIES:-}" ] || exit 7
"""


def _recipe_argv(sparks: int) -> list[str]:
    recipe = read_recipe(read_recipe_document(RECIPES[sparks]))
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


def _placement(rank: int, sparks: int = 4) -> dict[str, str]:
    if sparks == 1:
        return {"VONK_WORLD_SIZE": "1", "VONK_RANK": "0"}
    return {
        "VONK_WORLD_SIZE": str(sparks),
        "VONK_RANK": str(rank),
        "VONK_LOCAL_ADDR": ADDRS[rank],
        "VONK_PEER_ADDRS": ",".join(ADDRS[:sparks]),
        "VONK_MASTER_PORT": "29500",
        "NCCL_IB_HCA": "=rocep1s0f1:1,roceP2p1s0f1:1",
        "NCCL_IB_GID_INDEX": "3",
    }


@pytest.fixture
def sparks() -> int:
    return 4


@pytest.fixture
def launch(tmp_path: Path, sparks: int) -> Launch:
    ckpt = tmp_path / "target"
    ckpt.mkdir()
    (ckpt / "tokenizer.json").write_text("{}")
    (ckpt / "model.safetensors.index.json").write_text("{}")
    ds = tmp_path / "ds41-fast"
    _fake(ds / "venv/bin/python", FAKE_PYTHON)
    _fake(ds / "ds41-serve", FAKE_SERVE)
    gate = tmp_path / "start_gate.py"
    _fake(gate, FAKE_GATE)
    launch_text = (ADAPTER / "ds41-fast-launch").read_text()
    launcher = tmp_path / "ds41-fast-launch"
    launcher.write_text(
        _moved(
            launch_text,
            {
                "/models/target": ckpt,
                "/opt/ds41-fast": ds,
                "/opt/vonk/bin/start_gate.py": gate,
            },
        )
    )
    bin_dir = tmp_path / "bin"
    _fake(bin_dir / "python3", f'#!/bin/sh\nexec "{sys.executable}" "$@"\n')
    log = tmp_path / "log"

    def command(rank: int, env: dict[str, str]) -> tuple[list[str], dict[str, str]]:
        log.write_text("")
        return ["bash", str(launcher), *_recipe_argv(sparks)], {
            "PATH": f"{bin_dir}:{os.environ['PATH']}",
            "LOG": str(log),
            "XDG_CACHE_HOME": str(tmp_path / "cache"),
            **_placement(rank, sparks),
            **env,
        }

    # There is no drafter: the model's own draft head is in the checkpoint.
    return Launch(command, ckpt, ckpt, tmp_path / "cache/ds41-fast", log)


def _flags(serve: list[str]) -> dict[str, str]:
    """ds41-serve's valued flags (not --worker, --allow-remote-bind or --vision)."""
    args = [
        arg
        for arg in serve[1 : serve.index("ENV")]
        if arg not in ("--worker", "--allow-remote-bind", "--vision")
    ]
    return dict(zip(args[::2], args[1::2], strict=True))


def _line(log: list[str], program: str) -> str:
    return next(line for line in log if line.startswith(program + " "))


def test_a_rank_prepares_once_then_serves_the_creators_launch(launch) -> None:
    done, log = launch(0)
    assert done.returncode == 0, done.stderr
    pack = launch.cache / "r0"
    staging = f"{pack}.partial"
    ds = launch.ckpt.parent / "ds41-fast"
    assert [line.split()[0] for line in log[:3]] == [
        "export_aux_tables_1214.py",
        "pack_model_1214.py",
        "export_engram_hash_1214.py",
    ]
    assert log[0] == (
        f"export_aux_tables_1214.py --model-dir {launch.ckpt} --world-size 4 --out-dir {staging}"
        " --split-engram --cert-int8"
    )
    assert log[1] == (
        f"pack_model_1214.py --model-dir {launch.ckpt} --world-size 4 --rank 0 --out {staging}/rank0.ds41"
    )
    assert log[2] == (
        f"export_engram_hash_1214.py --tokenizer {launch.ckpt}/tokenizer.json --out-dir {staging}"
    )
    # Only this rank's tables stay, with the hash table, the pack and the creator's two manifests.
    assert sorted(path.name for path in pack.iterdir()) == [
        "cert_int8_manifest.json",
        "ds41_cert_int8_head_rank0.bin",
        "engram_L14_rank0.bin",
        "engram_L1_rank0.bin",
        "engram_hash_meta_1214.bin",
        "engram_manifest.json",
        "rank0.ds41",
    ]
    # The engine takes +1..+3, +6, +7 and +11 above the master port for its rank pairs: the gate is at +4.
    assert _line(log, "start_gate open").split()[2:] == [ADDRS[0], "29504"]
    assert _line(log, "start_gate wait").split()[2:] == ["29504", *ADDRS]
    serve = _line(log, "ds41-serve").split()
    flags = _flags(serve)
    assert flags["--lib"] == f"{ds}/libds41_fast.so"
    assert flags["--pack"] == f"{pack}/rank0.ds41"
    assert flags["--peers"] == ",".join(f"{addr}:29500" for addr in ADDRS)
    assert flags["--verbs"] == "rocep1s0f1:3,roceP2p1s0f1:3"
    assert flags["--rank"] == "0"
    assert flags["--world-size"] == "4"
    assert flags["--max-slots"] == "128"
    assert flags["--tokenizer"] == f"{launch.ckpt}/tokenizer.json"
    assert flags["--bind"] == "0.0.0.0:8199"
    assert "--allow-remote-bind" in serve
    assert "--worker" not in serve
    # DS41_MAX_SLOTS, KV_TOKENS, MAX_MODEL_LEN, MIN_FREE_MIB, RANK, WORLD_SIZE, ENGRAM_SAFETY_FLOOR_MIB, SPEC_K,
    # ENGRAM_CACHE_MIB, DRIVER_BURST_CAP_US, TP2_AVG_CAP (the creator's four-Spark example, with the engine floor 512 MiB
    # above the creator's 3072 watchdog floor).
    assert serve[serve.index("ENV") + 1 :] == (
        [
            "128",
            "20971520",
            "1048576",
            "3584",
            "0",
            "4",
            "4096",
            "5",
            "8192",
            "12000",
            "-",
        ]
    )

    done, log = launch(0)
    assert done.returncode == 0, done.stderr
    assert not any(line.startswith(("export_", "pack_")) for line in log), (
        "complete files are reused"
    )


def test_a_worker_prepares_its_own_share_and_one_device_serves_both_rails(
    launch,
) -> None:
    done, log = launch(3, {"NCCL_IB_HCA": "=rocep1s0f1:1"})
    assert done.returncode == 0, done.stderr
    pack = launch.cache / "r3"
    assert f"--rank 3 --out {pack}.partial/rank3.ds41" in log[1]
    assert sorted(path.name for path in pack.glob("*rank*")) == [
        "ds41_cert_int8_head_rank3.bin",
        "engram_L14_rank3.bin",
        "engram_L1_rank3.bin",
        "rank3.ds41",
    ]
    serve = _line(log, "ds41-serve").split()
    assert "--worker" in serve
    assert "--tokenizer" not in serve
    assert "--bind" not in serve
    assert serve[serve.index("--verbs") + 1] == "rocep1s0f1:3,rocep1s0f1:3"


@pytest.mark.parametrize("sparks", [1])
def test_one_spark_streams_experts_and_needs_no_network(launch) -> None:
    done, log = launch(0)
    assert done.returncode == 0, done.stderr
    assert (launch.cache / "r0/rank0.experts.bin").is_file()
    assert "--world-size 1 --rank 0" in log[1]
    assert not any(line.startswith("start_gate") for line in log)
    serve = _line(log, "ds41-serve").split()
    flags = _flags(serve)
    assert "--peers" not in flags
    assert "--verbs" not in flags
    assert flags["--world-size"] == "1"
    assert flags["--bind"] == "0.0.0.0:8199"
    # The creator's one-Spark example, with the engine floor 512 MiB above the creator's 3072 watchdog floor.
    assert serve[serve.index("ENV") + 1 :] == (
        ["16", "4194304", "1048576", "3584", "0", "1", "3072", "5", "384", "-", "auto"]
    )

    (launch.cache / "r0/rank0.experts.bin").unlink()
    done, log = launch(0)
    assert done.returncode == 0, done.stderr
    assert any(line.startswith("pack_model_1214.py") for line in log), (
        "a pack without its experts file is prepared again"
    )


@pytest.mark.parametrize("sparks", [2])
def test_two_sparks_link_and_keep_their_own_experts(launch) -> None:
    done, log = launch(1)
    assert done.returncode == 0, done.stderr
    assert sorted(path.name for path in (launch.cache / "r1").glob("*rank*")) == [
        "ds41_cert_int8_head_rank1.bin",
        "engram_L14_rank1.bin",
        "engram_L1_rank1.bin",
        "rank1.ds41",
        "rank1.experts.bin",
    ]
    assert _line(log, "start_gate wait").split()[2:] == ["29504", *ADDRS[:2]]
    serve = _line(log, "ds41-serve").split()
    assert "--worker" in serve
    assert serve[serve.index("--world-size") + 1] == "2"
    assert serve[serve.index("--peers") + 1] == ",".join(
        f"{addr}:29500" for addr in ADDRS[:2]
    )
    assert serve[-1] == "auto"


def test_a_pack_missing_a_file_is_prepared_again(launch) -> None:
    done, _ = launch(0)
    assert done.returncode == 0, done.stderr
    (launch.cache / "r0/ds41_cert_int8_head_rank0.bin").unlink()

    done, log = launch(0)
    assert done.returncode == 0, done.stderr
    assert log[0].startswith("export_aux_tables_1214.py")
    assert (launch.cache / "r0/ds41_cert_int8_head_rank0.bin").is_file()


def test_a_failed_pack_starts_nothing_and_is_redone(launch) -> None:
    done, log = launch(0, {"PACK_DIES": "1"})
    assert done.returncode != 0
    assert not any(line.startswith(("start_gate", "ds41-serve")) for line in log)
    assert not (launch.cache / "r0").exists()

    done, log = launch(0)
    assert done.returncode == 0, done.stderr
    assert log[0].startswith("export_aux_tables_1214.py")


def test_a_worker_whose_serve_fails_keeps_its_files_and_reuses_them(launch) -> None:
    # A stop of rank 0 ends every worker's serve non-zero; the prepared files stay valid.
    done, _ = launch(2, {"SERVE_DIES": "1"})
    assert done.returncode == 7
    assert (launch.cache / "r2/rank2.ds41").is_file()

    done, log = launch(2)
    assert done.returncode == 0, done.stderr
    assert not any(line.startswith(("export_", "pack_")) for line in log)


@pytest.mark.parametrize(
    "env",
    [
        {"VONK_WORLD_SIZE": ""},
        {"VONK_WORLD_SIZE": "6"},
        {"VONK_LOCAL_ADDR": "10.0.0.9"},
        {"NCCL_IB_HCA": "="},
    ],
    ids=[
        "no-spark-count",
        "six-sparks",
        "not-its-own-address",
        "no-rdma-device",
    ],
)
def test_it_refuses_a_placement_it_cannot_run(launch, env: dict[str, str]) -> None:
    done, log = launch(1, env)
    assert done.returncode == 2
    assert log == []


def test_the_image_runs_the_launcher_under_the_shared_watchdog_and_gate() -> None:
    serve = (ADAPTER / "ds41-fast-serve").read_text()
    assert (
        "exec python3 /opt/vonk/bin/peer_watch.py /opt/vonk/bin/ds41-fast-launch"
        in serve
    )

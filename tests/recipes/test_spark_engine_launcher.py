"""fly9i's spark-engine launchers, run with a fake release tree on the recipes' own arguments.

``spark-engine-launch`` writes the creator's spark.env into the cache, prepares a DeepSeek rank's shard and Engram
hash once (staging renamed into place), passes the start gate, and execs the creator's rank script on a worker; rank 0
runs its rank script and front end (pure-Rust ``ds41-http`` on v0.4.6, ``ds41_server.py`` / ``openai_server.py`` on
v0.3.32) and writes start-ds41.sh's ready file; Qwen4 overlay recipes are assembled with the creator's script,
symbolic links standing in for its hard links; one Spark runs start-qwen.sh and stops when the engine or front end it
started ends.
"""

import os
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import pytest
from repo_root import ROOT

from recipe_tooling.qualification.documents import recipe

ADDRS = ["192.168.100.11", "192.168.100.12", "192.168.100.13"]
# Each fake appends one line to $LOG.
FAKE_ENGINE = """#!/bin/bash
if [ "$1" = ds41-http ]; then
  ready=''
  args=("$@")
  for ((i = 0; i < ${#args[@]}; i++)); do
    if [ "${args[$i]}" = --ready-file ]; then ready=${args[$((i + 1))]}; fi
  done
  while [ ! -f "$ready" ]; do sleep 0.05; done
  echo "spark-engine $* ready=$(cat "$ready")" >> "$LOG"
  exit 0
fi
echo "spark-engine $*" >> "$LOG"
case "$1" in
  ds41-shard) mkdir -p "$3" ;;
  ds41-shard-mtp) if [ -n "${MTP_DIES:-}" ]; then echo '{}' > "$3/mtp.partial"; exit 9; fi ;;
  ds41-shard-pack) [ -z "${PACK_DIES:-}" ] || exit 9; echo '{}' > "$2/model.safetensors.index.json" ;;
esac
"""
FAKE_S2 = """#!/bin/bash
echo "ds41_experts_s2 $*" >> "$LOG"
echo '{}' > "$1/experts_mx_s2.json"
"""
FAKE_ENGRAM = """import sys
with open(__import__("os").environ["LOG"], "a") as log:
    log.write("export_engram " + " ".join(sys.argv[1:]) + "\\n")
open(sys.argv[sys.argv.index("--out") + 1], "w").write("{}")
"""
FAKE_RANK = """#!/bin/bash
echo "$(basename "$0") $*" >> "$LOG"
[ "$1" != 0 ] || { echo "[ds41-serve] ready on $2 (max context 1048576)"; sleep 5; }
"""
FAKE_STOP = """#!/bin/bash
if [ $# -gt 0 ]; then
  echo "$(basename "$0") $*" >> "$LOG"
else
  echo "$(basename "$0")" >> "$LOG"
fi
"""
# start-qwen.sh (v0.4.6, Qwen3.8) and start-qwen4.sh (v0.5+, Qwen4) leave the engine and front end running and record
# their pids; here the front end has already ended.
FAKE_START_QWEN = """#!/bin/bash
echo "start-qwen.sh $*" >> "$LOG"
sleep 3 </dev/null >/dev/null 2>&1 &
echo $! > "$RUN/spark-$1-engine.pid"
true &
echo $! > "$RUN/spark-$1-front.pid"
"""
FAKE_START_QWEN4 = """#!/bin/bash
echo "start-qwen4.sh" >> "$LOG"
sleep 3 </dev/null >/dev/null 2>&1 &
echo $! > "$RUN/spark-qwen4-engine.pid"
true &
echo $! > "$RUN/spark-qwen4-front.pid"
"""
FAKE_GATE = """import os, sys
with open(os.environ["LOG"], "a") as log:
    log.write("start_gate " + " ".join(sys.argv[1:]) + "\\n")
"""
# The creator's qwen4_assemble_recipe.py links each input with os.link (shutil.copy2 with --copy).
FAKE_ASSEMBLE = """import os, sys
off, trunk, x6, recipe, out = sys.argv[1:6]
os.makedirs(out)
for src in (os.path.join(off, "config.json"), os.path.join(trunk, "model-exl3-00001-of-00001.safetensors")):
    os.link(src, os.path.join(out, os.path.basename(src)))
with open(os.environ["LOG"], "a") as log:
    log.write("assemble " + " ".join(sys.argv[1:]) + "\\n")
"""


@dataclass(frozen=True)
class Launch:
    command: Callable[[str, int, dict[str, str]], tuple[list[str], dict[str, str]]]
    cache: Path
    mounts: Path
    log: Path

    def __call__(
        self, recipe: str, rank: int = 0, env: dict[str, str] | None = None
    ) -> tuple[subprocess.CompletedProcess[str], list[str]]:
        argv, environ = self.command(recipe, rank, env or {})
        done = subprocess.run(
            argv, env=environ, capture_output=True, text=True, check=False, timeout=60
        )
        return done, self.log.read_text().splitlines()

    def spark_env(self) -> dict[str, str]:
        lines = (self.cache / "spark.env").read_text().splitlines()
        return dict(line.split("=", 1) for line in lines)


def _fake(path: Path, body: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body)
    path.chmod(0o755)


def _moved(text: str, moves: dict[str, Path | str]) -> str:
    """The launcher with each image path replaced by its place under the test's directory."""
    for path, place in moves.items():
        assert path in text
        text = text.replace(path, str(place))
    return text


def _recipe_argv(slug: str) -> list[str]:
    runtime = recipe(slug).runtime
    assert runtime.entrypoint == ["/opt/vonk/bin/spark-engine-serve"]
    authored = [
        part for a in runtime.arguments for part in (f"--{a.name}", str(a.value))
    ]
    return [*authored, "--host", "0.0.0.0"]  # the Controller adds the bind


def _placement(world: int, rank: int) -> dict[str, str]:
    return {
        "VONK_WORLD_SIZE": str(world),
        "VONK_RANK": str(rank),
        "VONK_LOCAL_ADDR": ADDRS[rank],
        "VONK_MASTER_ADDR": ADDRS[0],
        "VONK_PEER_ADDRS": ",".join(ADDRS[:world]),
        "VONK_MASTER_PORT": "29500",
        "NCCL_IB_HCA": "=rocep1s0f1:1,roceP2p1s0f1:1",
        "NCCL_IB_GID_INDEX": "3",
    }


@pytest.fixture
def launch(tmp_path: Path) -> Launch:
    home = tmp_path / "spark-engine"
    _fake(home / ".venv/bin/python", f'#!/bin/sh\nexec "{sys.executable}" "$@"\n')
    _fake(home / "bin/spark-engine", FAKE_ENGINE)
    _fake(home / "bin/ds41_experts_s2", FAKE_S2)
    _fake(home / "scripts/env.sh", "")
    _fake(home / "scripts/qwen4_assemble_recipe.py", FAKE_ASSEMBLE)
    _fake(home / "reference/ds41/export_engram.py", FAKE_ENGRAM)
    for name in ("ds41-rank.sh", "glm-rank.sh"):
        _fake(home / "engine-rs/serve" / name, FAKE_RANK)
    _fake(home / "engine-rs/serve/start-qwen.sh", FAKE_START_QWEN)
    _fake(home / "engine-rs/serve/start-qwen4.sh", FAKE_START_QWEN4)
    for name in ("stop-ds41.sh", "stop-glm.sh", "stop-qwen.sh", "stop-qwen4.sh"):
        _fake(home / "engine-rs/serve" / name, FAKE_STOP)
    gate = tmp_path / "start_gate.py"
    _fake(gate, FAKE_GATE)
    mounts = tmp_path / "mnt"
    for path in (
        "target/config.json",
        "overlay-6bit/E6AH/model-exl3-00001-of-00001.safetensors",
    ):
        (mounts / path).parent.mkdir(parents=True, exist_ok=True)
        (mounts / path).write_text(path)
    run = tmp_path / "run"
    run.mkdir()
    bin_dir = tmp_path / "bin"
    _fake(bin_dir / "python3", f'#!/bin/sh\nexec "{sys.executable}" "$@"\n')
    log = tmp_path / "log"

    def command(
        slug: str, rank: int, env: dict[str, str]
    ) -> tuple[list[str], dict[str, str]]:
        log.write_text("")
        definition = recipe(slug)
        adapter = ROOT / definition.execution.build.context.path
        launch_text = (adapter / "spark-engine-launch").read_text()
        launcher = tmp_path / f"{adapter.name}-launch"
        world = definition.topology.node_count
        moves: dict[str, Path | str] = {
            # First: the places below are under the system temp directory (/tmp on Linux).
            "/tmp/": f"{run}/",
            "/opt/spark-engine": home,
            "/models/": f"{mounts}/",
        }
        if world > 1:
            moves["/opt/vonk/bin/start_gate.py"] = gate
        launcher.write_text(_moved(launch_text, moves))
        return ["bash", str(launcher), *_recipe_argv(slug)], {
            "PATH": f"{bin_dir}:{os.environ['PATH']}",
            "LOG": str(log),
            "XDG_CACHE_HOME": str(tmp_path / "cache"),
            "RUN": str(run),
            **(_placement(world, rank) if world > 1 else {}),
            **env,
        }

    return Launch(command, tmp_path / "cache/spark-engine", mounts, log)


DS41_DUAL = "deepseek-v4-1-flash-1214-fly9i-spark-engine-dual"
DS41_TRIPLE = "deepseek-v4-1-flash-1214-fly9i-spark-engine-triple"
GLM_DUAL = "glm-5-3-flash-exl3-tr3-4bpw-fly9i-spark-engine-dual"


def test_a_tp2_worker_prepares_its_shard_once_then_runs_the_creators_rank_script(
    launch,
) -> None:
    done, log = launch(DS41_DUAL, 1)
    assert done.returncode == 0, done.stderr
    staging = launch.cache / "ds41-tp2/.rank1.partial"
    target = launch.mounts / "target"
    assert log[:6] == [
        f"spark-engine ds41-shard {target} {staging} 1 2",
        f"spark-engine ds41-shard-mtp {target} {staging} 1 2",
        f"spark-engine ds41-shard-pack {staging}",
        f"spark-engine ds41-shard-experts-mx {staging}",
        f"ds41_experts_s2 {staging}",
        f"export_engram --ckpt {target} --out {launch.cache}/ds41-engram-hash.json.tmp",
    ]
    assert (launch.cache / "ds41-tp2/rank1/experts_mx_s2.json").exists()
    # The gate's open side runs in the background, so its line may come later.
    assert sorted(log[6:]) == [
        f"ds41-rank.sh 1 {launch.cache.parent.parent}/run/spark-ds41-unused.sock {ADDRS[0]} 2",
        f"start_gate open {ADDRS[1]} 29501",
        f"start_gate wait 29501 {ADDRS[0]} {ADDRS[1]}",
    ]
    settings = launch.spark_env()
    assert settings["SPARK_TP_WORLD"] == "2"
    assert settings["DS41_SHARDS_TP2"] == f"{launch.cache}/ds41-tp2"
    assert settings["SPARK_MASTER_PORT"] == "29500"
    assert settings["DS41_MASTER_PORT"] == "29500"
    assert settings["DS41_PCACHE_DIR"] == f"{launch.cache}/ds41-prefix-cache"
    assert not any(name.startswith("NCCL_") for name in settings)

    done, log = launch(DS41_DUAL, 1)
    assert done.returncode == 0, done.stderr
    assert sorted(line.split()[0] for line in log) == [
        "ds41-rank.sh",
        "start_gate",
        "start_gate",
    ], "a prepared shard and hash are reused"


def test_a_failed_preparation_starts_nothing_and_is_redone(launch) -> None:
    done, log = launch(DS41_TRIPLE, 2, {"PACK_DIES": "1"})
    assert done.returncode != 0
    assert not any(line.startswith(("start_gate", "ds41-rank.sh")) for line in log)
    assert not (launch.cache / "ds41-tp3/rank2").exists()

    done, log = launch(DS41_TRIPLE, 2)
    assert done.returncode == 0, done.stderr
    assert log[0].startswith("spark-engine ds41-shard ")
    assert "ds41-shard-experts-mx" not in " ".join(log), (
        "TP3 keeps every expert in memory"
    )


def test_an_earlier_preparation_failure_with_partial_file_fails_the_start(
    launch,
) -> None:
    done, log = launch(DS41_TRIPLE, 2, {"MTP_DIES": "1"})
    assert done.returncode == 9
    assert (launch.cache / "ds41-tp3/.rank2.partial/mtp.partial").exists()
    assert not any("ds41-shard-pack" in line for line in log)
    assert not any(line.startswith(("start_gate", "ds41-rank.sh")) for line in log)
    assert not (launch.cache / "ds41-tp3/rank2").exists()


def test_rank_0_writes_the_ready_file_from_the_engine_and_stops_when_the_front_end_ends(
    launch,
) -> None:
    (launch.cache / "ds41-tp3/rank0").mkdir(parents=True)
    (launch.cache / "ds41-tp3/rank0/model.safetensors.index.json").write_text("{}")
    (launch.cache / "ds41-engram-hash.json").write_text("{}")
    done, log = launch(DS41_TRIPLE, 0)
    assert done.returncode == 1
    front = next(line for line in log if line.startswith("spark-engine ds41-http"))
    assert "--port 8888" in front
    assert front.endswith("ready=1048576")
    assert launch.spark_env()["SPARK_TP_WORLD"] == "3"
    assert log[-1].strip() == "stop-ds41.sh"


def test_tp2_rank_0_starts_ds41_http_with_tp2_world_settings(
    launch,
) -> None:
    (launch.cache / "ds41-tp2/rank0").mkdir(parents=True)
    (launch.cache / "ds41-tp2/rank0/experts_mx_s2.json").write_text("{}")
    (launch.cache / "ds41-engram-hash.json").write_text("{}")
    done, log = launch(DS41_DUAL, 0)
    assert done.returncode == 1
    front = next(line for line in log if line.startswith("spark-engine ds41-http"))
    assert "--port 8888" in front
    assert front.endswith("ready=1048576")
    assert launch.spark_env()["SPARK_TP_WORLD"] == "2"


@pytest.mark.parametrize(
    ("hca", "devices"),
    [
        (
            "=rocep1s0f1:1,roceP2p1s0f1:1",
            {"GLM53_RDMA_AR_DEV": "rocep1s0f1", "GLM53_RDMA_AR_DEV1": "roceP2p1s0f1"},
        ),
        (
            "=rocep1s0f1:1",
            {"GLM53_RDMA_AR_DEV": "rocep1s0f1", "GLM53_RDMA_AR_DUAL": "0"},
        ),
    ],
    ids=["two-rails", "one-rail"],
)
def test_a_glm_worker_gets_the_platform_devices_for_its_rdma_all_reduce(
    launch, hca: str, devices: dict[str, str]
) -> None:
    done, log = launch(GLM_DUAL, 1, {"NCCL_IB_HCA": hca})
    assert done.returncode == 0, done.stderr
    assert log == [
        f"glm-rank.sh 1 {launch.cache.parent.parent}/run/spark-glm.sock 2 {ADDRS[0]}"
    ]
    settings = launch.spark_env()
    assert {
        k: v for k, v in settings.items() if k.startswith("GLM53_RDMA_AR")
    } == devices
    assert settings["GLM_MASTER_PORT"] == "29500"
    assert settings["GLM53_PCACHE_DIR"] == f"{launch.cache}/prefix-cache"


def test_an_overlay_recipe_is_assembled_with_symbolic_links(launch) -> None:
    done, log = launch("qwen4-35b-a3b-fp8-e6ah-x6-fly9i-spark-engine-single")
    assert done.returncode == 1  # the fake front end has ended
    assert log[1:] == ["start-qwen4.sh", "stop-qwen4.sh"]
    assembled = launch.cache / "Qwen4-35B-A3B-FP8-E6AH-X6"
    overlay = launch.mounts / "overlay-6bit"
    assert log[0] == (
        f"assemble {launch.mounts}/target {overlay}/E6AH {overlay}/X6 {overlay}/E6AH-X6 {assembled}"
    )
    assert (assembled / "config.json").is_symlink()
    assert (assembled / "config.json").read_text() == "target/config.json"
    settings = launch.spark_env()
    assert settings["QWEN4_MODEL"] == str(assembled)
    home = launch.cache.parent.parent / "spark-engine"
    assert settings["SPARK_BIN"] == f"{home}/bin/spark-engine"
    assert settings["SPARK_PYTHON"] == f"{home}/.venv/bin/python"
    # The creator's start-qwen4.sh defaults the asset directory and Qwen4 switches; the launcher leaves them alone.
    for defaulted in (
        "QWEN_ASSETS",
        "QWEN4_ASSETS",
        "QWEN4_MODEL_NAME",
        "QWEN4_PLE_NVME",
        "QWEN_MEMGUARD_GIB",
    ):
        assert defaulted not in settings


@pytest.mark.parametrize(
    "env",
    [{"VONK_WORLD_SIZE": "3"}, {"VONK_PEER_ADDRS": ADDRS[0]}, {"NCCL_IB_HCA": "="}],
    ids=["wrong-spark-count", "peers-not-the-world", "no-rdma-device"],
)
def test_it_refuses_a_placement_it_cannot_run(launch, env: dict[str, str]) -> None:
    done, log = launch(GLM_DUAL, 1, env)
    assert done.returncode == 2
    assert log == []


def test_one_spark_runs_start_qwen_and_stops_when_its_engine_or_front_end_ends(
    launch,
) -> None:
    done, log = launch("qwen4-35b-a3b-fp8-fly9i-spark-engine-single")
    assert done.returncode == 1
    assert log == ["start-qwen4.sh", "stop-qwen4.sh"]


def test_qwen38_stays_on_v04_start_qwen(launch) -> None:
    done, log = launch("qwen3-8-flash-next-exl3-4-05bpw-fly9i-spark-engine-single")
    assert done.returncode == 1
    assert log == ["start-qwen.sh qwen", "stop-qwen.sh qwen"]


def test_the_qwen_v05_launcher_refuses_a_multi_spark_placement(launch) -> None:
    done, log = launch(
        "qwen4-35b-a3b-fp8-e6ah-x6-fly9i-spark-engine-single",
        env={"VONK_WORLD_SIZE": "2"},
    )
    assert done.returncode == 2
    assert log == []

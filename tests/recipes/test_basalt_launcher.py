"""bonellisystems' Basalt DP=4 launcher: the PLE splice cache and the placement, run with fake binaries.

``basalt-launch`` splices the Q8_0 PLE pack once per installation into a staging directory it renames into place
(the pack keeps the kit's file name, which names the backend model), runs one engine per rank on its fabric address
at the kit's worker port with the recipe's engine flags unchanged, and on rank 0 starts the kit's default front door
(the C++ router, delegating to the Python router as its loopback sidecar) only once every rank's engine reports
loaded, with every rank as a backend; it exits 1 when a rank does not load in time or when its engine or a router
exits.
"""

import os
import subprocess
import time
from pathlib import Path

import pytest
from repo_root import ROOT

ADAPTER = ROOT / "adapters/qwen/bonellisystems-qwen4-basalt-four"
PACK = "Qwen4-35B-A3B-NVFP4-Q8PLE-Spark.basalt"
ADDRS = ["10.0.0.1", "10.0.0.2", "10.0.0.3", "10.0.0.4"]
SERVE = [
    "--host",
    "0.0.0.0",
    "--port",
    "8888",
    "--model-name",
    "qwen4-35b-a3b",
    "--max-context",
    "1048576",
    "--max-running",
    "48",
    "--mmap-experts",
]
# Each fake appends its argv (one line) to $LOG.
FAKE_PYTHON = """#!/bin/bash
echo "splice $*" >> "$LOG"
while [ $# -gt 0 ]; do case "$1" in --out) out=$2; shift 2 ;; *) shift ;; esac; done
echo pack > "$out"
"""
FAKE_ENGINE = """#!/bin/bash
# TERM may land between forking the sleep and any variable that names it: kill the job list, never an assignment.
trap 'echo "engine got TERM" >> "$LOG"; kill $(jobs -p) 2>/dev/null; exit 0' TERM
echo "engine $*" >> "$LOG"
sleep "${ENGINE_SECONDS:-30}" &
wait
"""
# /health of every address but $NOT_LOADED reports loaded.
FAKE_CURL = """#!/bin/bash
url=${@: -1}
case "$url" in *"${NOT_LOADED:-none}"*) echo '{"loaded": false}' ;; *) echo '{"status": "ok", "loaded": true}' ;; esac
"""
FAKE_ROUTER = """#!/bin/bash
echo "router alias=$QWEN4_MODEL_ALIAS backend=$QWEN4_BACKEND_MODEL $*" >> "$LOG"
exec sleep 30
"""
# The C++ router logs once the Python sidecar has, then exits.
FAKE_ROUTER_CPP = """#!/bin/bash
until grep -q '^router ' "$LOG"; do sleep 0.05; done
echo "cpp alias=$QWEN4_MODEL_ALIAS backend=$QWEN4_BACKEND_MODEL $*" >> "$LOG"
exit 3
"""


def _fake(path: Path, body: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body)
    path.chmod(0o755)


def _rewritten(script: str, tmp_path: Path, load_wait_s: int = 0) -> str:
    """The launcher with its image and mount paths moved under ``tmp_path`` and no load wait."""
    for old, new in (
        ("/opt/basalt", str(tmp_path / "basalt")),
        ("/opt/kit", str(tmp_path / "kit")),
        ("/models/", f"{tmp_path / 'mounts'}/"),
        ("LOAD_WAIT_S=1800", f"LOAD_WAIT_S={load_wait_s}"),
    ):
        assert old in script
        script = script.replace(old, new)
    return script


@pytest.fixture
def launch(tmp_path: Path):
    mounts = tmp_path / "mounts"
    (mounts / "basalt").mkdir(parents=True)
    (mounts / "basalt/Qwen4-35B-A3B-NVFP4.basalt").write_text("source")
    (mounts / "fp8").mkdir()
    (mounts / "fp8/config.json").write_text("{}")
    _fake(tmp_path / "basalt/.venv/bin/python", FAKE_PYTHON)
    _fake(tmp_path / "bin/basalt.spark_dp1_opt", FAKE_ENGINE)
    _fake(tmp_path / "bin/curl", FAKE_CURL)
    _fake(tmp_path / "bin/python3", FAKE_ROUTER)
    _fake(tmp_path / "kit/router-cpp/qwen4_router_cpp", FAKE_ROUTER_CPP)
    wrapper = tmp_path / "basalt-launch"
    launcher = (ADAPTER / "basalt-launch").read_text()
    log = tmp_path / "log"

    def run(
        rank: int,
        env: dict[str, str] | None = None,
        args: list[str] = SERVE,
        load_wait_s: int = 0,
    ) -> tuple[int, list[str]]:
        wrapper.write_text(_rewritten(launcher, tmp_path, load_wait_s))
        log.write_text("")
        result = subprocess.run(
            ["bash", str(wrapper), *args],
            env={
                "PATH": f"{tmp_path / 'bin'}:{os.environ['PATH']}",
                "LOG": str(log),
                "XDG_CACHE_HOME": str(tmp_path / "cache"),
                "VONK_WORLD_SIZE": "4",
                "VONK_RANK": str(rank),
                "VONK_LOCAL_ADDR": ADDRS[rank],
                "VONK_PEER_ADDRS": ",".join(ADDRS),
                **(env or {}),
            },
            # No pipes: a stray child of a fake can then never hold the run open past the launcher's exit.
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=20,
            check=False,
        )
        return result.returncode, log.read_text().splitlines()

    return run


def test_worker_splices_once_and_runs_its_engine(launch, tmp_path: Path) -> None:
    cache = tmp_path / "cache/basalt-q8ple"  # the launcher's XDG_CACHE_HOME splice dir
    _, lines = launch(2, env={"ENGINE_SECONDS": "0"})
    pack = cache / "pack" / PACK
    assert pack.read_text() == "pack\n"
    assert not (cache / "pack.partial").exists()
    assert lines[0].startswith("splice ")
    assert f"--out {cache}/pack.partial/{PACK}" in lines[0]
    assert lines[1] == (
        f"engine serve {pack} --host {ADDRS[2]} --port 8091 --max-context 1048576 --max-running 48 --mmap-experts"
    )
    assert not any(line.startswith("router") for line in lines)

    _, again = launch(2, env={"ENGINE_SECONDS": "0"})
    assert not any(line.startswith("splice") for line in again)


def test_rank0_starts_both_routers_over_every_rank_once_all_are_loaded(launch) -> None:
    code, lines = launch(0)
    # The C++ router exited, so the engine and the sidecar end and the group restarts.
    assert code == 1
    backends = ",".join(f"http://{a}:8091" for a in ADDRS)
    env = f"alias=qwen4-35b-a3b backend={PACK.removesuffix('.basalt')}"
    sidecar = next(line for line in lines if line.startswith("router "))
    assert sidecar.startswith(f"router {env} ")
    assert f"--host 127.0.0.1 --port 8085 --backends {backends} " in sidecar
    front = next(line for line in lines if line.startswith("cpp "))
    assert front == (
        f"cpp {env} --host 0.0.0.0 --port 8888 --backends {backends} "
        "--fallback-py-url http://127.0.0.1:8085 --max-per-backend 112 --pool-size 512 --workers 8"
    )
    assert "engine got TERM" in lines


# Real pgrep -P lists the pin helper itself (a child of serve.server after the exec) before the engine: the fake does
# too, naming the helper as the parent of the command substitution that calls it.
FAKE_PGREP = """#!/bin/bash
if [ "$1" = -P ]; then
  sub=$PPID
  helper=$(ps -o ppid= -p "$sub" | tr -d ' ')
  echo "$helper"
  echo 222
else
  echo 111
fi
"""


def _twenty_cores(tmp_path: Path, taskset: str) -> None:
    _fake(tmp_path / "bin/nproc", "#!/bin/bash\necho 20\n")
    _fake(tmp_path / "bin/pgrep", FAKE_PGREP)
    _fake(tmp_path / "bin/taskset", taskset)


def test_worker_pins_serve_and_engine_to_the_kits_split_cores(
    launch, tmp_path: Path
) -> None:
    _twenty_cores(tmp_path, '#!/bin/bash\necho "taskset $*" >> "$LOG"\n')
    code, lines = launch(2, env={"ENGINE_SECONDS": "1"})
    assert code == 0
    assert [line for line in lines if line.startswith("taskset")] == [
        "taskset -apc 5-9,15-19 222",
        "taskset -apc 0-4,10-14 111",
    ]


def test_a_failing_router_pin_does_not_fail_the_launch(launch, tmp_path: Path) -> None:
    _twenty_cores(tmp_path, "#!/bin/bash\nexit 1\n")
    code, lines = launch(0)
    assert code == 1  # the fake C++ router exits, as in the routers test
    assert any(line.startswith("cpp ") for line in lines)


def test_rank0_ends_promptly_when_its_engine_exits_while_the_pin_helper_waits(
    launch, tmp_path: Path
) -> None:
    _twenty_cores(tmp_path, "#!/bin/bash\nexit 0\n")
    started = time.monotonic()
    code, lines = launch(
        0, env={"NOT_LOADED": ADDRS[0], "ENGINE_SECONDS": "0"}, load_wait_s=10
    )
    assert code == 1
    assert time.monotonic() - started < 8
    assert not any(line.startswith("router") for line in lines)


def test_rank0_restarts_the_group_when_a_rank_does_not_load(launch) -> None:
    code, lines = launch(0, env={"NOT_LOADED": ADDRS[3]})
    assert code == 1
    assert not any(line.startswith("router") for line in lines)
    assert "engine got TERM" in lines

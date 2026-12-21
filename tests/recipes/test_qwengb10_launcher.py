"""blaesus/qwengb10's launcher: the PLE mode, the conversion cache and the placement, run with fake binaries.

``qwengb10-launch`` passes the recipe's PLE mode (``--ple-ram`` or the table on NVMe) and always ``--no-crc``, converts
the read-only checkpoint once per rank into a staging directory it renames into place (a stop during the conversion
ends it at once), starts ``qwengb10 serve`` and ``qwenfront`` on rank 0 (ending both when either exits) and
``qwengb10 worker`` on rank 1, and maps the platform placement (the fabric device first in ``NCCL_IB_HCA``,
``NCCL_IB_GID_INDEX``) onto the engine's ``--tp-*`` flags. The image build's ``patch-image-sources.py`` removes the
front end's local-file image sources.
"""

import os
import signal
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import pytest
from repo_root import ROOT

ADAPTER = ROOT / "adapters/qwen/blaesus-qwengb10"
# Each fake appends its argv (one line) to $LOG and acts on its own variables.
FAKE_CONVERT = """#!/bin/bash
echo "q4w_convert $*" >> "$LOG"
while [ $# -gt 0 ]; do
  case "$1" in --out) out=$2; shift 2 ;; --ple) ple=$2; shift 2 ;; *) shift ;; esac
done
echo weights > "$out"
[ -z "${CONVERT_DIES:-}" ] || exit 9
[ -z "${CONVERT_HANGS:-}" ] || exec sleep 60
echo table > "$ple"
"""
FAKE_ENGINE = """#!/bin/bash
trap 'echo "qwengb10 got TERM" >> "$LOG"; kill $(jobs -p) 2>/dev/null; exit 0' TERM
echo "qwengb10 $*" >> "$LOG"
[ "$1" = worker ] && exit 0
sleep "${ENGINE_SECONDS:-30}" &
wait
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
LOCAL = "192.168.100.12"
PEER = "192.168.100.11"


@dataclass(frozen=True)
class Launch:
    """Runs the rewritten launcher (``launch(*args, env=...)``) and names its fake paths."""

    run: Callable[..., tuple[subprocess.CompletedProcess[str], list[str]]]
    command: Callable[..., tuple[list[str], dict[str, str]]]
    ckpt: Path
    cache: Path
    log: Path

    def __call__(
        self, *args: str, env: dict[str, str] | None = None
    ) -> tuple[subprocess.CompletedProcess[str], list[str]]:
        return self.run(*args, env=env)


def _fake(directory: Path, name: str, body: str) -> None:
    path = directory / name
    path.write_text(body)
    path.chmod(0o755)


def _rewritten(script: str, tmp_path: Path) -> str:
    """The launcher with the model mount moved under ``tmp_path``."""
    assert "/models/target" in script
    return script.replace("/models/target", str(tmp_path / "ckpt"))


@pytest.fixture
def launch(tmp_path: Path) -> Launch:
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    (ckpt / "config.json").write_text('{"model_type": "qwen4"}')
    script = _rewritten((ADAPTER / "qwengb10-launch").read_text(), tmp_path)
    wrapper = tmp_path / "qwengb10-launch"
    wrapper.write_text(script)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    _fake(bin_dir, "q4w_convert", FAKE_CONVERT)
    _fake(bin_dir, "qwengb10", FAKE_ENGINE)
    _fake(bin_dir, "qwenfront", FAKE_FRONT)
    log = tmp_path / "log"

    def command(*args: str, env: dict[str, str] | None = None):
        log.write_text("")
        return ["bash", str(wrapper), *args], {
            "PATH": f"{bin_dir}:{os.environ['PATH']}",
            "LOG": str(log),
            "XDG_CACHE_HOME": str(tmp_path / "cache"),
            "TMPDIR": str(tmp_path),
            **(env or {}),
        }

    def call(*args: str, env: dict[str, str] | None = None):
        argv, environ = command(*args, env=env)
        done = subprocess.run(
            argv, env=environ, capture_output=True, text=True, check=False, timeout=60
        )
        return done, log.read_text().splitlines()

    return Launch(call, command, ckpt, tmp_path / "cache/qwengb10", log)


def _two_sparks(rank: int) -> dict[str, str]:
    """The placement the platform helper exports: the fabric device first, its GID index."""
    return {
        "VONK_WORLD_SIZE": "2",
        "VONK_RANK": str(rank),
        "VONK_LOCAL_ADDR": LOCAL,
        "VONK_PEER_ADDRS": ",".join([PEER, LOCAL] if rank == 1 else [LOCAL, PEER]),
        "VONK_MASTER_PORT": "29500",
        "NCCL_IB_HCA": "=roceP2p1s0f1:1,rocep1s0f1:1",
        "NCCL_IB_GID_INDEX": "3",
    }


def test_the_table_mode_is_the_recipe_s(launch) -> None:
    # Without --ple-ram (the creator's BF16 single-Spark mode) the engine reads ple.bin from the cache.
    done, log = launch(*[a for a in SERVE if a != "--ple-ram"])
    assert done.returncode == 1, done.stderr
    assert "--ple-ram" not in log[1]
    assert "--no-crc" in log[1]
    done, log = launch(*SERVE)
    assert "--ple-ram" in log[0]


def test_one_spark_converts_once_then_runs_the_engine_and_front_end(launch) -> None:
    done, log = launch(*SERVE)
    assert done.returncode == 1, done.stderr
    pack = launch.cache / "tp1-r0"
    assert [p.name for p in launch.cache.iterdir()] == ["tp1-r0"]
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

    done, log = launch(*SERVE)
    assert not any(line.startswith("q4w_convert") for line in log), (
        "a complete pack is reused"
    )


def test_an_interrupted_conversion_is_redone(launch) -> None:
    done, log = launch(*SERVE, env={"CONVERT_DIES": "1"})
    assert done.returncode == 9
    assert [p.name for p in launch.cache.iterdir()] == ["tp1-r0.partial"]

    done, log = launch(*SERVE)
    assert log[0].startswith("q4w_convert")
    assert [p.name for p in launch.cache.iterdir()] == ["tp1-r0"]


def test_a_stop_during_the_conversion_ends_it(launch) -> None:
    argv, environ = launch.command(*SERVE, env={"CONVERT_HANGS": "1"})
    process = subprocess.Popen(argv, env=environ, stderr=subprocess.DEVNULL)
    for _ in range(200):
        if "q4w_convert" in launch.log.read_text():
            break
        time.sleep(0.05)
    process.send_signal(signal.SIGTERM)
    assert process.wait(timeout=30) == 143
    assert not (launch.cache / "tp1-r0").exists()


def test_either_process_exiting_ends_both_and_exits_1(launch) -> None:
    done, log = launch(*SERVE, env={"FRONT_EXIT": "0", "ENGINE_SECONDS": "30"})
    assert done.returncode == 1
    assert "qwengb10 got TERM" in log

    done, log = launch(*SERVE, env={"ENGINE_SECONDS": "0"})
    assert done.returncode == 1


@pytest.mark.parametrize("rank", [0, 1])
def test_two_sparks_map_the_placement_onto_the_tp_flags(launch, rank: int) -> None:
    done, log = launch(*SERVE, env=_two_sparks(rank))
    convert, engine = log[0], log[1]
    assert f"--tp-size 2 --tp-rank {rank}" in convert
    assert f"/tp2-r{rank}.partial/" in convert
    tp = engine.split("--tp-dev0 ")[1]
    assert tp.split() == [
        "roceP2p1s0f1",
        "--tp-local-ip0",
        LOCAL,
        "--tp-peer-ip0",
        PEER,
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


def test_one_rail_passes_no_second_device(launch) -> None:
    env = {**_two_sparks(1), "NCCL_IB_HCA": "=roceP2p1s0f1:1"}
    done, log = launch(*SERVE, env=env)
    assert done.returncode == 0, done.stderr
    assert "--tp-dev0 roceP2p1s0f1" in log[1]
    assert "--tp-dev1" not in log[1]


def test_the_entrypoint_runs_the_launcher_under_the_one_peer_watch() -> None:
    entry = (ADAPTER / "qwengb10-serve").read_text()
    assert (
        "exec python3 /opt/vonk/bin/peer_watch.py /opt/vonk/bin/qwengb10-launch"
        in entry
    )


# vision.rs's image loader at the pinned commit, verbatim.
LOADER = """\
fn load_image_bytes(spec: &str) -> Result<Vec<u8>, String> {
    if let Some(rest) = spec.strip_prefix("data:") {
        let (_, b64_part) = rest
            .split_once(";base64,")
            .ok_or_else(|| "unsupported data: URL (expected ;base64,)".to_string())?;
        base64::engine::general_purpose::STANDARD
            .decode(b64_part.trim())
            .map_err(|e| format!("invalid base64 image data: {e}"))
    } else if let Some(path) = spec.strip_prefix("file://") {
        std::fs::read(path).map_err(|e| format!("cannot read image {path}: {e}"))
    } else if spec.starts_with("http://") || spec.starts_with("https://") {
        Err("remote http(s) image URLs disabled in offline engine; pass data:image/...;base64,... or file:// path".to_string())
    } else {
        std::fs::read(spec).map_err(|e| format!("cannot read image {spec}: {e}"))
    }
}
"""


def test_the_image_patch_refuses_local_file_sources_and_fails_on_moved_source(
    tmp_path: Path,
) -> None:
    vision = tmp_path / "vision.rs"
    vision.write_text(LOADER)
    patch = [sys.executable, str(ADAPTER / "patch-image-sources.py"), str(vision)]
    subprocess.run(patch, check=True)
    before, after = LOADER.splitlines(), vision.read_text().splitlines()
    assert "fs::" not in vision.read_text()
    # The data: and http(s) branches and the rest are byte for byte the creator's; the bare-path branch is one fixed error.
    assert after[:8] == before[:8]
    assert after[8:11] == before[10:13]
    assert after[11].lstrip().startswith("Err(")
    assert "{" not in after[11]
    assert after[12:] == before[14:]
    assert subprocess.run(patch, capture_output=True, check=False).returncode != 0

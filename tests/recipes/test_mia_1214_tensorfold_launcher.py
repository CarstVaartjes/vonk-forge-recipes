"""MiaAI-Lab's two-Spark DeepSeek-V4.1-Flash-1214 TensorFold launcher, run with fake binaries and a fake scripts/config.sh.

``tensorfold-serve`` prepares this rank's inputs once into the managed cache (Engram pack, runtime assets), passes the start
gate, then runs the creator's engine on the environment the creator's ``dsv41_engine_env`` composes, with its container paths
mapped onto the cache: rank 1 execs ``tf-dsv41 follow``; rank 0 runs the vision sidecar and ``tensorfold-dsv41 serve`` and ends
both when either exits. The fake ``config.sh`` has the creator's names and path conventions, not its whole environment list.
"""

import os
import socket
import subprocess
from pathlib import Path

import pytest
from documents import recipe
from repo_root import ROOT

ADAPTER = ROOT / "adapters/deepseek/mia-1214-tensorfold-dual"
SLUG = "deepseek-v4-1-flash-1214-mia-tensorfold-dual"
ADDRS = ["192.168.100.11", "192.168.100.12"]
FAKE_CONFIG = """TP=2
TF_REF=83b5b7f186570f74066f31454b43f499d54a8628
POOL_TOKENS="${POOL_TOKENS:-1572864}"
DRAFTS=1
KV_SPLIT=0
THINKING=1
VISION="${VISION:-1}"
VISION_PORT="${VISION_PORT:-18950}"
VISION_WAIT="${VISION_WAIT:-300}"
VISION_MAX_IMAGES=50
VISION_MAX_ROWS=40000
dsv41_engine_env() {
  local -n _out=$1
  _out=("TF_DSV41_ASSETS=/assets" "TF_DSV41_ENGRAM_DIR=/engram" "TF_DSV41_PREPARED=/prepared"
    "TF_DSV41_SESSION_DISK=/sessions" "TF_DSV41_CALIB_DIR=/cache/calib" "TF_DSV41_CONTEXT=$CONTEXT"
    "TF_DSV41_POOL_TOKENS=$POOL_TOKENS" "TF_TP_KERNEL_IMAGE=/opt/tensorfold/share/tp_mailbox.fatbin")
}
die() { echo "config.sh die: $*" >&2; exit 1; }
"""
# Each fake appends one line to $LOG; the engines add the environment the launcher gives them.
FAKE_PACK = """#!/bin/bash
echo "tf-dsv41-engram-pack $*" >> "$LOG"
[ -z "${PACK_DIES:-}" ] || { echo partial > "$3/engram-l1-r$5of2.bin"; exit 9; }
for layer in 1 14; do echo rows > "$3/engram-l$layer-r$5of2.bin"; done
"""
FAKE_TOKEN_MAP = """#!/bin/bash
echo "tf-dsv41-token-map $*" >> "$LOG"
echo map > "$6"
"""
FAKE_ASSETS = """#!/bin/bash
echo "tf-dsv41-assets $* TF_DSV41_ASSETS=$TF_DSV41_ASSETS TF_TP_RANK=$TF_TP_RANK" >> "$LOG"
echo needs > "$3"
"""
FAKE_ROPE = """import os, sys
args = dict(zip(sys.argv[1::2], sys.argv[2::2]))
with open(os.environ["LOG"], "a") as log:
    log.write("rope " + " ".join(sys.argv[1:]) + "\\n")
open(args["--out"], "wb").write(bytes(16 + 2 * int(args["--rows"]) * 64 * 4))
"""
FAKE_FILL = """import os, sys
with open(os.environ["LOG"], "a") as log:
    log.write("triton_fill " + " ".join(sys.argv[1:]) + "\\n")
args = dict(zip(sys.argv[2::2], sys.argv[3::2]))
if sys.argv[1] == "sigs":
    open(args["--out"], "w").write("{}")
else:
    open(os.path.join(args["--out"], "aot.json"), "w").write("{}")
"""
FAKE_GATE = """import os, sys
with open(os.environ["LOG"], "a") as log:
    log.write("start_gate " + " ".join(sys.argv[1:]) + "\\n")
"""
FAKE_ENGINE = """#!/bin/bash
trap 'echo "$(basename "$0") got TERM" >> "$LOG"; exit 0' TERM
touch "$LOG.trapped"
echo "$(basename "$0") $*" >> "$LOG"
env | grep -E '^(TF_|VISION)' | sort | sed "s/^/  /" >> "$LOG"
cat "$TF_RANK_SECRET_FILE" > "$LOG.secret.$TF_TP_RANK"
stat -c %a "$TF_RANK_SECRET_FILE" > "$LOG.mode.$TF_TP_RANK"
[ -z "${ENGINE_EXITS:-}" ] || exit "$ENGINE_EXITS"
sleep "${ENGINE_SECONDS:-30}" &
wait
"""
FAKE_SLEEP = """#!/bin/sh
[ "$1" = 1 ] && exec /bin/sleep 0.02
exec /bin/sleep "$@"
"""
FAKE_VISION = """import os, signal, socket, sys, time
signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
args = dict(zip(sys.argv[1::2], sys.argv[2::2]))
with open(os.environ["LOG"], "a") as log:
    log.write("vision_encoder " + " ".join(sys.argv[1:]) + " VISION_PRELOAD=" + os.environ["VISION_PRELOAD"] + "\\n")
if os.environ.get("VISION_NEVER_LISTENS"):
    time.sleep(600)
server = socket.create_server(("127.0.0.1", int(args["--port"])))
if os.environ.get("VISION_EXITS"):  # once the engine has installed its TERM trap
    while not os.path.exists(os.environ["LOG"] + ".trapped"):
        time.sleep(0.02)
    sys.exit(3)
time.sleep(60)
"""


def _fake(path: Path, body: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body)
    path.chmod(0o755)


def _free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def _recipe_argv() -> list[str]:
    """The entrypoint's arguments the recipe declares."""
    resolved = recipe(SLUG)
    settings = resolved.settings.model_dump()
    argv: list[str] = []
    for argument in resolved.runtime.arguments:
        value = (
            argument.value
            if argument.setting is None
            else settings[argument.setting]["value"]
        )
        argv += [f"--{argument.name}", str(value)]
    return argv


def _recipe_environment() -> dict[str, str]:
    """The environment the recipe declares (the platform exports it to the entrypoint)."""
    return {item.name: str(item.value) for item in recipe(SLUG).runtime.environment}


class Launch:
    def __init__(self, tmp_path: Path) -> None:
        self.root = tmp_path
        self.log = tmp_path / "log"
        self.log.touch()
        self.cache = tmp_path / "cache"
        self.model = tmp_path / "models/target"
        self.engram = tmp_path / "models/engram"
        for folder in (self.model, self.engram):
            folder.mkdir(parents=True)
            (folder / "config.json").write_text(f"{folder.name} config")
            (folder / "model.safetensors.index.json").write_text("{}")
        kit, reference, bin_ = (
            tmp_path / "kit",
            tmp_path / "reference",
            tmp_path / "bin",
        )
        (kit / "scripts").mkdir(parents=True)
        (kit / "scripts/config.sh").write_text(FAKE_CONFIG)
        _fake(reference / "tools/dsv41_rope_tables.py", FAKE_ROPE)
        _fake(reference / "tools/triton_fill.py", FAKE_FILL)
        (reference / "tools/dsv41_triton_options.json").write_text("{}")
        (reference / "src").mkdir()
        _fake(kit / "tools/vision/vision_encoder.py", FAKE_VISION)
        gate = tmp_path / "start_gate.py"
        gate.write_text(FAKE_GATE)
        for name, body in {
            "tf-dsv41-engram-pack": FAKE_PACK,
            "tf-dsv41-token-map": FAKE_TOKEN_MAP,
            "tf-dsv41-assets": FAKE_ASSETS,
            "tf-dsv41": FAKE_ENGINE,
            "tensorfold-dsv41": FAKE_ENGINE,
        }.items():
            _fake(bin_ / name, body)
        script = (ADAPTER / "tensorfold-serve").read_text()
        for path, place in {
            "/opt/vonk/kit": kit,
            "/opt/vonk/reference": reference,
            "/models/target": self.model,
            "/models/engram": self.engram,
            "/opt/vonk/bin/start_gate.py": gate,
        }.items():
            assert path in script
            script = script.replace(path, str(place))
        self.script = tmp_path / "tensorfold-serve"
        _fake(self.script, script)
        self.bin = bin_

    def environ(self, rank: int, extra: dict[str, str] | None = None) -> dict[str, str]:
        return {
            "PATH": f"{self.bin}:/usr/bin:/bin",
            "LOG": str(self.log),
            "HOME": str(self.root / "cache/home"),
            "TMPDIR": str(self.root / "cache/tmp"),
            "XDG_CACHE_HOME": str(self.cache),
            "NCCL_SOCKET_IFNAME": "roce0",
            "NCCL_IB_HCA": "=rocep1s0:1,roceP2p1s0:1",
            "NCCL_IB_GID_INDEX": "3",
            "VONK_LOCAL_ADDR": ADDRS[rank],
            "VONK_PEER_ADDRS": ",".join(ADDRS),
            "VONK_MASTER_ADDR": ADDRS[0],
            "VONK_MASTER_PORT": "29500",
            "ENGINE_SECONDS": "1",
            **_recipe_environment(),
            "VISION_PORT": str(_free_port()),
            **(extra or {}),
        }

    def __call__(
        self,
        rank: int,
        extra: dict[str, str] | None = None,
        argv: list[str] | None = None,
    ) -> tuple[subprocess.CompletedProcess[str], list[str]]:
        placement = [
            *("--tp", "2", "--rank", str(rank)),
            *("--master", "VONK_MASTER_ADDR", "--master-port", "VONK_MASTER_PORT"),
        ]
        done = subprocess.run(
            ["bash", str(self.script), *(argv or _recipe_argv()), *placement],
            env=self.environ(rank, extra),
            capture_output=True,
            text=True,
            check=False,
            timeout=60,
        )
        return done, self.log.read_text().splitlines()

    def directory(self, prefix: str) -> list[Path]:
        return sorted((self.cache / "dsv41-tensorfold").glob(f"{prefix}*"))


@pytest.fixture
def launch(tmp_path: Path) -> Launch:
    return Launch(tmp_path)


def _line(log: list[str], prefix: str) -> str:
    found = [line for line in log if line.startswith(prefix)]
    assert len(found) == 1, (prefix, log)
    return found[0]


def _env(log: list[str]) -> dict[str, str]:
    return dict(line.strip().split("=", 1) for line in log if line.startswith("  "))


def test_a_worker_prepares_once_then_follows_on_the_mapped_environment(launch) -> None:
    done, log = launch(1)
    assert done.returncode == 0, done.stderr
    [engram] = launch.directory("engram-")
    [assets] = launch.directory("assets-")
    revision = _recipe_environment()["VONK_MODEL_REVISION"]
    assert engram.name == f"engram-{revision}-83b5b7f18657-r1"
    assert revision in assets.name
    assert (
        f"tf-dsv41-engram-pack pack {launch.engram} {engram}.partial --rank 1 --world 2"
        in log
    )
    assert (engram / "engram-l1-r1of2.bin").is_file()
    assert (engram / "engram-l14-r1of2.bin").is_file()
    assert (assets / "engram-token-map.bin").is_file()
    assert (assets / "aot/aot.json").is_file()
    assert (assets / "rope.bin").stat().st_size == 16 + 2 * (1048576 + 2048) * 64 * 4
    assert f"TF_DSV41_ASSETS={assets}.partial TF_TP_RANK=1" in _line(
        log, "tf-dsv41-assets"
    )
    assert sorted(line.split() for line in log if line.startswith("start_gate")) == [
        ["start_gate", "open", ADDRS[1], "29500"],
        ["start_gate", "wait", "29500", *ADDRS],
    ]
    assert _line(log, "tf-dsv41 ") == f"tf-dsv41 follow {launch.model} {assets}"
    env = _env(log)
    assert env["TF_DSV41_ASSETS"] == str(assets)
    assert env["TF_DSV41_ENGRAM_DIR"] == str(engram)
    assert env["TF_DSV41_SESSION_DISK"].startswith(str(launch.cache))
    assert env["TF_DSV41_CALIB_DIR"].endswith("/calib")
    assert env["TF_TP_KERNEL_IMAGE"] == "/opt/tensorfold/share/tp_mailbox.fatbin"
    assert env["TF_DSV41_POOL_TOKENS"] == "1572864"
    assert env["TF_DSV41_CONTEXT"] == "1048576"
    assert env["TF_TP_RANK"] == "1"
    assert env["TF_TP_MASTER"] == ADDRS[0]
    assert env["TF_TP_PORT"] == "29501", "the gate holds the rendezvous port"
    assert env["TF_TP_LISTEN"] == ADDRS[1]
    assert env["TF_TP_ROCE_HCA"] == "rocep1s0:3,roceP2p1s0:3"
    assert Path(f"{launch.log}.mode.1").read_text().strip() == "600"

    before = len(log)
    done, log = launch(1)
    assert done.returncode == 0, done.stderr
    # The gate's open and wait run concurrently, so the order of their lines is not fixed; what ran is.
    ran = [line.split()[0] for line in log[before:]]
    assert ran.count("start_gate") == 2
    assert not {
        "tf-dsv41-engram-pack",
        "tf-dsv41-token-map",
        "tf-dsv41-assets",
        "rope",
        "triton_fill",
    } & set(ran), (
        "a complete pack and complete assets are reused: nothing is prepared again"
    )


def test_both_ranks_derive_the_same_key(launch) -> None:
    assert launch(1)[0].returncode == 0
    assert launch(0, {"ENGINE_EXITS": "0"})[0].returncode == 0
    assert (
        Path(f"{launch.log}.secret.0").read_text()
        == Path(f"{launch.log}.secret.1").read_text()
    )
    assert len(Path(f"{launch.log}.secret.0").read_text()) == 64


def test_an_interrupted_pack_is_discarded_and_repeated(launch) -> None:
    done, log = launch(0, {"PACK_DIES": "1"})
    assert done.returncode != 0
    assert launch.directory("engram-")[0].name.endswith(".partial")
    assert not any(line.startswith("tf-dsv41 ") for line in log)
    (launch.directory("engram-")[0] / "stale").write_text("left by the stopped start")
    done, log = launch(0, {"ENGINE_EXITS": "0"})
    assert done.returncode == 0, done.stderr
    [engram] = launch.directory("engram-")
    assert not engram.name.endswith(".partial")
    assert not (engram / "stale").exists()
    assert (engram / "engram-l14-r0of2.bin").is_file()


def test_rank_0_serves_with_the_creators_options_and_returns_the_engine_exit(
    launch,
) -> None:
    done, log = launch(0, {"ENGINE_EXITS": "7"})
    assert done.returncode == 7, done.stderr
    [assets] = launch.directory("assets-")
    assert _line(log, "tensorfold-dsv41 ") == (
        f"tensorfold-dsv41 serve {launch.model} --host 0.0.0.0 --port 8000 --name DeepSeek-V4.1-Flash-1214"
        " --context 1048576 --parallel 4 --max-tokens 32768 --reasoning-effort high"
    )
    assert _env(log)["TF_DSV41_ASSETS"] == str(assets)


def test_rank_0_starts_the_vision_sidecar_first_and_ends_with_it(launch) -> None:
    port = str(_free_port())
    done, log = launch(0, {"VISION_PORT": port})
    assert done.returncode == 0, done.stderr
    assert _line(log, "vision_encoder") == (
        f"vision_encoder --model {launch.model} --host 127.0.0.1 --port {port}"
        " --max-images 50 --max-rows 40000 VISION_PRELOAD=1"
    )
    assert log.index(_line(log, "vision_encoder")) < log.index(
        _line(log, "tensorfold-dsv41 ")
    )

    Path(f"{launch.log}.trapped").unlink()  # the first engine's marker
    done, log = launch(0, {"VISION_EXITS": "1", "ENGINE_SECONDS": "30"})
    assert done.returncode == 3, done.stderr
    assert "tensorfold-dsv41 got TERM" in log, "the engine ends with its sidecar"


def test_a_sidecar_that_never_listens_ends_the_start(launch) -> None:
    _fake(launch.root / "fast/sleep", FAKE_SLEEP)
    done, log = launch(
        0,
        {
            "VISION_NEVER_LISTENS": "1",
            "VISION_WAIT": "3",
            "PATH": f"{launch.root / 'fast'}:{launch.bin}:/usr/bin:/bin",
        },
    )
    assert done.returncode == 2, done.stderr
    assert "vision sidecar failed to listen on 127.0.0.1:" in done.stderr
    assert not any(line.startswith("tensorfold-dsv41 ") for line in log)


@pytest.mark.parametrize(
    ("replace", "message"),
    [
        ({"--tp": "4"}, "two ranks"),
        ({"--rank": "2"}, "--rank is 0 or 1"),
        ({"--context": "2097152"}, "at most 1048576"),
        ({"--reasoning-effort": "minimal"}, "--reasoning-effort must be"),
        ({"--master-port": "70000"}, "rendezvous port"),
    ],
)
def test_malformed_arguments_refuse_before_anything_runs(
    launch, replace, message
) -> None:
    argv = _recipe_argv()
    for name, value in replace.items():
        if name in argv:
            argv[argv.index(name) + 1] = value
    placement = {
        "--tp": "2",
        "--rank": "0",
        "--master": "VONK_MASTER_ADDR",
        "--master-port": "VONK_MASTER_PORT",
    }
    placement.update({k: v for k, v in replace.items() if k in placement})
    done = subprocess.run(
        [
            "bash",
            str(launch.script),
            *argv,
            *(w for kv in placement.items() for w in kv),
        ],
        env=launch.environ(0),
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert done.returncode == 2, done.stderr
    assert message in done.stderr
    assert launch.log.read_text() == ""


@pytest.mark.parametrize(
    "extra",
    [
        {"NCCL_IB_HCA": ""},
        {"NCCL_IB_HCA": "=mlx5_0:2"},
        {"NCCL_IB_HCA": "=mlx5_0:1,mlx5_0:1"},
        {"NCCL_IB_GID_INDEX": ""},
        {"VONK_PEER_ADDRS": ADDRS[1] + "," + ADDRS[0]},
    ],
)
def test_the_fabric_and_placement_the_controller_gives_must_be_well_formed(
    launch, extra
) -> None:
    done, log = launch(0, extra)
    assert done.returncode == 2, done.stderr
    assert log == []


def test_the_recipe_runs_what_the_launcher_expects() -> None:
    resolved = recipe(SLUG)
    assert resolved.runtime.entrypoint == ["/opt/vonk/bin/tensorfold-serve"]
    assert os.access(ADAPTER / "tensorfold-serve", os.X_OK)

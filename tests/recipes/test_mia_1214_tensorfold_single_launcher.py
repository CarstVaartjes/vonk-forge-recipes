"""MiaAI-Lab's one-Spark DeepSeek-V4.1-Flash-1214 TensorFold launcher, run with fake binaries and a fake scripts/config.sh.

``tensorfold-serve`` packs the Engram tables for world 1 and generates the runtime assets once into the managed cache, then execs
the creator's ``tensorfold-dsv41 serve`` on the environment the creator's ``dsv41_engine_env`` composes, with its container paths
mapped onto the cache. The fake ``config.sh`` has the creator's names and TP=1 defaults, not its whole environment list.
"""

import subprocess
from pathlib import Path

import pytest
from documents import recipe
from repo_root import ROOT

ADAPTER = ROOT / "adapters/deepseek/mia-1214-tensorfold-single"
SLUG = "deepseek-v4-1-flash-1214-mia-tensorfold-single"
ENGRAM_REVISION = "1589ebaad349c28fa53ee02584ff0b48c1728522"
FAKE_CONFIG = f"""TP="${{TP:-1}}"
TF_REF=83b5b7f186570f74066f31454b43f499d54a8628
ENGRAM_REVISION={ENGRAM_REVISION}
POOL_TOKENS="${{POOL_TOKENS:-1048576}}"
PREFILL_ROWS="${{PREFILL_ROWS:-2048}}"
DRAFTS=1
KV_SPLIT=0
THINKING=1
VISION="${{VISION:-1}}"
VISION_NATIVE="${{VISION_NATIVE:-1}}"
dsv41_engine_env() {{
  local -n _out=$1
  _out=("TF_DSV41_ASSETS=/assets" "TF_DSV41_ENGRAM_DIR=/engram" "TF_DSV41_PREPARED=/prepared"
    "TF_DSV41_SESSION_DISK=/sessions" "TF_DSV41_CALIB_DIR=/cache/calib" "TF_DSV41_CONTEXT=$CONTEXT"
    "TF_DSV41_POOL_TOKENS=$POOL_TOKENS" "TF_DSV41_VISION_NATIVE=$VISION_NATIVE")
}}
die() {{ echo "config.sh die: $*" >&2; exit 1; }}
"""
# Each fake appends one line to $LOG; the engine adds the environment the launcher gives it.
FAKE_PACK = """#!/bin/bash
echo "tf-dsv41-engram-pack $*" >> "$LOG"
[ -z "${PACK_DIES:-}" ] || { echo partial > "$3/engram-l1-r0of1.bin"; exit 9; }
for layer in 1 14; do echo rows > "$3/engram-l$layer-r0of1.bin"; done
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
FAKE_PREFILL_DTOPK = """import os, sys
with open(os.environ["LOG"], "a") as log:
    log.write("prefill_dtopk " + " ".join(sys.argv[1:]) + "\\n")
"""
FAKE_FILL = """import os, sys
with open(os.environ["LOG"], "a") as log:
    log.write("triton_fill " + " ".join(sys.argv[1:]) + "\\n")
args = dict(zip(sys.argv[2::2], sys.argv[3::2]))
if sys.argv[1] == "sigs":
    open(args["--out"], "w").write("{}")
elif os.environ.get("FILL_DIES"):
    sys.exit(9)
else:
    open(os.path.join(args["--out"], "aot.json"), "w").write("{}")
"""
FAKE_ENGINE = """#!/bin/bash
echo "$(basename "$0") $*" >> "$LOG"
env | grep -E '^TF_' | sort | sed "s/^/  /" >> "$LOG"
exit "${ENGINE_EXITS:-0}"
"""


def _fake(path: Path, body: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body)
    path.chmod(0o755)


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
        kit, reference, self.bin = (
            tmp_path / "kit",
            tmp_path / "reference",
            tmp_path / "bin",
        )
        (kit / "scripts").mkdir(parents=True)
        (kit / "scripts/config.sh").write_text(FAKE_CONFIG)
        _fake(kit / "scripts/prefill_dtopk.py", FAKE_PREFILL_DTOPK)
        _fake(reference / "tools/dsv41_rope_tables.py", FAKE_ROPE)
        _fake(reference / "tools/triton_fill.py", FAKE_FILL)
        (reference / "tools/dsv41_triton_options.json").write_text("{}")
        (reference / "src").mkdir()
        for name, body in {
            "tf-dsv41-engram-pack": FAKE_PACK,
            "tf-dsv41-token-map": FAKE_TOKEN_MAP,
            "tf-dsv41-assets": FAKE_ASSETS,
            "tensorfold-dsv41": FAKE_ENGINE,
        }.items():
            _fake(self.bin / name, body)
        script = (ADAPTER / "tensorfold-serve").read_text()
        for path, place in {
            "/opt/vonk/kit": kit,
            "/opt/vonk/reference": reference,
            "/models/target": self.model,
            "/models/engram": self.engram,
        }.items():
            assert path in script
            script = script.replace(path, str(place))
        self.script = tmp_path / "tensorfold-serve"
        _fake(self.script, script)

    def __call__(
        self, extra: dict[str, str] | None = None, argv: list[str] | None = None
    ) -> tuple[subprocess.CompletedProcess[str], list[str]]:
        environment = {
            "PATH": f"{self.bin}:/usr/bin:/bin",
            "LOG": str(self.log),
            "HOME": str(self.root / "cache/home"),
            "TMPDIR": str(self.root / "cache/tmp"),
            "XDG_CACHE_HOME": str(self.cache),
            **{item.name: str(item.value) for item in recipe(SLUG).runtime.environment},
            **(extra or {}),
        }
        done = subprocess.run(
            ["bash", str(self.script), *(argv or _recipe_argv())],
            env=environment,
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


def _env(log: list[str]) -> dict[str, str]:
    return dict(line.strip().split("=", 1) for line in log if line.startswith("  "))


def test_prepares_once_for_world_1_then_serves_with_the_creators_options(
    launch,
) -> None:
    done, log = launch({"ENGINE_EXITS": "7"})
    assert done.returncode == 7, done.stderr
    [engram] = launch.directory("engram-")
    [assets] = launch.directory("assets-")
    assert (
        f"tf-dsv41-engram-pack pack {launch.engram} {engram}.partial --rank 0 --world 1"
        in log
    )
    assert (assets / "rope.bin").stat().st_size == 16 + 2 * (1048576 + 2048) * 64 * 4
    [needs] = [line for line in log if line.startswith("tf-dsv41-assets ")]
    assert needs.endswith(f"TF_DSV41_ASSETS={assets}.partial TF_TP_RANK=0")
    assert (
        f"prefill_dtopk {assets}.partial/sigs.json {assets}.partial/needs-r0.json"
        in log
    )
    serve = (
        f"tensorfold-dsv41 serve {launch.model} --host 0.0.0.0 --port 8000 --name DeepSeek-V4.1-Flash-1214"
        " --context 1048576 --parallel 4 --max-tokens 131072 --reasoning-effort high"
    )
    assert [line for line in log if line.startswith("tensorfold-dsv41 ")] == [serve]
    env = _env(log)
    assert env["TF_DSV41_ASSETS"] == str(assets)
    assert env["TF_DSV41_ENGRAM_DIR"] == str(engram)
    assert env["TF_DSV41_SESSION_DISK"].startswith(str(launch.cache))
    assert env["TF_DSV41_POOL_TOKENS"] == "1048576"
    assert env["TF_DSV41_VISION_NATIVE"] == "1"
    assert (env["TF_TP_RANK"], env["TF_TP_DEVICE"]) == ("0", "0")

    before = len(log)
    done, log = launch()
    assert done.returncode == 0, done.stderr
    assert [line.split()[0] for line in log[before:] if not line.startswith("  ")] == [
        "tensorfold-dsv41"
    ], "a complete pack and complete assets are reused"


def test_an_interrupted_pack_is_discarded_and_repeated(launch) -> None:
    done, log = launch({"PACK_DIES": "1"})
    assert done.returncode != 0
    assert launch.directory("engram-")[0].name.endswith(".partial")
    assert not any(line.startswith("tensorfold-dsv41 ") for line in log)
    done, _ = launch()
    assert done.returncode == 0, done.stderr
    [engram] = launch.directory("engram-")
    assert (engram / "engram-l14-r0of1.bin").is_file()


def test_an_interrupted_asset_build_is_discarded_and_repeated(launch) -> None:
    done, log = launch({"FILL_DIES": "1"})
    assert done.returncode != 0
    assert launch.directory("assets-")[0].name.endswith(".partial")
    assert not any(line.startswith("tensorfold-dsv41 ") for line in log)
    done, _ = launch()
    assert done.returncode == 0, done.stderr
    [assets] = launch.directory("assets-")
    assert (assets / "aot/aot.json").is_file()


@pytest.mark.parametrize(
    ("extra", "argv"),
    [({}, ["--tp", "2"]), ({"VISION_NATIVE": "0"}, [])],
)
def test_refuses_before_anything_runs(launch, extra, argv) -> None:
    done, log = launch(extra, [*_recipe_argv(), *argv])
    assert done.returncode == 2
    assert log == []

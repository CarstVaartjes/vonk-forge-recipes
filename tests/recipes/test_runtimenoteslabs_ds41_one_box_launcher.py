"""runtimenoteslabs' one-Spark DeepSeek-V4.1-Flash-1214 launcher, run with a fake engine tree on the recipe's own arguments.

``ds41-one-box-serve`` runs the creator's ``ds41-rank.sh`` (world 1) and ``ds41_server.py`` with the creator's one-box
settings, the recipe's concurrency and context bound to ``DS41_SERVE_STORES`` and ``DS41_KV_TOKENS``, keeps the converted
shards and the DeepSeek checkpoint (``DS41_CKPT``) on their mounts, writes the ready file from the engine's ``max context``
line, and stops through the creator's stop script when either process ends.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from repo_root import ROOT

from recipe_tooling.qualification.documents import recipe
from vonk_forge_contracts.recipe import RecipeGenerationSettings

ADAPTER = ROOT / "adapters/deepseek/runtimenoteslabs-ds41-one-box"
SLUG = "deepseek-v4-1-flash-1214-runtimenoteslabs-spark-engine-single"
# Each fake appends one line to $LOG.
FAKE_RANK = """#!/bin/bash
echo "ds41-rank.sh $*" >> "$LOG"
env | grep -E '^(DS41_|SPARK_ENV=)' | sort | sed 's/^/  /' >> "$LOG"
echo "[ds41-serve] ready on $2 (max context ${READY_CONTEXT:-1048576})"
sleep 5
"""
FAKE_FRONT = """import os, sys, time
ready = sys.argv[sys.argv.index("--ready-file") + 1]
while not os.path.exists(ready):
    time.sleep(0.05)
with open(os.environ["LOG"], "a") as log:
    log.write("ds41_server " + " ".join(sys.argv[1:]) + " ready=" + open(ready).read().strip()
              + " seqs=" + os.environ["GLM53_SERVE_MAX_SEQS"] + "\\n")
"""
FAKE_STOP = """#!/bin/bash
echo "stop-ds41.sh" >> "$LOG"
"""


def _fake(path: Path, body: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body)
    path.chmod(0o755)


def _argv(**setting: object) -> list[str]:
    """The recipe's arguments, as the Controller renders them, with settings replaced by ``setting``."""
    document = recipe(SLUG)
    assert document.runtime.entrypoint == ["/opt/vonk/bin/spark-engine-serve"]
    assert isinstance(document.settings, RecipeGenerationSettings)
    assert document.settings.context_tokens is not None
    assert document.settings.concurrency is not None
    settings = {
        "context_tokens": document.settings.context_tokens.value,
        "concurrency": document.settings.concurrency.value,
        **setting,
    }
    return [
        part
        for a in document.runtime.arguments
        for part in (f"--{a.name}", str(settings[a.setting] if a.setting else a.value))
    ]


@pytest.fixture
def launch(tmp_path: Path):
    home = tmp_path / "spark-engine"
    _fake(home / ".venv/bin/python", f'#!/bin/sh\nexec "{sys.executable}" "$@"\n')
    _fake(home / "engine-rs/serve/ds41-rank.sh", FAKE_RANK)
    _fake(home / "engine-rs/serve/ds41_server.py", FAKE_FRONT)
    _fake(home / "engine-rs/serve/stop-ds41.sh", FAKE_STOP)
    mounts = tmp_path / "mnt"
    for path in (
        "target/config.json",
        "shards/rank0/experts_exl3.json",
        "shards/engram.json",
    ):
        (mounts / path).parent.mkdir(parents=True, exist_ok=True)
        (mounts / path).write_text("{}")
    (mounts / "target/model.safetensors.index.json").write_text("{}")
    # The creator's shard index names its own machine's checkpoint folder; the checkpoint mount holds two of the 48 shards.
    foreign = "/home/creator/models/DeepSeek-V4.1-Flash-1214"
    (mounts / "shards/rank0/model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"ds41_shard": {"source": foreign}}, "weight_map": {}})
    )
    for name in ("model-00047-of-00048", "model-00048-of-00048"):
        (mounts / f"target/{name}.safetensors").write_text("shard")
    run = tmp_path / "run"
    run.mkdir()
    text = (ADAPTER / "ds41-one-box-serve").read_text()
    # The places below are under the system temp directory (/tmp on Linux), so /tmp/ goes first.
    for path, place in {
        "/tmp/": f"{run}/",
        "/opt/spark-engine": home,
        "/models/": f"{mounts}/",
    }.items():
        assert path in text
        text = text.replace(path, str(place))
    launcher = tmp_path / "ds41-one-box-serve"
    launcher.write_text(text)
    log = tmp_path / "log"

    def run_launcher(
        argv: list[str], **env: str
    ) -> tuple[subprocess.CompletedProcess[str], list[str]]:
        log.write_text("")
        done = subprocess.run(
            ["bash", str(launcher), *argv],
            env={
                "PATH": os.environ["PATH"],
                "LOG": str(log),
                "XDG_CACHE_HOME": str(tmp_path / "cache"),
                **env,
            },
            capture_output=True,
            text=True,
            check=False,
            timeout=60,
        )
        return done, log.read_text().splitlines()

    run_launcher.mounts = mounts  # type: ignore[attr-defined]
    run_launcher.cache = tmp_path / "cache/ds41-one-box"  # type: ignore[attr-defined]
    return run_launcher


def _env(log: list[str]) -> dict[str, str]:
    return dict(line.strip().split("=", 1) for line in log if line.startswith("  "))


def test_one_request_runs_the_creators_settings_on_the_recipes_context(launch) -> None:
    done, log = launch(_argv())
    assert done.returncode == 1, "it stops when the front end ends"
    sock = next(line.split()[2] for line in log if line.startswith("ds41-rank.sh"))
    assert log[0] == f"ds41-rank.sh 0 {sock} 127.0.0.1 1"
    env = _env(log)
    assert env["DS41_WORLD"] == "1"
    assert env["DS41_KV_TOKENS"] == "1048576"
    assert env["DS41_SERVE_STORES"] == "1"
    assert env["DS41_EXPERT_CACHE_HEADROOM_GB"] == "7.5"
    assert env["DS41_SHARDS_TP1"] == f"{launch.mounts}/shards"
    assert env["DS41_CKPT"] == f"{launch.mounts}/target"
    assert env["DS41_ENGRAM_HASH"] == f"{launch.mounts}/shards/engram.json"
    assert (
        env["DS41_EXPERT_EXL3"],
        env["DS41_EXPERT_IO_URING"],
        env["DS41_EXPERT_DIRECT"],
    ) == ("1", "2", "1")
    assert (env["DS41_BOS_GUARD"], env["DS41_PCACHE"], env["DS41_VISION"]) == (
        "1",
        "0",
        "0",
    )
    assert (
        env["DS41_EXPERT_STAGED"],
        env["DS41_EXPERT_GHOST"],
        env["DS41_EXPERT_PRIOR"],
        env["DS41_MARKOV_FP4"],
    ) == ("1", "6000", "0.6", "1")
    assert env["DS41_SPEC_CALIB"] == "1.04,0.11;1.10,0.11"
    assert env["SPARK_ENV"] == f"{launch.cache}/spark.env"
    front = next(line for line in log if line.startswith("ds41_server"))
    target = launch.mounts / "target"
    assert (
        f"--model-dir {target} --host 0.0.0.0 --port 8888 --model-name DeepSeek-V4.1-Flash-1214 --vision off"
        in front
    )
    assert front.endswith("ready=1048576 seqs=1"), (
        "the ready file holds the engine's max context"
    )
    assert log[-1] == "stop-ds41.sh"


def test_the_shards_and_the_deepseek_checkpoint_stay_on_their_mounts(launch) -> None:
    done, log = launch(_argv())
    assert done.returncode == 1
    env = _env(log)
    assert env["DS41_SHARDS_TP1"] == f"{launch.mounts}/shards"
    assert env["DS41_CKPT"] == f"{launch.mounts}/target"
    assert not (launch.cache / "shards").exists()
    assert not (launch.cache / "source").exists()
    index = json.loads(
        (launch.mounts / "shards/rank0/model.safetensors.index.json").read_text()
    )
    assert (
        index["metadata"]["ds41_shard"]["source"]
        == "/home/creator/models/DeepSeek-V4.1-Flash-1214"
    )


def test_several_requests_take_the_creators_larger_headroom_and_the_settings(
    launch,
) -> None:
    done, log = launch(
        _argv(concurrency=4, context_tokens=131072), READY_CONTEXT="131072"
    )
    assert done.returncode == 1
    env = _env(log)
    assert (
        env["DS41_SERVE_STORES"],
        env["DS41_EXPERT_CACHE_HEADROOM_GB"],
        env["DS41_KV_TOKENS"],
    ) == (
        "4",
        "12.5",
        "131072",
    )
    assert next(line for line in log if line.startswith("ds41_server")).endswith(
        "ready=131072 seqs=4"
    )


@pytest.mark.parametrize(
    "argv",
    [
        _argv(concurrency=5),
        _argv(context_tokens=1048577),
        _argv()[:-2],
        [*_argv(), "--vision", "on"],
    ],
    ids=[
        "too many requests",
        "context past the engine's positions",
        "missing argument",
        "unknown argument",
    ],
)
def test_it_refuses_what_the_engine_does_not_run(launch, argv: list[str]) -> None:
    done, log = launch(argv)
    assert done.returncode == 2, done.stderr
    assert log == []


def test_it_refuses_a_host_that_is_not_the_controllers_bind(launch) -> None:
    done, log = launch([*_argv(), "--host", "127.0.0.1"])
    assert done.returncode == 2
    assert log == []


def test_it_refuses_missing_converted_shards(launch) -> None:
    (launch.mounts / "shards/engram.json").unlink()
    done, log = launch(_argv())
    assert done.returncode == 2
    assert "shards" in done.stderr
    assert log == []

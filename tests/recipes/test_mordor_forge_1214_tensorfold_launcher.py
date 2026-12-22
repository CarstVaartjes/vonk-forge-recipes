"""mordor-forge's two-Spark DeepSeek-V4.1-Flash-1214 TensorFold launcher, run with fake engine binaries and a small profile.

``tensorfold-serve`` reads the creator's environment profile as data, puts the placement on top of it and execs the creator's
command for its rank. The profile here has the creator's format and a few of its names, not its whole list.
"""

import subprocess
from pathlib import Path

import pytest
from documents import recipe
from repo_root import ROOT

SCRIPT = (
    ROOT / "adapters/deepseek/mordor-forge-1214-tensorfold-dual/tensorfold-serve"
).read_text()
SLUG = "deepseek-v4-1-flash-1214-mordor-forge-tensorfold-dual"
PROFILE = """# a comment, then a value with a space, a quote and a command a shell would run
TF_DS_POOL=1572864
TF_DS_TREE_MVT_COSTS=1 '$(touch ran)

TF_DS_WINDOW=7
TF_DS_LOOP_AUTO_ONLY=1
TF_DS_SPILL_DIR=/spill
TF_DS_SPILL_GIB=128
TF_DS_SPILL_MIN_TOKENS=4096
"""
FAKE_ENGINE = (
    '#!/bin/bash\necho "$(basename "$0") $*"\nenv\nexit "${ENGINE_EXITS:-0}"\n'
)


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


@pytest.fixture
def launch(tmp_path: Path):
    profile = tmp_path / "profile"
    profile.write_text(PROFILE)
    shipped = "/opt/vonk/kit/env.direct-fp8-1214.example"
    assert shipped in SCRIPT
    script = tmp_path / "tensorfold-serve"
    script.write_text(SCRIPT.replace(shipped, str(profile)))
    for name in ("tensorfold-native", "tf-dsv41-lanes"):
        fake = tmp_path / "bin" / name
        fake.parent.mkdir(exist_ok=True)
        fake.write_text(FAKE_ENGINE)
        fake.chmod(0o755)

    def run(rank: int, extra: dict[str, str] | None = None, argv: tuple[str, ...] = ()):
        placement = ["--tp", "2", "--rank", str(rank)]
        placement += ["--master", "VONK_MASTER_ADDR"]
        placement += ["--master-port", "VONK_MASTER_PORT"]
        environment = {
            "PATH": f"{tmp_path / 'bin'}:/usr/local/bin:/opt/homebrew/bin:/usr/bin:/bin",
            "XDG_CACHE_HOME": str(tmp_path / "cache"),
            "NCCL_IB_HCA": "=rocep1s0f1:1,roceP2p1s0f1:1",
            "NCCL_IB_GID_INDEX": "4",
            "VONK_MASTER_ADDR": "192.168.100.11",
            "VONK_MASTER_PORT": "29500",
            **{i.name: str(i.value) for i in recipe(SLUG).runtime.environment},
            **(extra or {}),
        }
        done = subprocess.run(
            ["bash", str(script), *_recipe_argv(), *placement, *argv],
            env=environment,
            cwd=tmp_path,
            capture_output=True,
            text=True,
            check=False,
            timeout=30,
        )
        command, *lines = done.stdout.splitlines() or [""]
        seen = dict(line.split("=", 1) for line in lines if "=" in line)
        return done, command.split(), seen

    return run


def _flag(command: list[str], name: str) -> str:
    return command[command.index(name) + 1]


def test_rank_0_serves_the_settings_on_the_authorized_rails(launch, tmp_path) -> None:
    done, command, env = launch(0)
    assert done.returncode == 0, done.stderr
    assert command[:3] == ["tensorfold-native", "serve", "/model"]
    assert _flag(command, "--context") == env["TF_DS_WINDOW"] == "1048576"
    assert _flag(command, "--parallel") == env["TF_DS_STREAMS"] == "4"
    assert _flag(command, "--port") == "8000"
    assert env["TF_RDMA_DEVICES"] == "rocep1s0f1,roceP2p1s0f1"
    assert env["TF_RDMA_GID_INDEX"] == "4"
    assert (env["TF_TP_MASTER"], env["TF_TP_PORT"]) == ("192.168.100.11", "29500")
    spill = Path(_flag(command, "--spill-dir"))
    assert spill.is_dir()
    assert spill.is_relative_to(tmp_path / "cache")
    assert env["TF_DS_SPILL_DIR"] == str(spill)


def test_rank_1_follows_with_the_same_identity_and_pool(launch) -> None:
    _, _, leader = launch(0)
    done, command, env = launch(1)
    assert done.returncode == 0, done.stderr
    assert command[:3] == ["tf-dsv41-lanes", "/model", "/rank-cache"]
    assert command[3:8] == ["1", "2", "192.168.100.11", "29500", "/kit"]
    assert _flag(command, "--pool") == "1572864"
    assert _flag(command, "--streams") == "4"
    assert _flag(command, "--rdma") == "rocep1s0f1,roceP2p1s0f1"
    # The engine refuses a pair whose settings differ.
    shared = [name for name in env if name.startswith("TF_DS_")]
    assert "TF_DS_MODEL_REVISION" in shared
    assert {n: env[n] for n in shared} == {n: leader[n] for n in shared}


def test_the_creators_profile_is_data_and_its_looping_values_are_dropped(
    launch, tmp_path
) -> None:
    _, _, env = launch(1)
    assert env["TF_DS_TREE_MVT_COSTS"] == "1 '$(touch ran)"
    assert not (tmp_path / "ran").exists()
    assert "TF_DS_LOOP_AUTO_ONLY" not in env


def test_the_engines_exit_is_the_launchers(launch) -> None:
    assert launch(0, {"ENGINE_EXITS": "75"})[0].returncode == 75


@pytest.mark.parametrize(
    ("extra", "argv"),
    [
        ({"NCCL_IB_HCA": "rocep1s0f1:2"}, ()),
        ({"NCCL_IB_HCA": "rocep1s0f1:1,rocep1s0f1:1"}, ()),
        ({}, ("--unknown", "1")),
    ],
)
def test_a_placement_the_engine_cannot_run_is_refused(launch, extra, argv) -> None:
    done, command, _ = launch(0, extra, argv)
    assert done.returncode == 2
    assert command == []


def test_each_rank_mounts_its_own_half_of_the_weights() -> None:
    [primary, _] = recipe(SLUG).models
    halves = {
        role: {f.file_id for f in primary.files if role in f.roles}
        for role in ("entrypoint", "worker")
    }
    only = {
        r: halves[r] - halves[o]
        for r, o in (("entrypoint", "worker"), ("worker", "entrypoint"))
    }
    # One rank cache and the 37 packed expert layers each.
    assert {role: len(files) for role, files in only.items()} == {
        "entrypoint": 38,
        "worker": 38,
    }

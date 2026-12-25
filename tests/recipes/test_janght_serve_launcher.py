"""Blackwellboy's Ocean's 12 launcher, both ranks run at once with fake binaries on the recipe's own arguments.

``janght-serve`` packs this rank's half once from the read-only checkpoint (staged, then renamed into place), meets the
other rank to agree on the creator's prompt-reading chunk from the smaller MemAvailable of the two Sparks (the meeting is
the start gate), and runs ds41-serve (rank 0) or ds41j_worker (rank 1) with the creator's environment.
"""

import base64
import importlib.util
import os
import socket
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from documents import model_document
from repo_root import ROOT
from test_kimi_fast_launcher import _fake, _moved

from recipe_tooling.build_context import copied_context_sources
from recipe_tooling.kit_pins.model import kit_of
from recipe_tooling.kit_pins.upstream import GitHub, HuggingFace, Upstream
from recipe_tooling.qualification.recipe_source import read_recipe_document
from recipe_tooling.refresh_upstream.catalog_view import Catalog
from recipe_tooling.refresh_upstream.items import collect_items
from recipe_tooling.refresh_upstream.model import Target
from vonk_forge_contracts import read_model, read_recipe
from vonk_forge_contracts.model import ModelSource

ADAPTER = ROOT / "adapters/deepseek/blackwellboy-janght-dual"
RECIPE = (
    ROOT / "recipes/deepseek-v4-1-flash-1214-oceans12-blackwellboy-janght-dual.json"
)
ADDRS = ["127.0.0.1", "127.0.0.2"]
# Each fake appends one line to $LOG; the packer writes a pack of the size its rank expects (10 + rank bytes here).
FAKE_PACK = """#!/bin/bash
echo "ds41j_pack $*" >> "$LOG"
while [ $# -gt 0 ]; do case "$1" in --out) out=$2; shift 2 ;; --rank) rank=$2; shift 2 ;; *) shift ;; esac; done
head -c "$((10 + rank - ${SHORT_PACK:-0}))" /dev/zero > "$out/rank$rank.ds41j"
"""
FAKE_ENGINE = """#!/bin/bash
echo "$(basename "$0") $* ENV $DS41J_PREFILL_CHUNK $DS41_MAX_MODEL_LEN $DS41_KV_TOKENS $DS41J_KV_POOL_TOKENS $DS41_MAX_SLOTS" \
  "$DS41_MIN_FREE_MIB $DS41J_RAM_PREFIX_GIB $DS41J_PROFILE $DS41J_ENGRAM_DIR $DS41J_TRIM_OFF $DS41J_TRIM_ON $LD_LIBRARY_PATH" \
  "$DS41J_CKPT_MAX $DS41_DEFAULT_TOP_P $DS41_DEFAULT_TOP_K" >> "$LOG"
"""
CHECKPOINT_FILES = (
    "config.json",
    "model.safetensors.index.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "generation_config.json",
)


def _recipe_argv(choices: dict[str, str]) -> list[str]:
    recipe = read_recipe(read_recipe_document(RECIPE)).with_option_choices(choices)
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


def _free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


class Pair:
    """Both ranks of one recipe, each in its own directory standing for its Spark."""

    def __init__(self, tmp_path: Path) -> None:
        self.tmp = tmp_path
        self.ckpt = tmp_path / "target"
        self.ckpt.mkdir()
        for name in CHECKPOINT_FILES:
            (self.ckpt / name).write_text(f'{{"{name}": 1}}')
        engine = tmp_path / "janght"
        _fake(engine / "ds41j_pack", FAKE_PACK)
        _fake(engine / "ds41-serve", FAKE_ENGINE)
        _fake(engine / "ds41j_worker", FAKE_ENGINE)
        self.engine = engine
        self.bin = tmp_path / "bin"
        _fake(self.bin / "python3", f'#!/bin/sh\nexec "{sys.executable}" "$@"\n')
        self.master_port = _free_port() - 1

    def spark(self, rank: int) -> Path:
        return self.tmp / f"spark{rank}"

    def popen(
        self,
        rank: int,
        mem_mb: int,
        env: dict[str, str],
        choices: dict[str, str] | None = None,
    ) -> subprocess.Popen[str]:
        spark = self.spark(rank)
        spark.mkdir(exist_ok=True)
        meminfo = spark / "meminfo"
        meminfo.write_text(
            f"MemTotal: 127600000 kB\nMemAvailable: {mem_mb * 1024 + 512} kB\n"
        )
        meet = spark / "chunk_meet.py"
        meet.write_text(
            _moved((ADAPTER / "chunk_meet.py").read_text(), {"/proc/meminfo": meminfo})
        )
        launcher = spark / "janght-serve"
        wrapper = (ADAPTER / "janght-serve").read_text()
        text = _moved(
            wrapper,
            {
                "/models/target": self.ckpt,
                "/opt/janght": self.engine,
                "/opt/vonk/bin/chunk_meet.py": meet,
            },
        )
        text = text.replace("SIZE0=105694580736", "SIZE0=10").replace(
            "SIZE1=105299320832", "SIZE1=11"
        )
        launcher.write_text(text)
        (spark / "log").write_text("")
        environ = {
            "PATH": f"{self.bin}:{os.environ['PATH']}",
            "LOG": str(spark / "log"),
            "XDG_CACHE_HOME": str(spark / "cache"),
            "VONK_WORLD_SIZE": "2",
            "VONK_RANK": str(rank),
            "VONK_LOCAL_ADDR": ADDRS[rank],
            "VONK_PEER_ADDRS": ",".join(ADDRS),
            "VONK_MASTER_PORT": str(self.master_port),
            "NCCL_IB_HCA": "=rocep1s0f1:1,roceP2p1s0f1:1",
            "NCCL_IB_GID_INDEX": "3",
            **env,
        }
        return subprocess.Popen(
            ["bash", str(launcher), *_recipe_argv(choices or {})],
            env=environ,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )

    def run(
        self,
        mem_mb: tuple[int, int] = (121000, 121000),
        env: dict[str, str] | None = None,
        choices: dict[str, str] | None = None,
    ) -> list[str]:
        """Start both ranks; return each rank's stderr after both ended (success asserted)."""
        ranks = [self.popen(rank, mem_mb[rank], env or {}, choices) for rank in (0, 1)]
        errors = [rank.communicate(timeout=60)[1] for rank in ranks]
        for rank, error in zip(ranks, errors, strict=True):
            assert rank.returncode == 0, error
        return errors

    def log(self, rank: int) -> list[str]:
        return (self.spark(rank) / "log").read_text().splitlines()


@pytest.fixture
def pair(tmp_path: Path) -> Pair:
    return Pair(tmp_path)


def _engine_line(log: list[str]) -> tuple[list[str], list[str]]:
    line = next(
        entry for entry in log if entry.startswith(("ds41-serve ", "ds41j_worker "))
    )
    words = line.split()
    return words[1 : words.index("ENV")], words[words.index("ENV") + 1 :]


def test_both_ranks_pack_meet_on_the_smaller_memory_and_start_the_creators_launch(
    pair: Pair,
) -> None:
    pair.run(mem_mb=(121000, 118000))
    port = pair.master_port
    peers = f"{ADDRS[0]}:{port},{ADDRS[1]}:{port}"
    for rank in (0, 1):
        pack = pair.spark(rank) / "cache/janght" / f"r{rank}"
        assert pair.log(rank)[0] == (
            f"ds41j_pack --model {pair.ckpt} --tp 2 --out {pack}.partial --rank {rank}"
        )
        assert sorted(path.name for path in pack.iterdir()) == sorted(
            [
                f"rank{rank}.ds41j",
                "tokenizer.json",
                "tokenizer_config.json",
                "config.json",
                "generation_config.json",
            ]
        )
    # The worker has 118,000 MB available, between the creator's 117,200 and 119,200 bars: both read 4,096 at a time.
    expected_env = [
        "4096",
        "1048576",
        "1048576",
        "1048576",
        "24",
        "1024",
        "0",
        "0",
        f"{pair.ckpt}/engram",
        "0",
        "0",
        f"{pair.engine}:/usr/local/cuda/lib64",
        "160",
        "0.95",
        "20",
    ]
    serve, env = _engine_line(pair.log(0))
    assert env == expected_env
    assert "--allow-remote-bind" in serve
    serve.remove("--allow-remote-bind")
    flags = dict(zip(serve[::2], serve[1::2], strict=True))
    assert flags == {
        "--lib": f"{pair.engine}/libds41j.so",
        "--pack": f"{pair.spark(0)}/cache/janght/r0/rank0.ds41j",
        "--rank": "0",
        "--world-size": "2",
        "--bind": "0.0.0.0:8000",
        "--max-slots": "24",
        "--model-name": "oceans-12",
        "--tokenizer": f"{pair.spark(0)}/cache/janght/r0/tokenizer.json",
        "--peers": peers,
        "--verbs": "rocep1s0f1,roceP2p1s0f1",
    }
    worker, env = _engine_line(pair.log(1))
    assert env == expected_env
    assert dict(zip(worker[::2], worker[1::2], strict=True)) == {
        "--pack": f"{pair.spark(1)}/cache/janght/r1/rank1.ds41j",
        "--rank": "1",
        "--world-size": "2",
        "--peers": peers,
        "--verbs": "rocep1s0f1,roceP2p1s0f1",
        "--kv-tokens": "1048576",
        "--max-slots": "24",
    }

    pair.run()
    for rank in (0, 1):
        assert not any(line.startswith("ds41j_pack") for line in pair.log(rank)), (
            "a complete pack is reused"
        )
        assert _engine_line(pair.log(rank))[1][0] == "8192"


def test_the_options_reach_the_engine(pair: Pair) -> None:
    pair.run(choices={"speed_mode": "on", "vision": "on"})
    for rank in (0, 1):
        argv, env = _engine_line(pair.log(rank))
        assert env[9:11] == ["0.30", "0.15"], "both ranks trim alike"
        assert ("--vision" in argv) is (rank == 0), "only the server reads images"


def test_a_failed_pack_is_never_promoted_and_the_next_start_packs_again(
    pair: Pair,
) -> None:
    rank = pair.popen(0, 121000, {"SHORT_PACK": "1"})
    rank.communicate(timeout=60)
    assert rank.returncode == 2
    cache = pair.spark(0) / "cache/janght"
    assert not (cache / "r0").exists()
    assert [line.split()[0] for line in pair.log(0)] == ["ds41j_pack"]

    pair.run()
    assert pair.log(0)[0].startswith("ds41j_pack ")
    assert [path.name for path in cache.iterdir()] == ["r0"], (
        "the leftover of the failed pack is gone"
    )
    assert (cache / "r0/rank0.ds41j").stat().st_size == 10


@pytest.mark.parametrize(
    "env",
    [{"VONK_WORLD_SIZE": "4"}, {"VONK_LOCAL_ADDR": "10.0.0.9"}, {"NCCL_IB_HCA": "="}],
    ids=["not-two-sparks", "not-its-own-address", "no-rdma-device"],
)
def test_it_refuses_a_placement_it_cannot_run(pair: Pair, env: dict[str, str]) -> None:
    rank = pair.popen(1, 121000, env)
    rank.communicate(timeout=60)
    assert rank.returncode == 2
    assert pair.log(1) == []


@pytest.mark.parametrize(
    ("mb", "chunk"),
    [(119200, 8192), (119199, 4096), (117200, 4096), (117199, 2048)],
)
def test_the_chunk_follows_the_creators_memory_bars(mb: int, chunk: int) -> None:
    spec = importlib.util.spec_from_file_location(
        "chunk_meet", ADAPTER / "chunk_meet.py"
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.pick(mb) == chunk


def test_a_newer_checkpoint_does_not_move_the_recipe_past_the_creators_kit() -> None:
    """The pack sizes are the creator's for the revision his install.sh names."""
    document = read_recipe_document(RECIPE)
    recipe = read_recipe(document)
    slug = recipe.models[0].model.slug
    pinned = model_document(slug)
    source = read_model(pinned).source
    kit = kit_of(document)
    assert isinstance(source, ModelSource)
    assert kit is not None
    _, kit_commit = kit
    catalog = Catalog(
        ROOT, recipes={recipe.identity.slug: document}, models={slug: pinned}
    )
    newer = "a" * 40
    install = (
        f'HF_REPO="{source.repository.removeprefix("https://huggingface.co/")}"\n'
        f'HF_REV="{source.revision}"\n'
    )

    class Offline:
        def json(self, url: str, provider: str, **_: Any) -> Any:
            raise RuntimeError(f"offline: {url}")

    def targets(provider: str, repo: str) -> Target:
        sha = kit_commit if provider == "github" else newer
        return Target(provider, repo, sha, "2026-12-25", None, None, "u")

    def kit_file(_path: str) -> dict[str, str]:
        content = base64.b64encode(install.encode()).decode()
        return {"encoding": "base64", "content": content}

    result = collect_items(
        catalog,
        recipe.identity.slug,
        Offline(),  # pyright: ignore[reportArgumentType]
        targets,
        Upstream(GitHub(kit_file), HuggingFace(kit_file, commit=lambda _repo: newer)),
    )
    assert result.items == []
    assert result.reasons == []


def test_the_image_changes_with_the_checkpoint_so_no_pack_outlives_it() -> None:
    """The platform keys the pack cache on the image, not on the Model."""
    build = read_recipe(read_recipe_document(RECIPE)).execution.build
    assert copied_context_sources(
        build.context.path, build.dockerfile, "/opt/vonk/kit-lock.json"
    ) == [f"{build.context.path}/kit-lock.json"]

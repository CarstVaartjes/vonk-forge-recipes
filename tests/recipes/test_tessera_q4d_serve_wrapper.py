"""The Q4-dense Kimi recipe's wrapper does what the creator's start.sh does, on the platform's placement.

A fake ``tesserax`` records its argv; a fake ``python3`` stands in for the creator's converter (which is never run
here): it writes the relative links the converter writes, so the wrapper's staging, link check and rename are real.
"""

import os
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any, NamedTuple

import pytest
from documents import model, recipe
from repo_root import ROOT

SLUG = "kimi-k3-1-pro-exlr8-k1-q4d-drowzeys-tessera-four"
CONTEXT = ROOT / "adapters/kimi/drowzeys-tessera-kimi-k31-pro-q4d-four"
REVISION = (
    "a" * 40
)  # the fake run's model revision; the recipe's own is bound in the last test
FAKE_TESSERAX = """#!/bin/bash
printf '%s\\n' "$@" > "$ARGV"
"""
# What the creator's converter does to the destination's links: relative links to the source's entries.
FAKE_CONVERTER = f"""#!{sys.executable}
import os, sys
with open(os.environ["CONVERTED"], "a") as log:
    log.write(" ".join(sys.argv[2:]) + "\\n")
source, destination = (os.path.abspath(p) for p in sys.argv[2:4])
os.makedirs(os.path.join(destination, "dense"), exist_ok=True)
relative = os.path.relpath(source, destination)
if os.environ.get("BROKEN_LINKS"):
    relative = "../" + relative
for item in ("experts", "manifests", "config.json"):
    os.symlink(os.path.join(relative, item), os.path.join(destination, item))
vocab = os.path.relpath(os.path.join(source, "dense", "exlr8-vocab.safetensors"), os.path.join(destination, "dense"))
os.symlink(vocab, os.path.join(destination, "dense", "exlr8-vocab.safetensors"))
"""
HCA = "=rocep1s0f1:1,roceP2p1s0f1:1,rocep1s0f0:1,roceP2p1s0f0:1"


class Start(NamedTuple):
    call: Callable[..., tuple[subprocess.CompletedProcess[str], list[str] | None]]
    cache: Path
    mounts: Path
    converted: Path

    def __call__(self, *args: str, **kwargs: Any):
        return self.call(*args, **kwargs)


@pytest.fixture
def start(tmp_path: Path) -> Start:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "tesserax").write_text(FAKE_TESSERAX)
    (bin_dir / "python3").write_text(FAKE_CONVERTER)
    for fake in bin_dir.iterdir():
        fake.chmod(0o755)
    mounts = tmp_path / "mounts"
    for entry in ("target/experts", "target/manifests", "target/dense", "draft"):
        (mounts / entry).mkdir(parents=True)
    (mounts / "target/config.json").write_text("{}")
    (mounts / "target/dense/exlr8-vocab.safetensors").write_text("vocab")
    script = (CONTEXT / "tessera-q4d-serve").read_text()
    script = script.replace(
        "kit=/opt/vonk/kit/dgx-spark-4x", f"kit={CONTEXT / 'dgx-spark-4x'}"
    )
    script = script.replace("mounts=/models", f"mounts={mounts}")
    wrapper = tmp_path / "q4d-serve"
    wrapper.write_text(script)
    wrapper.chmod(0o755)
    cache = tmp_path / "cache"
    (tmp_path / "tmp").mkdir()

    def call(*args: str, rank: int = 0, world: int = 4, hca: str = HCA, **env: str):
        argv = tmp_path / "argv"
        argv.unlink(missing_ok=True)
        placement = {}
        if world > 1:
            placement = {
                "VONK_RANK": str(rank),
                "VONK_WORLD_SIZE": str(world),
                "VONK_PEER_ADDRS": ",".join(f"10.9.0.{i + 1}" for i in range(world)),
                "VONK_MASTER_PORT": "29555",
                "NCCL_IB_HCA": hca,
            }
        done = subprocess.run(
            [str(wrapper), *args],
            cwd=ROOT,
            env={
                "PATH": f"{bin_dir}:{os.environ['PATH']}",
                "ARGV": str(argv),
                "CONVERTED": str(tmp_path / "converted"),
                "HOME": str(tmp_path / "home"),
                "XDG_CACHE_HOME": str(cache),
                "TMPDIR": str(tmp_path / "tmp"),
                "TESSERA_KERNEL_CACHE": str(tmp_path / "kernels"),
                "VONK_MODEL_REVISION": REVISION,
                **placement,
                **env,
            },
            capture_output=True,
            text=True,
            check=False,
        )
        return done, (argv.read_text().splitlines() if argv.exists() else None)

    return Start(call, cache, mounts, tmp_path / "converted")


SERVE = [
    "--host",
    "0.0.0.0",
    "--port",
    "8080",
    "--max-model-len",
    "524288",
    "--slots",
    "1",
]


def converted_dir(start) -> Path:
    (found,) = (start.cache / "kimi-k31-q4d").glob("*/kimi-k3.1-pro-exlr8-q4d")
    return found


def rendered(start) -> str:
    return (start.cache / "kimi-k31-q4d-run/recipe.toml").read_text()


def test_the_first_start_converts_fills_the_recipe_and_serves_rank_zero(start):
    done, argv = start(*SERVE, "--served-model-name", "kimi-k3.1-pro")
    assert done.returncode == 0, done.stderr
    run = start.cache / "kimi-k31-q4d-run"
    assert argv == [
        "--recipe", str(run), "serve",
        "--host", "0.0.0.0", "--port", "8080", "--served-model-name", "kimi-k3.1-pro",
        "--rank", "0", "--peers", "10.9.0.1:29555,10.9.0.2:29555,10.9.0.3:29555,10.9.0.4:29555",
        "--verbs", "rocep1s0f1,roceP2p1s0f1",
    ]  # fmt: skip
    final = converted_dir(start)
    assert final.name == "kimi-k3.1-pro-exlr8-q4d"
    assert (
        final / "dense/exlr8-vocab.safetensors"
    ).read_text() == "vocab"  # the relative links resolve after the rename
    assert (final / "experts").is_dir()
    assert not list(final.parent.glob("*.partial"))
    text = rendered(start)
    for filled in (
        f'path = "{final}"',
        f'draft = "{start.mounts / "draft"}"',
        "max_model_len = 524288",
        "kv_cache_tokens = 524288",
        "slots = 1",
        "max_batch_rows = 512",
        'weight_dtype = "int4_g32"',
        'head_dtype = "int4_g32"',
        'sum_wire = "fp8"',
        'moe = "tp"',
    ):
        assert filled in text.splitlines(), filled
    template = (CONTEXT / "dgx-spark-4x/recipe.toml").read_text()
    assert len(text.splitlines()) == len(template.splitlines())


def test_a_worker_gets_the_placement_and_no_endpoint_arguments(start):
    done, argv = start(*SERVE, "--served-model-name", "kimi-k3.1-pro", rank=2)
    assert done.returncode == 0, done.stderr
    assert argv == [
        "--recipe", str(start.cache / "kimi-k31-q4d-run"), "serve",
        "--rank", "2", "--peers", "10.9.0.1:29555,10.9.0.2:29555,10.9.0.3:29555,10.9.0.4:29555",
        "--verbs", "rocep1s0f1,roceP2p1s0f1",
    ]  # fmt: skip


def test_context_and_slots_fill_the_creators_placeholders(start):
    done, _ = start("--max-model-len", "262144", "--slots", "2")
    assert done.returncode == 0, done.stderr
    lines = rendered(start).splitlines()
    assert {"max_model_len = 262144", "kv_cache_tokens = 262144", "slots = 2"} <= set(
        lines
    )


def test_a_second_start_reuses_the_converted_directory(start):
    assert start(*SERVE)[0].returncode == 0
    assert start(*SERVE)[0].returncode == 0
    assert len(start.converted.read_text().splitlines()) == 1


def test_a_killed_conversion_is_discarded_and_redone(start):
    leftover = start.cache / "kimi-k31-q4d"
    done, _ = start(*SERVE)
    assert done.returncode == 0, done.stderr
    final = converted_dir(start)
    final.rename(final.with_name(final.name + ".partial"))
    (final.with_name(final.name + ".partial") / "junk").write_text("half")
    done, _ = start(*SERVE)
    assert done.returncode == 0, done.stderr
    assert not (converted_dir(start) / "junk").exists()
    assert len(list(leftover.glob("*/*"))) == 1
    assert len(start.converted.read_text().splitlines()) == 2


def test_a_conversion_of_another_revision_replaces_the_old_one(start):
    assert start(*SERVE)[0].returncode == 0
    other = "1" * 40
    assert start(*SERVE, VONK_MODEL_REVISION=other)[0].returncode == 0
    (key,) = (p.name for p in (start.cache / "kimi-k31-q4d").iterdir())
    assert key.startswith(other)


def test_links_that_do_not_resolve_stop_before_tesserax(start):
    done, argv = start(*SERVE, BROKEN_LINKS="1")
    assert done.returncode == 1
    assert argv is None
    assert not list((start.cache / "kimi-k31-q4d").glob("*/kimi-k3.1-pro-exlr8-q4d"))


@pytest.mark.parametrize(
    ("hca", "verbs"),
    [
        ("=rocep1s0f1:1,roceP2p1s0f1:1", "rocep1s0f1,roceP2p1s0f1"),
        ("=rocep1s0f1:1", "rocep1s0f1"),
        (HCA, "rocep1s0f1,roceP2p1s0f1"),
    ],
)
def test_the_verbs_are_the_first_two_platform_devices(start, hca, verbs):
    done, argv = start(*SERVE, hca=hca)
    assert done.returncode == 0, done.stderr
    assert argv is not None
    assert argv[argv.index("--verbs") + 1] == verbs


@pytest.mark.parametrize(
    "case",
    [
        {"args": ["--tp", "2"]},
        {"args": ["--max-model-len", "big"]},
        {"args": [], "env": {"VONK_MODEL_REVISION": "main"}},
        {"args": [], "hca": ""},
    ],
    ids=[
        "unknown argument",
        "context not a number",
        "unpinned revision",
        "no device list",
    ],
)
def test_input_it_cannot_use_stops_before_tesserax(start, case):
    done, argv = start(*case["args"], hca=case.get("hca", HCA), **case.get("env", {}))
    assert done.returncode != 0
    assert argv is None
    assert not (start.cache / "kimi-k31-q4d").exists()  # stopped before the conversion


def test_the_recipe_binds_the_models_and_the_wrapper_to_the_kit_it_ships():
    document = recipe(SLUG)
    mounted = {}
    for selection in document.models:
        (target,) = {f.mount.target for f in selection.files}
        mounted[target] = model(selection.model.slug).source
    assert set(mounted) == {"/models/target", "/models/draft"}
    environment = {e.name: e.value for e in document.runtime.environment}
    assert environment == {"VONK_MODEL_REVISION": mounted["/models/target"].revision}
    dockerfile = (CONTEXT / "Dockerfile").read_text()
    assert "/opt/vonk/kit/dgx-spark-4x/" in dockerfile
    # The tessera engine word requires its launcher at this path.
    assert document.runtime.entrypoint == ["/opt/vonk/bin/tessera-serve"]
    assert (
        "COPY --chmod=0755 tessera-q4d-serve /opt/vonk/bin/tessera-serve" in dockerfile
    )

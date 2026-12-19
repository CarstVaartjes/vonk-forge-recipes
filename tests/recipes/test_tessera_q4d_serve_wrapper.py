"""The Q4-dense Kimi recipe's wrapper does what the creator's start.sh does, on the platform's placement.

A fake ``tesserax`` records its argv; a fake ``python3`` stands in for the creator's converter (which is never run
here): it writes the relative links the converter writes, so the wrapper's staging, link check and rename are real.
The overlay's ``apply_o_proj.py`` is a fake too, run through the wrapper's real link shim by the fake ``python3``.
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
if sys.argv[1] == "-I":  # the overlay's apply_o_proj.py runs for real, through the wrapper's own shim
    os.execv(sys.executable, [sys.executable, *sys.argv[1:]])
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
# What the creator's apply_o_proj.py does to its destination: links the source's entries (os.link, which the shim
# turns into symlinks) and writes the grafted dense directory.
FAKE_APPLY = """
import argparse, os, sys
from pathlib import Path
ap = argparse.ArgumentParser()
for flag in ("--src", "--dst", "--sidecar"):
    ap.add_argument(flag, type=Path, required=True)
args = ap.parse_args()
with open(os.environ["APPLIED"], "a") as log:
    log.write(" ".join(sys.argv[1:]) + "\\n")
src, dst = args.src.resolve(), args.dst.resolve()
(dst / "dense").mkdir(parents=True)
os.link(src / "config.json", dst / "config.json")
os.link(src / "dense/exlr8-vocab.safetensors", dst / "dense/exlr8-vocab.safetensors")
for item in ("experts", "manifests"):
    os.symlink(os.path.relpath(src / item, dst), dst / item)
"""
REVISION_OVERLAY = "b" * 40
OVERLAY = {
    "KEYS_O_PROJ_SIDECAR": "SIDECAR",
    "VONK_OVERLAY_REVISION": REVISION_OVERLAY,
}
HCA = "=rocep1s0f1:1,roceP2p1s0f1:1,rocep1s0f0:1,roceP2p1s0f0:1"


class Start(NamedTuple):
    call: Callable[..., tuple[subprocess.CompletedProcess[str], list[str] | None]]
    cache: Path
    mounts: Path
    converted: Path
    applied: Path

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
    (mounts / "overlay").mkdir()
    (mounts / "overlay/apply_o_proj.py").write_text(FAKE_APPLY)
    (mounts / "overlay/o_proj_l10_70_k10.safetensors").write_text("sidecar")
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
                "APPLIED": str(tmp_path / "applied"),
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

    return Start(call, cache, mounts, tmp_path / "converted", tmp_path / "applied")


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


def overlay(start) -> dict[str, str]:
    return {
        **OVERLAY,
        "KEYS_O_PROJ_SIDECAR": str(
            start.mounts / "overlay/o_proj_l10_70_k10.safetensors"
        ),
    }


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


def test_an_overlay_is_applied_to_a_copy_that_the_converter_reads(start):
    done, argv = start(*SERVE, **overlay(start))
    assert done.returncode == 0, done.stderr
    assert argv is not None
    (grafted,) = (start.cache / "kimi-k31-q4d-keys").glob("*/kimi-k3.1-pro-exlr8-ablit")
    (final,) = (start.cache / "kimi-k31-q4d-keys").glob("*/kimi-k3.1-pro-exlr8-q4d")
    key = final.parent.name
    assert key.startswith(f"{REVISION}-")
    assert REVISION_OVERLAY in key
    assert start.applied.read_text().split() == [
        "--src", str((start.mounts / "target").resolve()),
        "--dst", f"{grafted}.partial",
        "--sidecar", str(start.mounts / "overlay/o_proj_l10_70_k10.safetensors"),
    ]  # fmt: skip
    # The converter's input is the graft, not the release; its links resolve through the graft's links.
    assert start.converted.read_text().split()[0] == str(grafted)
    assert (
        grafted / "config.json"
    ).is_symlink()  # os.link became a symlink: /models is another device
    assert (final / "dense/exlr8-vocab.safetensors").read_text() == "vocab"
    assert not list(final.parent.glob("*.partial"))
    assert not (start.cache / "kimi-k31-q4d").exists()
    assert f'path = "{final}"' in rendered(start).splitlines()


def test_an_overlay_is_reused_and_a_stock_start_leaves_it_alone(start):
    assert start(*SERVE, **overlay(start))[0].returncode == 0
    assert start(*SERVE, **overlay(start))[0].returncode == 0
    assert len(start.applied.read_text().splitlines()) == 1
    assert len(start.converted.read_text().splitlines()) == 1
    assert start(*SERVE)[0].returncode == 0
    assert len(list((start.cache / "kimi-k31-q4d-keys").glob("*/*"))) == 2
    assert len(start.applied.read_text().splitlines()) == 1  # stock never applies


def test_a_killed_graft_is_discarded_and_redone(start):
    assert start(*SERVE, **overlay(start))[0].returncode == 0
    (grafted,) = (start.cache / "kimi-k31-q4d-keys").glob("*/kimi-k3.1-pro-exlr8-ablit")
    (final,) = (start.cache / "kimi-k31-q4d-keys").glob("*/kimi-k3.1-pro-exlr8-q4d")
    grafted.rename(grafted.with_name(grafted.name + ".partial"))
    (grafted.with_name(grafted.name + ".partial") / "junk").write_text("half")
    final.rename(final.with_name(final.name + ".partial"))
    assert start(*SERVE, **overlay(start))[0].returncode == 0
    assert not (grafted / "junk").exists()
    assert len(start.applied.read_text().splitlines()) == 2


def test_stock_runs_no_overlay_step(start):
    assert start(*SERVE)[0].returncode == 0
    assert not start.applied.exists()
    assert not (start.cache / "kimi-k31-q4d-keys").exists()


@pytest.mark.parametrize(
    "case",
    ["no overlay revision", "no sidecar", "no apply script"],
)
def test_an_overlay_it_cannot_use_stops_before_the_graft(start, case):
    env = overlay(start)
    if case == "no overlay revision":
        env["VONK_OVERLAY_REVISION"] = "main"
    elif case == "no sidecar":
        env["KEYS_O_PROJ_SIDECAR"] = str(start.mounts / "overlay/missing")
    else:
        (start.mounts / "overlay/apply_o_proj.py").unlink()
    done, argv = start(*SERVE, **env)
    assert done.returncode == 2
    assert argv is None
    assert not start.applied.exists()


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


def test_the_abliterated_recipe_adds_the_overlay_to_the_stock_one():
    stock, keys = (
        recipe(SLUG),
        recipe("kimi-k3-1-pro-k1-q4d-keys-abliterated-drowzeys-tessera-four"),
    )
    mounted = {}
    for selection in keys.models:
        (target,) = {f.mount.target for f in selection.files}
        mounted[target] = model(selection.model.slug)
    assert set(mounted) == {"/models/target", "/models/draft", "/models/overlay"}
    paths = {f.path for f in mounted["/models/overlay"].files}
    sidecar, applier = "o_proj_l10_70_k10.safetensors", "apply_o_proj.py"
    assert {sidecar, applier} <= paths
    environment = {e.name: e.value for e in keys.runtime.environment}
    revision = mounted["/models/overlay"].source.revision
    assert environment == {
        **{e.name: e.value for e in stock.runtime.environment},
        "KEYS_O_PROJ_SIDECAR": f"/models/overlay/{sidecar}",
        "VONK_OVERLAY_REVISION": revision,
    }
    assert keys.execution.build.dockerfile == stock.execution.build.dockerfile
    assert keys.runtime.entrypoint == stock.runtime.entrypoint

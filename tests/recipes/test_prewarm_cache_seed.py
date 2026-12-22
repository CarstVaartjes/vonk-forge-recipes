"""A baked cache that a workload copies at start is readable and never fatal.

The platform runs every workload as its own runtime user, never the image's
(spark-3542: uid 128, gid 127). ``cp -a`` keeps the upstream owner's private
modes, so a seed copied from ``/opt/vonk/prewarm`` failed with ``Permission
denied`` and the workload never started (230 failed starts of
ornith-1-5-35b-a3b-nvfp4-w4a16-r0b0tlab-sglang-single).
"""

from __future__ import annotations

import hashlib
import importlib.machinery
import importlib.util
import inspect
import json
import os
import re
import subprocess
import sys
import types
from pathlib import Path

import pytest
from own_adapter_files import own_adapter_files
from repo_root import ROOT

PREWARM = "/opt/vonk/prewarm"
#: Launchers that copy a baked cache at start, each with a behavioural test here.
SEEDING_LAUNCHERS = {"adapters/nvidia/r0b0tlab-ornith-sglang-single/sglang-serve"}
#: Mandatory image-baked RoCE proxy library copied into the writable cache; tested below.
PROXY_CACHE_COPIERS = {"adapters/glm/tonyd2wild-knapcio-tp2-dual/vllm-wrapper.py"}
#: Image-built CUDA extensions copied into the writable torch cache; tested below.
EXTENSION_SEEDERS = {
    "adapters/mistral/prestonlogan-hibana-nemochonk-single/hibana-serve",
    "adapters/qwen/blackwellboy-be-hibana-single/hibana-serve",
    "adapters/qwen/prestonlogan-hibana-flashnext-single/hibana-serve",
}


# Mandatory generated kits have different failure semantics from optional prewarm seeds.
# Their replacement/reuse boundary is exercised by test_native_kit_replacement below.
NATIVE_KIT_BUILDERS = {
    "adapters/deepseek/blackfold-1017-tensorfold-tp2/prepare_cache.py",
    "adapters/deepseek/tonyd2wild-1017-tensorfold-tp2/prepare_cache.py",
    "adapters/deepseek/tonyd2wild-1017-tensorfold-tp4/prepare_cache.py",
    "adapters/deepseek/mia-1017-tensorfold-four/prepare_cache.py",
    "adapters/deepseek/bertholomus-1017-tensorfold-tp4/prepare_cache.py",
}


def _own_sources() -> list[Path]:
    return [path for path in own_adapter_files() if path.stat().st_size < 1_000_000]


def _text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return ""


def test_every_image_that_bakes_a_prewarm_cache_makes_it_readable() -> None:
    dockerfiles = [path for path in _own_sources() if path.name == "Dockerfile"]
    baking = [path for path in dockerfiles if PREWARM in _text(path)]
    assert baking, "the guard no longer sees any prewarm image"
    for path in baking:
        assert re.search(
            rf"chmod\s+-R\s+a\+rX\s+{re.escape(PREWARM)}\b", _text(path)
        ), f"{path.relative_to(ROOT)}: {PREWARM} must be readable by the runtime user"


def test_every_launcher_that_copies_a_cache_at_start_is_tested_here() -> None:
    copying = {
        path.relative_to(ROOT).as_posix()
        for path in _own_sources()
        if "copytree(" in _text(path)
    }
    assert copying == (
        SEEDING_LAUNCHERS
        | NATIVE_KIT_BUILDERS
        | PROXY_CACHE_COPIERS
        | EXTENSION_SEEDERS
    )


def _launcher(relative: str):
    path = ROOT / relative
    loader = importlib.machinery.SourceFileLoader("launcher_under_test", str(path))
    spec = importlib.util.spec_from_loader(loader.name, loader)
    assert spec is not None
    module = importlib.util.module_from_spec(spec)
    loader.exec_module(module)
    return module


@pytest.mark.parametrize("relative", sorted(SEEDING_LAUNCHERS))
def test_a_readable_seed_is_copied_once(tmp_path: Path, relative: str) -> None:
    launcher = _launcher(relative)
    source = tmp_path / "prewarm" / "sglang" / "flashinfer"
    source.mkdir(parents=True)
    (source / "rank_tp0_pp0_dp0.json").write_text("{}", encoding="utf-8")
    target = tmp_path / "cache" / "sglang"

    launcher.seed(tmp_path / "prewarm" / "sglang", target)

    assert (target / "flashinfer" / "rank_tp0_pp0_dp0.json").read_text() == "{}"
    assert (target / ".vonk-prewarmed").is_file()


@pytest.mark.skipif(
    os.geteuid() == 0, reason="root reads any file; the refusal needs another user"
)
@pytest.mark.parametrize("relative", sorted(SEEDING_LAUNCHERS))
def test_an_unreadable_seed_starts_without_it(
    tmp_path: Path, relative: str, capsys: pytest.CaptureFixture[str]
) -> None:
    launcher = _launcher(relative)
    source = tmp_path / "prewarm" / "sglang"
    source.mkdir(parents=True)
    private = source / "rank_tp0_pp0_dp0.json"
    private.write_text("{}", encoding="utf-8")
    private.chmod(0)  # another user cannot read the owner's 0600 file
    target = tmp_path / "cache" / "sglang"
    try:
        launcher.seed(source, target)
    finally:
        private.chmod(0o600)

    assert not (target / ".vonk-prewarmed").exists()
    assert "starting without it" in capsys.readouterr().err


@pytest.mark.parametrize("relative", sorted(NATIVE_KIT_BUILDERS))
def test_native_kit_replacement_keeps_verified_cache_on_failure(
    tmp_path, relative, monkeypatch
):

    module = _launcher(relative)
    source = tmp_path / "source"
    source.mkdir()
    (source / "vision").mkdir()
    (source / "VONK_SOURCE_SHA256").write_text("first source")
    rope, bias = b"rope bytes", b"bias bytes"
    (source / "rope.json").write_text(
        json.dumps({"rope.f32": hashlib.sha256(rope).hexdigest()})
    )
    monkeypatch.setattr(module, "BIAS_SHA256", hashlib.sha256(bias).hexdigest())
    destination = tmp_path / "kit"
    calls = []

    # A kit whose image bias is a Model file copies it instead of generating it.
    copied = "bias" in inspect.signature(module.prepare_kit).parameters
    extra = []
    if copied:
        (tmp_path / "bias.safetensors").write_bytes(bias)
        extra = [tmp_path / "bias.safetensors"]
        monkeypatch.setattr(module, "BIAS_SIZE", len(bias))

    def generate(command, check):
        assert check
        calls.append(command)
        if command[1].endswith("make_rope.py"):
            (Path(command[-1]) / "rope.f32").write_bytes(rope)
        else:
            Path(command[-1]).write_bytes(bias)

    monkeypatch.setattr(module.subprocess, "run", generate)
    module.prepare_kit(tmp_path, destination, source, tmp_path, *extra)
    receipt = (destination / "vonk-generated.json").read_bytes()
    module.prepare_kit(tmp_path, destination, source, tmp_path, *extra)
    assert len(calls) == (1 if copied else 2)
    (source / "VONK_SOURCE_SHA256").write_text("second source")

    def interrupted(command, check):
        raise subprocess.CalledProcessError(1, command)

    monkeypatch.setattr(module.subprocess, "run", interrupted)
    with pytest.raises(subprocess.CalledProcessError):
        module.prepare_kit(tmp_path, destination, source, tmp_path, *extra)
    assert (destination / "vonk-generated.json").read_bytes() == receipt
    assert (destination / "rope.f32").read_bytes() == rope
    monkeypatch.setattr(module.subprocess, "run", generate)
    module.prepare_kit(tmp_path, destination, source, tmp_path, *extra)
    assert (
        json.loads((destination / "vonk-generated.json").read_text())["source"]
        == "second source"
    )
    (destination / "rope.f32").unlink()
    module.prepare_kit(tmp_path, destination, source, tmp_path, *extra)
    assert (destination / "rope.f32").read_bytes() == rope


@pytest.mark.parametrize("relative", sorted(PROXY_CACHE_COPIERS))
def test_proxy_cache_is_copied_once_and_kept(
    tmp_path: Path, relative: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Only the definitions: the rest of the file validates the launch and replaces the process.
    head = (ROOT / relative).read_text().split("\narguments = sys.argv[1:]")[0]
    # A script knows its own path; the launcher imports peer_watch.py beside it.
    module: dict[str, object] = {
        "__name__": "launcher_under_test",
        "__file__": str(ROOT / relative),
    }
    exec(compile(head, relative, "exec"), module)  # noqa: S102
    prebuilt = tmp_path / "image-proxy"
    prebuilt.mkdir()
    (prebuilt / "proxy.so").write_bytes(b"built")
    real_path = module["Path"]

    def redirect(value: str) -> Path:
        if value == "/opt/glm-roce-b12x/proxy-cache":
            return prebuilt
        return real_path(value)  # type: ignore[operator]

    module["Path"] = redirect
    module["CACHE"] = tmp_path / "cache"
    (tmp_path / "cache").mkdir()
    monkeypatch.delenv("B12X_ROCE_CACHE_DIR", raising=False)

    module["_prepare_proxy"]()  # type: ignore[operator]
    proxy = tmp_path / "cache" / "roce-proxy"
    assert (proxy / "proxy.so").read_bytes() == b"built"
    assert os.environ["B12X_ROCE_CACHE_DIR"] == str(proxy)

    (proxy / "proxy.so").write_bytes(b"compiled later")
    module["_prepare_proxy"]()  # type: ignore[operator]
    assert (proxy / "proxy.so").read_bytes() == b"compiled later"
    assert not list((tmp_path / "cache").glob(".tmp-*"))


@pytest.mark.parametrize("relative", sorted(EXTENSION_SEEDERS))
def test_prebuilt_extensions_are_copied_once_and_kept(
    tmp_path: Path, relative: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The launcher imports the engine at module level; only its copying is under test.
    for name in ("hibana", "hibana.api", "hibana.api.server"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    sys.modules["hibana.api.server"].serve = lambda **_: None  # type: ignore[attr-defined]
    launcher = _launcher(relative)
    prebuilt = tmp_path / "image"
    for name in ("hibana_a", "hibana_b"):
        (prebuilt / name).mkdir(parents=True)
        (prebuilt / name / "build.so").write_bytes(name.encode())
    cache = tmp_path / "cache"
    (cache / "hibana_a").mkdir(parents=True)
    (cache / "hibana_a" / "build.so").write_bytes(b"compiled later")

    launcher.seed_extensions(prebuilt, cache)
    launcher.seed_extensions(prebuilt, cache)

    assert (cache / "hibana_b" / "build.so").read_bytes() == b"hibana_b"
    assert (cache / "hibana_a" / "build.so").read_bytes() == b"compiled later"
    assert sorted(path.name for path in cache.iterdir()) == ["hibana_a", "hibana_b"]

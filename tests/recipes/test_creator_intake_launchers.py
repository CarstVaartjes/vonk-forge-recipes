"""Exercise managed configuration and native placement at new launcher boundaries."""

import argparse
import ast
import importlib.util
import json
import os
import runpy
import stat
import subprocess
import sys
import types
from pathlib import Path

import pytest
from repo_root import ROOT


@pytest.mark.parametrize("profile", ["c2", "c4", "c2-vit-off"])
def test_flash_next_profile_receives_platform_endpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, profile: str
) -> None:

    # The pinned upstream parser accepts only profile, sources and print. The
    # platform appends only --host and --port to every SGLang load (canonical.py);
    # memory comes from the profile, so no --mem-fraction-static is sent here.
    entrypoint = types.SimpleNamespace()
    entrypoint.MODEL_PATH = "/model"
    entrypoint.PLE_DIR_ROOT = "/cache/ple"
    entrypoint.SERVE_HOST = "0.0.0.0"
    entrypoint.SERVE_PORT = 30000

    def build_argv(profile, sources):
        return [
            "sglang",
            "serve",
            "--model-path",
            entrypoint.MODEL_PATH,
            "--host",
            entrypoint.SERVE_HOST,
            "--port",
            str(entrypoint.SERVE_PORT),
            "--mem-fraction-static",
            "0.9",
            "--speculative-num-steps",
            "3",
        ]

    entrypoint.build_argv = build_argv
    captured = []

    def main(argv):
        parser = argparse.ArgumentParser()
        parser.add_argument("--profile", required=True)
        parser.add_argument("--sources", required=True)
        args = parser.parse_args(argv)
        assert args.profile == profile
        assert args.sources == "sources.json"
        captured.extend(entrypoint.build_argv(args.profile, args.sources))
        return 0

    entrypoint.main = main
    runtime = types.ModuleType("runtime")
    runtime.__dict__["entrypoint"] = entrypoint
    monkeypatch.setitem(sys.modules, "runtime", runtime)

    # The creator's check, copied from patches/sglang.patch at 1dc3c2f0.
    class PleCacheError(Exception):
        pass

    def require_single(st, what):
        if stat.S_ISLNK(st.st_mode):
            raise PleCacheError(f"{what} is a symlink")
        if not stat.S_ISREG(st.st_mode):
            raise PleCacheError(f"{what} is not a regular file")
        if st.st_nlink != 1:
            raise PleCacheError(
                f"{what} must have exactly one hard link (got {st.st_nlink})"
            )

    ple_cache = types.ModuleType("sglang.srt.models.qwen4_exp_ple_cache")
    ple_cache.__dict__["_require_regular_single_link"] = require_single
    models = types.ModuleType("sglang.srt.models")
    models.__dict__["qwen4_exp_ple_cache"] = ple_cache
    for name, module in (
        ("sglang", types.ModuleType("sglang")),
        ("sglang.srt", types.ModuleType("sglang.srt")),
        ("sglang.srt.models", models),
        ("sglang.srt.models.qwen4_exp_ple_cache", ple_cache),
    ):
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(os, "chdir", lambda path: None)
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "sglang-serve",
            "--profile",
            profile,
            "--sources",
            "sources.json",
            "--host",
            "127.0.0.1",
            "--port",
            "31000",
        ],
    )
    for name in (
        "config.json",
        "model.safetensors.index.json",
        "model-fp8-mtp-ple.safetensors",
    ):
        (tmp_path / name).touch()
    source = (
        ROOT / "adapters/qwen/r0b0tlab-flash-next-sglang-single/flash-next-serve"
    ).read_text()
    launcher = tmp_path / "launcher"
    launcher.write_text(
        source.replace('Path("/models")', f"Path({str(tmp_path)!r})").replace(
            'Path("/outputs/cache")', f"Path({str(tmp_path / 'cache')!r})"
        )
    )
    with pytest.raises(SystemExit) as ended:
        runpy.run_path(str(launcher), run_name="__main__")
    assert ended.value.code == 0
    # Upstream prepares the PLE table by walking this path one component at a
    # time without following links, so it must be a real directory under the
    # platform cache, never the image's /cache symlink.
    ple_root = Path(entrypoint.PLE_DIR_ROOT)
    assert ple_root == tmp_path / "cache" / "ple"
    assert ple_root.is_dir()
    assert ple_root.resolve() == ple_root
    # Platform model files are shared hard links: only the source may have several.
    linked = tmp_path / "linked"
    linked.touch()
    os.link(linked, tmp_path / "linked-again")
    shared = linked.stat()
    assert shared.st_nlink == 2
    ple_cache._require_regular_single_link(shared, "source")
    with pytest.raises(PleCacheError):
        ple_cache._require_regular_single_link(shared, "cached table")
    not_regular = os.stat_result((stat.S_IFDIR | 0o755, *tuple(shared)[1:]))
    with pytest.raises(PleCacheError, match="not a regular file"):
        ple_cache._require_regular_single_link(not_regular, "source")
    for flag, value in (
        ("--model-path", str(tmp_path)),
        ("--host", "127.0.0.1"),
        ("--port", "31000"),
        ("--mem-fraction-static", "0.9"),
        ("--speculative-num-steps", "3"),
    ):
        assert captured.count(flag) == 1
        assert captured[captured.index(flag) + 1] == value


@pytest.mark.parametrize(
    ("profile", "context", "vision", "cache"),
    [("vision", 4096, True, "FP16"), ("long", 262144, False, "Q4")],
)
def test_minicpm_profile_writes_cache_without_mutating_model(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    profile: str,
    context: int,
    vision: bool,
    cache: str,
) -> None:
    adapter = ROOT / "adapters/minicpm/vcruz305-exl3-single"
    spec = importlib.util.spec_from_file_location("common", adapter / "tools/common.py")
    assert spec
    assert spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setitem(sys.modules, "common", module)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    monkeypatch.setattr(
        sys, "argv", ["launcher", "--profile", profile, "--max-seq-len", str(context)]
    )
    monkeypatch.setattr(os, "chdir", lambda path: None)
    calls = []
    monkeypatch.setattr(
        os, "execv", lambda executable, argv: calls.append((executable, argv))
    )
    runpy.run_path(str(adapter / "exllamav3-serve"), run_name="__main__")
    config = tmp_path / "minicpm-tabby/config.yml"
    lines = config.read_text().splitlines()
    assert f"  vision: {json.dumps(vision)}" in lines
    assert f"  max_seq_len: {context}" in lines
    assert f'  cache_mode: "{cache}"' in lines
    assert (tmp_path / "minicpm-tabby/models/MiniCPM-V-4.7").readlink() == Path(
        "/models/target"
    )
    assert calls[0][1][-2:] == ["--config", str(config)]


@pytest.mark.parametrize("valid", [False, True])
def test_fp4_dual_binds_controller_placement(tmp_path: Path, valid: bool) -> None:
    package = tmp_path / "vllm/entrypoints/cli"
    package.mkdir(parents=True)
    (package / "main.py").write_text(
        "import json, sys\nprint(json.dumps(sys.argv[1:]))\n"
    )
    env = dict(
        os.environ,
        PYTHONPATH=str(tmp_path),
        VONK_LOCAL_ADDR="192.0.2.2",
        VONK_MASTER_ADDR="192.0.2.1" if valid else "bad",
        VONK_MASTER_PORT="29500",
    )
    recipe = json.loads(
        (
            ROOT / "recipes/qwen3-8-flash-next-fp4-local-nvidia-vllm-dual.json"
        ).read_text()
    )
    prefix = recipe["runtime"]["entrypoint"][1:]
    assert prefix == ["serve", "/models"]
    argv = [
        *["/models/target" if value == "/models" else value for value in prefix],
        "--nnodes",
        "2",
        "--node-rank",
        "1",
        "--headless",
    ]
    result = subprocess.run(
        [
            sys.executable,
            str(
                ROOT
                / "adapters/nvidia/qwen3-8-flash-next-fp4-local-nvidia-vllm-dual/vllm-wrapper"
            ),
            *argv,
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    if valid:
        assert result.returncode == 0
        assert json.loads(result.stdout) == [
            *argv,
            "--master-addr",
            "192.0.2.1",
            "--master-port",
            "29500",
        ]
    else:
        assert result.returncode != 0
        assert not result.stdout


@pytest.mark.parametrize(
    "adapter",
    [
        "inkling/atakann-inkling2-mini-sglang-single",
        "minimax/atakann-h3-image-pe-sglang-single",
    ],
)
def test_atakann_sglang_launcher_execs_the_server(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, adapter: str
) -> None:
    (tmp_path / "config.json").touch()
    launcher = tmp_path / "sglang-serve"
    launcher.write_text(
        (ROOT / "adapters" / adapter / "sglang-serve")
        .read_text()
        .replace('Path("/models")', f"Path({str(tmp_path)!r})")
    )
    arguments = ["--model-path", str(tmp_path), "--port", "30000"]
    monkeypatch.setattr(sys, "argv", [str(launcher), *arguments])
    calls: list[tuple[str, tuple[str, ...]]] = []
    monkeypatch.setattr(os, "execv", lambda path, argv: calls.append((path, argv)))
    runpy.run_path(str(launcher), run_name="__main__")
    assert calls == [
        (sys.executable, (sys.executable, "-m", "sglang.launch_server", *arguments))
    ]


def test_ling_two_spark_launcher_advertises_the_fabric_address(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # SGLang's cross-node message queue binds SGLANG_HOST_IP, or else the default-route LAN
    # address, where the Spark firewall drops the workload's replies.
    (tmp_path / "config.json").touch()
    launcher = tmp_path / "sglang-serve"
    launcher.write_text(
        (ROOT / "adapters/ling/atakann-ling3-flash-sglang/sglang-serve")
        .read_text()
        .replace('Path("/models")', f"Path({str(tmp_path)!r})")
    )
    for name, value in {
        "VONK_LOCAL_ADDR": "192.0.2.2",
        "VONK_MASTER_ADDR": "192.0.2.1",
        "VONK_MASTER_PORT": "29500",
        "NCCL_SOCKET_IFNAME": "eth0",
        "NCCL_IB_HCA": "roce0",
        "GLOO_SOCKET_IFNAME": "eth0",
        # A stale value is replaced; teardown restores the real environment.
        "SGLANG_HOST_IP": "198.51.100.9",
    }.items():
        monkeypatch.setenv(name, value)
    placement = ["--nnodes", "2", "--node-rank", "1", "--dist-init-addr"]
    monkeypatch.setattr(
        sys, "argv", [str(launcher), *placement, "VONK_MASTER_ADDR:VONK_MASTER_PORT"]
    )
    calls: list[tuple[str, ...]] = []
    monkeypatch.setattr(
        os,
        "execv",
        lambda path, argv: calls.append((*argv, os.environ["SGLANG_HOST_IP"])),
    )
    runpy.run_path(str(launcher), run_name="__main__")
    assert calls == [
        (
            sys.executable,
            "-m",
            "sglang.launch_server",
            *placement,
            "192.0.2.1:29500",
            "192.0.2.2",
        )
    ]


def test_no_python_launcher_runs_an_engine_at_module_level() -> None:
    """A spawned engine child re-runs its parent's main file: a top-level runpy launch starts it again."""
    offenders = []
    for path in (ROOT / "adapters").rglob("*"):
        if not path.is_file() or "third_party" in path.parts:
            continue
        data = path.read_bytes()
        if b"runpy" not in data:
            continue
        if not (
            path.suffix == ".py"
            or (data.startswith(b"#!") and b"python" in data.split(b"\n", 1)[0])
        ):
            continue
        try:
            tree = ast.parse(data.decode())
        except (SyntaxError, UnicodeDecodeError):
            continue
        for node in tree.body:
            call = node.value if isinstance(node, ast.Expr) else None
            if (
                isinstance(call, ast.Call)
                and isinstance(call.func, ast.Attribute)
                and call.func.attr in {"run_module", "run_path"}
                and isinstance(call.func.value, ast.Name)
                and call.func.value.id == "runpy"
            ):
                offenders.append(str(path.relative_to(ROOT)))
    assert offenders == []

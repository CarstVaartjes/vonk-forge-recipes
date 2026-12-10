"""Enntity's SparkGLM (Atlas) placement wrapper, run on the recipe's own arguments against a stand-in serve.py.

``atlas-serve`` maps the platform placement onto the creator's managed-container contract, runs the creator's
``serve.main()`` and execs what it would exec, with the bind, port, context, fabric variables and CUDA cache the
platform owns. The stand-in mirrors only the creator interface the wrapper relies on (``launch``, ``profile_path``,
``world_size``, ``main`` through the module's ``os``); the image build runs ``atlas-serve --check`` against the real one.
"""

import importlib.machinery
import importlib.util
import json
import os
import sys
import types
from pathlib import Path

import pytest
from repo_root import ROOT

from recipe_tooling.qualification.documents import recipe

ADAPTER = ROOT / "adapters/glm/enntity-atlas-sparkglm"
SLUG = "glm-5-3-flash-fp4-local-dflash2-enntity-atlas-dual"
ADDRS = ["192.168.100.11", "192.168.100.12"]
PLATFORM_HCA = "=rocep1s0f1:1,roceP2p1s0f1:1"

STAND_IN_SERVE = """
import ipaddress, json, os, re
from pathlib import Path

def world_size(profile):
    return int(next(a for a in profile["server_argv"] if a.startswith("--world-size=")).split("=", 1)[1])

def profile_path(environ, here):
    return here / "profiles" / f"{environ.get('SPARKGLM_PROFILE', '4x512k')}.json"

def launch(environ, profile):
    rank = environ["NODE_RANK"]
    assert rank in [str(r) for r in range(world_size(profile))]
    master = str(ipaddress.ip_address(environ["MASTER_ADDR"]))
    hcas = environ["FABRIC_HCA"].split(",")
    assert all(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", h) for h in hcas), hcas
    assert re.fullmatch(r"[A-Za-z0-9_.:-]+", environ["FABRIC_INTERFACE"])
    env = {k: v for k, v in environ.items() if not k.startswith("ATLAS_")}
    env.update(profile["environment"])
    env["NCCL_SOCKET_IFNAME"] = environ["FABRIC_INTERFACE"]
    env["NCCL_IB_HCA"] = env["ATLAS_RDMA_RAILS"] = ",".join(hcas)
    if environ.get("SPARKGLM_KV_SHARD") == "1":
        env["ATLAS_GLM_KV_SHARD"] = "1"
    model, drafter = environ["MODEL_PATH"], environ["DRAFTER_PATH"]
    args = [a.replace("${model}", model).replace("${drafter}", drafter) for a in profile["server_argv"]]
    args += [f"--rank={rank}", f"--master-addr={master}", f"--master-port={environ.get('MASTER_PORT', '29510')}",
             "--bind=127.0.0.1", f"--port={8893 + int(rank)}",
             f"--model-name={environ.get('SERVED_MODEL_NAME', 'glm-5.3-flash-atlas')}"]
    return ["/usr/local/bin/spark", *args], env

def main():
    here = Path(__file__).resolve().parent
    profile = profile_path(os.environ, here)
    argv, env = launch(os.environ, json.loads(profile.read_text()))
    os.execve(argv[0], argv, env)
"""


def _profile(world: int) -> dict[str, object]:
    return {
        "environment": {"CUDA_CACHE_PATH": "/atlas-cuda-cache", "NCCL_PROTO": "Simple"},
        "server_argv": [
            "serve",
            "${model}",
            f"--world-size={world}",
            "--max-seq-len=524288",
            "--dflash",
            "--draft-model=${drafter}",
        ],
    }


@pytest.fixture
def wrapper(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """The wrapper module over a stand-in /opt/atlas, with peer_watch's exec captured."""
    atlas = tmp_path / "atlas"
    (atlas / "profiles").mkdir(parents=True)
    (atlas / "serve.py").write_text(STAND_IN_SERVE)
    (atlas / "profiles/4x1m.json").write_text(json.dumps(_profile(2)))
    (atlas / "profiles/4x1m-tp4.json").write_text(json.dumps(_profile(4)))
    execs: list[tuple[str, list[str], dict[str, str]]] = []
    watch = types.ModuleType("peer_watch")
    vars(watch)["exec_engine"] = lambda path, argv: execs.append(
        (path, list(argv), dict(os.environ))
    )
    monkeypatch.setitem(sys.modules, "peer_watch", watch)
    # The wrapper hands the engine its environment through os.environ (peer_watch execs with it): a copy here.
    monkeypatch.setattr(os, "environ", dict(os.environ))
    loader = importlib.machinery.SourceFileLoader(
        "atlas_serve", str(ADAPTER / "atlas-serve")
    )
    spec = importlib.util.spec_from_loader("atlas_serve", loader)
    assert spec is not None
    module = importlib.util.module_from_spec(spec)
    loader.exec_module(module)
    monkeypatch.setattr(module, "SERVE", atlas / "serve.py")
    return types.SimpleNamespace(main=module.main, execs=execs)


def _recipe_argv() -> list[str]:
    """The recipe's arguments as the Controller renders them, plus the bind it adds (canonical.py)."""
    document = recipe(SLUG)
    assert document.runtime.entrypoint == ["/opt/vonk/bin/atlas-serve"]
    rendered: list[str] = []
    for argument in document.runtime.arguments:
        value = (
            getattr(document.settings, argument.setting).value
            if argument.setting
            else argument.value
        )
        if value is True:
            rendered.append(f"--{argument.name}")
        elif value is not False:
            rendered += [f"--{argument.name}", str(value)]
    return [*rendered, "--host", "0.0.0.0"]


def _placement(monkeypatch: pytest.MonkeyPatch, rank: int, cache: Path) -> None:
    for name, value in {
        "VONK_WORLD_SIZE": "2",
        "VONK_RANK": str(rank),
        "VONK_LOCAL_ADDR": ADDRS[rank],
        "VONK_MASTER_ADDR": ADDRS[0],
        "VONK_PEER_ADDRS": ",".join(ADDRS),
        "VONK_MASTER_PORT": "29500",
        "NCCL_SOCKET_IFNAME": "=enp1s0f1np1",
        "NCCL_IB_HCA": PLATFORM_HCA,
        "NCCL_IB_GID_INDEX": "3",
        "XDG_CACHE_HOME": str(cache),
        "ATLAS_TUNING_FROM_HOST": "1",
    }.items():
        monkeypatch.setenv(name, value)
    monkeypatch.delenv("CUDA_CACHE_PATH", raising=False)


def test_rank0_serves_the_platform_bind_port_and_context_on_the_creator_launch(
    wrapper, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _placement(monkeypatch, 0, tmp_path / "cache")
    recipe_argv = _recipe_argv()
    wrapper.main(recipe_argv)
    [(path, argv, env)] = wrapper.execs
    context = recipe_argv[recipe_argv.index("--max-seq-len") + 1]
    assert path == "/usr/local/bin/spark"
    assert "--bind=0.0.0.0" in argv
    assert "--port=8893" in argv
    assert f"--max-seq-len={context}" in argv
    assert "--max-seq-len=524288" not in argv  # the stand-in profile's own window
    assert {"--rank=0", f"--master-addr={ADDRS[0]}", "--master-port=29500"} <= set(argv)
    assert "--model-name=glm-5.3-flash-atlas" in argv
    assert {"/models/target", "--draft-model=/models/drafter"} <= set(argv)
    # The platform's fabric binding wins over the creator's copies; the rails reach the engine whole.
    assert env["NCCL_IB_HCA"] == PLATFORM_HCA
    assert env["NCCL_SOCKET_IFNAME"] == "=enp1s0f1np1"
    assert env["ATLAS_RDMA_RAILS"] == "rocep1s0f1,roceP2p1s0f1"
    assert env["ATLAS_GLM_KV_SHARD"] == "1"
    assert env["NCCL_PROTO"] == "Simple"
    assert "ATLAS_TUNING_FROM_HOST" not in env  # the creator's strip still applies
    assert env["CUDA_CACHE_PATH"] == str(tmp_path / "cache/cuda")
    assert (tmp_path / "cache/cuda").is_dir()


def test_a_worker_keeps_its_listener_on_loopback_at_the_platform_port(
    wrapper, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _placement(monkeypatch, 1, tmp_path / "cache")
    monkeypatch.setenv("CUDA_CACHE_PATH", str(tmp_path / "platform-cuda"))
    wrapper.main(_recipe_argv())
    [(_path, argv, env)] = wrapper.execs
    assert "--bind=127.0.0.1" in argv
    assert "--port=8893" in argv
    assert "--rank=1" in argv
    assert env["CUDA_CACHE_PATH"] == str(tmp_path / "platform-cuda")


def test_a_creator_launch_without_the_bind_it_replaces_fails_fast(
    wrapper, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    serve = tmp_path / "atlas/serve.py"
    serve.write_text(serve.read_text().replace('"--bind=127.0.0.1", ', ""))
    _placement(monkeypatch, 0, tmp_path / "cache")
    with pytest.raises(SystemExit, match="0 --bind= tokens"):
        wrapper.main(_recipe_argv())
    assert wrapper.execs == []


def test_a_launch_without_the_fabric_placement_refuses(
    wrapper, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _placement(monkeypatch, 0, tmp_path / "cache")
    monkeypatch.delenv("NCCL_IB_HCA")
    with pytest.raises(SystemExit, match="NCCL_IB_HCA is not set"):
        wrapper.main(_recipe_argv())


def test_the_build_check_places_both_ranks_of_every_two_spark_profile(
    wrapper, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    wrapper.main(["--check"])
    lines = capsys.readouterr().out.splitlines()
    assert [line.split(":")[1] for line in lines] == [" 4x1m rank 0", " 4x1m rank 1"]
    (tmp_path / "atlas/profiles/4x1m.json").unlink()
    with pytest.raises(SystemExit, match="no two-Spark profile"):
        wrapper.main(["--check"])

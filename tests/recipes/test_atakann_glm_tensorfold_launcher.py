"""atakann's TensorFold 1.1.9 GLM launcher maps the Controller's placement onto the kit's rank environment."""

import os
import runpy
import sys
from unittest import mock

import pytest
from repo_root import ROOT

LAUNCHER = ROOT / "adapters/glm/atakann-tensorfold-1-1-9-dual/tensorfold-serve"
ENGINE = "/opt/tensorfold/bin/tensorfold-native"
SERVE = ["--name", "glm-5.3-flash", "--context", "147456", "--port", "8000"]


@pytest.mark.parametrize("rank", ["0", "1"])
def test_placement_becomes_the_kit_rank_environment(rank, monkeypatch, tmp_path):
    placement = [
        "--tp",
        "2",
        "--rank",
        rank,
        "--master",
        "VONK_MASTER_ADDR",
        "--master-port",
        "VONK_MASTER_PORT",
    ]
    environ = {
        "VONK_MASTER_ADDR": "192.0.2.1",
        "VONK_MASTER_PORT": "29500",
        "NCCL_SOCKET_IFNAME": "=enp1s0f1np1",
        "HOME": str(tmp_path / "home"),
        "TMPDIR": str(tmp_path / "tmp"),
    }
    calls = []
    affinity = []
    monkeypatch.setattr(os, "execv", lambda path, argv: calls.append((path, argv)))
    monkeypatch.setattr(
        os, "sched_getaffinity", lambda pid: set(range(20)), raising=False
    )
    monkeypatch.setattr(
        os, "sched_setaffinity", lambda pid, cpus: affinity.append(cpus), raising=False
    )
    monkeypatch.setattr(sys, "argv", ["tensorfold-serve", *SERVE, *placement])
    with mock.patch.dict(os.environ, environ, clear=True):
        runpy.run_path(str(LAUNCHER), run_name="__main__")
        exported = {
            name: os.environ[name]
            for name in ("TF_GLM_WORLD", "TF_GLM_RANK", "NCCL_COMM_ID")
        }

    assert calls == [(ENGINE, [ENGINE, "serve", "/models", *SERVE])]
    assert exported == {
        "TF_GLM_WORLD": "2",
        "TF_GLM_RANK": rank,
        "NCCL_COMM_ID": "192.0.2.1:29500",
    }
    assert affinity == [{0, 1, 2, 3, 4, 10, 11, 12, 13, 14}]

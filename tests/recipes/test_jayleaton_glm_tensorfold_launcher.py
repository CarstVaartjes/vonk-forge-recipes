"""Jay Leaton's GLM-5.3-Flash TensorFold launcher maps the Controller's placement onto the kit's entrypoint variables."""

import os
import subprocess

import pytest
from repo_root import ROOT

LAUNCHER = ROOT / "adapters/glm/jayleaton-tensorfold-dual/tensorfold-serve"
KIT_ENTRYPOINT = "/opt/vonk/kit/entrypoint.sh"
SERVE = [
    "--host",
    "0.0.0.0",
    "--port",
    "8000",
    "--name",
    "GLM-5.3-Flash-EXL3",
    "--context",
    "1048576",
    "--max-tokens",
    "32768",
    "--parallel",
    "4",
    "--drafter",
    "/models/drafter",
]
PLACEMENT = ["--tp", "2", "--master", "VONK_MASTER_ADDR", "--master-port", "VONK_MASTER_PORT"]
WATCHED = (
    "RANK MASTER MASTER_PORT MODEL_PATH DRAFTER CONTEXT SERVED_NAME MAX_TOKENS HOST PORT "
    "GLM53_TF_BATCH GLOO_SOCKET_IFNAME GLM53_TF_ROCE_HCA"
).split()


def run(tmp_path, rank, **changes):
    """Run the launcher with the kit's entrypoint replaced by one that prints what it was given."""
    entrypoint = tmp_path / "entrypoint"
    entrypoint.write_text("#!/bin/sh\n" + "".join(f'echo {n}="${n}"\n' for n in WATCHED))
    entrypoint.chmod(0o755)
    launcher = tmp_path / "tensorfold-serve"
    launcher.write_text(LAUNCHER.read_text().replace(KIT_ENTRYPOINT, str(entrypoint)))
    launcher.chmod(0o755)
    environ = {
        "PATH": os.environ["PATH"],
        "VONK_MASTER_ADDR": "192.0.2.1",
        "VONK_MASTER_PORT": "29500",
        "NCCL_SOCKET_IFNAME": "=enp1s0f1np1",
        "NCCL_IB_HCA": "=rocep1s0f1:1,roceP2p1s0f1:1",
        "NCCL_IB_GID_INDEX": "3",
    }
    for name in ("HOME", "TMPDIR", "TORCH_EXTENSIONS_DIR", "TRITON_CACHE_DIR", "CUDA_CACHE_PATH"):
        environ[name] = str(tmp_path / name.lower())
    environ["GLM53_TF_SESSION_DISK"] = str(tmp_path / "sessions")
    environ["GLM53_TF_CALIB_DIR"] = str(tmp_path / "calib")
    environ.update(changes)
    environ = {name: value for name, value in environ.items() if value is not None}
    return subprocess.run(
        ["sh", str(launcher), *SERVE, *PLACEMENT, "--rank", str(rank)],
        env=environ,
        capture_output=True,
        text=True,
    )


@pytest.mark.parametrize("rank", [0, 1])
def test_placement_becomes_the_kit_rank_environment(rank, tmp_path):
    result = run(tmp_path, rank)
    assert result.returncode == 0, result.stderr
    seen = dict(line.split("=", 1) for line in result.stdout.splitlines())
    assert seen == {
        "RANK": str(rank),
        "MASTER": "192.0.2.1",
        "MASTER_PORT": "29500",
        "MODEL_PATH": "/models/target",
        "DRAFTER": "/models/drafter",
        "CONTEXT": "1048576",
        "SERVED_NAME": "GLM-5.3-Flash-EXL3",
        "MAX_TOKENS": "32768",
        "HOST": "0.0.0.0",
        "PORT": "8000",
        "GLM53_TF_BATCH": "4",
        "GLOO_SOCKET_IFNAME": "enp1s0f1np1",
        "GLM53_TF_ROCE_HCA": "rocep1s0f1:3,roceP2p1s0f1:3",
    }
    assert (tmp_path / "sessions").is_dir() and (tmp_path / "calib").is_dir()


@pytest.mark.parametrize(
    "changes",
    [
        {"NCCL_IB_GID_INDEX": None},
        {"NCCL_IB_GID_INDEX": "x"},
        {"NCCL_IB_HCA": "=rocep1s0f1:2"},
        {"NCCL_IB_HCA": None},
        {"NCCL_SOCKET_IFNAME": None},
        {"VONK_MASTER_ADDR": "not-an-address"},
        {"VONK_MASTER_PORT": "80"},
    ],
)
def test_a_missing_or_malformed_fabric_or_rendezvous_stops_the_start(changes, tmp_path):
    result = run(tmp_path, 0, **changes)
    assert result.returncode == 1
    assert "tensorfold-serve:" in result.stderr
    assert result.stdout == ""

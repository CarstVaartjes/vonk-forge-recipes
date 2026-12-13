"""The creator's Ergo-1.1T four-Spark launcher: the kit's per-rank command, the rank key and the fail-closed placement."""

import json
import os
import stat
import subprocess
import sys
from pathlib import Path

import pytest
from repo_root import ROOT

LAUNCHER = ROOT / "adapters/amazon/mia-ergo-tensorfold-four/tensorfold-serve"
FABRIC = {
    "VONK_MASTER_ADDR": "192.0.2.10",
    "VONK_MASTER_PORT": "29650",
    "NCCL_IB_HCA": "=rocep1s0f1:1,roceP2p1s0f1:1",
    "NCCL_IB_GID_INDEX": "3",
    "NCCL_SOCKET_IFNAME": "enp1s0f1np1",
}
SERVE = [
    "--host",
    "0.0.0.0",
    "--port",
    "8888",
    "--name",
    "Ergo-1.1T",
    "--context",
    "524288",
    "--parallel",
    "4",
    "--kv-cache",
    "fp8",
    "--no-update-check",
]
KEYS = ("NCCL_COMM_ID", "TF_TP_ROCE_HCA", "TF_ERGO_DSPARK_DIR")


def placement(world: str = "4", rank: str = "1") -> list[str]:
    return [
        "--tp",
        world,
        "--rank",
        rank,
        "--master",
        "VONK_MASTER_ADDR",
        "--master-port",
        "VONK_MASTER_PORT",
    ]


def launch(tmp_path: Path, args: list[str], **fabric: str):
    marker = tmp_path / "engine.json"
    executable = tmp_path / "tensorfold-native"
    executable.write_text(
        f"#!{sys.executable}\nimport json, os, sys\n"
        f"open({str(marker)!r}, 'w').write(json.dumps([sys.argv[1:], "
        f"{{k: os.environ.get(k) for k in {KEYS!r}}}]))\n"
    )
    executable.chmod(0o755)
    env = {"PATH": f"{tmp_path}:{os.environ['PATH']}", **FABRIC, **fabric}
    for name in ("HOME", "TMPDIR", "CUDA_CACHE_PATH"):
        env[name] = str(tmp_path / name)
    result = subprocess.run(
        ["bash", str(LAUNCHER), *args],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    ran = json.loads(marker.read_text()) if marker.exists() else None
    return result, ran


def engine_call(tmp_path: Path, args: list[str], **fabric: str):
    result, ran = launch(tmp_path, args, **fabric)
    assert result.returncode == 0, result.stderr
    assert ran is not None
    argv, env = ran
    return argv, env


def key_of(argv: list[str]) -> Path:
    return Path(argv[argv.index("--rank-secret") + 1])


def test_rank_zero_serves_the_api_with_the_kits_template_and_placement(
    tmp_path: Path,
) -> None:
    argv, env = engine_call(tmp_path, SERVE + placement(rank="0"))
    assert argv[:2] == ["serve", "/models/target"]
    assert argv[2 : 2 + len(SERVE)] == SERVE
    assert argv[2 + len(SERVE) :][:2] == [
        "--chat-template",
        "/opt/vonk/templates/ergo.jinja",
    ]
    assert argv[argv.index("--tp") :][:8] == [
        "--tp",
        "4",
        "--rank",
        "0",
        "--master",
        "192.0.2.10",
        "--master-port",
        "29650",
    ]
    assert env["NCCL_COMM_ID"] == "192.0.2.10:29650"
    assert env["TF_TP_ROCE_HCA"] == "rocep1s0f1,roceP2p1s0f1"


def test_a_worker_gets_none_of_rank_zeros_options(tmp_path: Path) -> None:
    argv, _ = engine_call(tmp_path, SERVE + placement(rank="3"))
    assert argv[:2] == ["serve", "/models/target"]
    for name in ("--host", "--port", "--name", "--chat-template"):
        assert name not in argv
    assert argv[2:9] == [
        "--context",
        "524288",
        "--parallel",
        "4",
        "--kv-cache",
        "fp8",
        "--no-update-check",
    ]
    assert argv[argv.index("--rank") + 1] == "3"


def test_every_rank_shares_one_private_rank_key_per_rendezvous(
    tmp_path: Path,
) -> None:
    keys = []
    for rank, name in (("0", "a"), ("2", "b")):
        (tmp_path / name).mkdir()
        argv, _ = engine_call(tmp_path / name, SERVE + placement(rank=rank))
        path = key_of(argv)
        assert stat.S_IMODE(path.stat().st_mode) == 0o600
        keys.append(path.read_bytes())
    assert len(keys[0]) >= 32
    assert keys[0] == keys[1]
    (tmp_path / "c").mkdir()
    argv, _ = engine_call(
        tmp_path / "c", SERVE + placement(rank="0"), VONK_MASTER_PORT="29651"
    )
    assert key_of(argv).read_bytes() != keys[0]


@pytest.mark.parametrize(
    ("args", "fabric"),
    [
        (SERVE, {}),
        (SERVE + placement(world="2"), {}),
        (SERVE + placement(rank="4"), {}),
        (SERVE + placement(), {"VONK_MASTER_ADDR": "fe80::1"}),
        (SERVE + placement(), {"VONK_MASTER_PORT": "80"}),
        (SERVE + placement(), {"NCCL_IB_GID_INDEX": ""}),
        (SERVE + placement(), {"NCCL_IB_HCA": ""}),
        (SERVE + placement(), {"NCCL_IB_HCA": "=a:1,b:1,c:1"}),
        (SERVE + placement(), {"NCCL_SOCKET_IFNAME": ""}),
    ],
)
def test_a_missing_or_malformed_placement_never_executes_the_engine(
    tmp_path: Path, args: list[str], fabric: dict[str, str]
) -> None:
    result, ran = launch(tmp_path, args, **fabric)
    assert result.returncode != 0
    assert ran is None

"""aakaash9's four-Spark TFQ3 launcher: the kit's per-rank placement, the rank key, the served template, and the refusals."""

import os
import stat
import subprocess
import sys
from pathlib import Path

import pytest
from repo_root import ROOT

WRAPPER = ROOT / "adapters/glm/aakaash-tfq3-tensorfold-four/tensorfold-serve"
TEMPLATE = WRAPPER.parent / "chat_template.jinja"
IMAGE_TEMPLATE_PATH = "/opt/vonk/templates/chat_template.jinja"
EFFORT_LINE = "(reasoning_effort if reasoning_effort in ['low', 'high'] else 'max') if (reasoning_effort is defined and reasoning_effort is not none) else none"
FABRIC = {
    "VONK_MASTER_ADDR": "192.0.2.10",
    "VONK_MASTER_PORT": "29583",
    "NCCL_IB_HCA": "=rocep1s0f1:1,roceP2p1s0f1:1",
    "NCCL_IB_GID_INDEX": "3",
    "NCCL_SOCKET_IFNAME": "enp1s0f1np1",
}
SERVE = ["--host", "0.0.0.0", "--port", "8888", "--vision", "--parallel", "16"]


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


def run(tmp_path: Path, args: list[str], **fabric: str):
    """Run the wrapper with the image's template path under tmp_path; return the process and what the engine stub saw."""
    text = WRAPPER.read_text(encoding="utf-8")
    assert text.count(IMAGE_TEMPLATE_PATH) == 1
    (tmp_path / "template.jinja").write_bytes(TEMPLATE.read_bytes())
    wrapper = tmp_path / "tensorfold-serve"
    wrapper.write_text(
        text.replace(IMAGE_TEMPLATE_PATH, str(tmp_path / "template.jinja")),
        encoding="utf-8",
    )
    stub = tmp_path / "bin" / "tensorfold-native"
    stub.parent.mkdir(exist_ok=True)
    stub.write_text(
        f"#!{sys.executable}\nimport os, sys\n"
        "for a in sys.argv[1:]: print('A:' + a)\n"
        "for k, v in os.environ.items(): print('E:' + k + '=' + v)\n"
    )
    stub.chmod(0o755)
    env = {k: v for k, v in os.environ.items() if k not in FABRIC}
    env.pop("NCCL_COMM_ID", None)
    env.update(
        PATH=f"{stub.parent}:{os.environ['PATH']}",
        HOME=str(tmp_path / "home"),
        TMPDIR=str(tmp_path / "tmp"),
    )
    env.update({**FABRIC, **fabric})
    env = {k: v for k, v in env.items() if v}
    result = subprocess.run(
        ["bash", str(wrapper), *args],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    lines = result.stdout.splitlines()
    argv = [line[2:] for line in lines if line.startswith("A:")]
    seen = dict(line[2:].split("=", 1) for line in lines if line.startswith("E:"))
    return result, argv, seen


def test_rank_binds_the_kits_placement(tmp_path: Path) -> None:
    result, argv, env = run(tmp_path, SERVE + placement(rank="2"))
    assert result.returncode == 0, result.stderr
    assert argv[:2] == ["serve", "/models/target"]
    assert argv[2 : 2 + len(SERVE)] == SERVE
    assert "--tp" not in argv
    assert env["TF_GLM_RANK"] == "2"
    assert env["TF_GLM_WORLD"] == "4"
    assert env["TF_CUDA_DEVICE"] == "0"
    assert env["NCCL_COMM_ID"] == "192.0.2.10:29583"
    assert env["NCCL_IB_HCA"] == FABRIC["NCCL_IB_HCA"]


def test_only_rank_zero_names_the_bootstrap_netdev(tmp_path: Path) -> None:
    for rank, named in (("0", True), ("1", False), ("3", False)):
        directory = tmp_path / rank
        directory.mkdir()
        result, _, env = run(directory, SERVE + placement(rank=rank))
        assert result.returncode == 0, result.stderr
        assert ("NCCL_SOCKET_IFNAME" in env) is named


def test_every_rank_hands_the_engine_one_private_key_per_rendezvous(
    tmp_path: Path,
) -> None:
    keys = []
    for rank in ("0", "3"):
        directory = tmp_path / rank
        directory.mkdir()
        _, argv, _ = run(directory, SERVE + placement(rank=rank))
        path = Path(argv[argv.index("--rank-secret") + 1])
        assert stat.S_IMODE(path.stat().st_mode) == 0o600
        keys.append(path.read_bytes())
    assert len(keys[0]) >= 32
    assert keys[0] == keys[1]
    other = tmp_path / "other"
    other.mkdir()
    _, argv, _ = run(other, SERVE + placement(rank="0"), VONK_MASTER_PORT="29584")
    assert Path(argv[argv.index("--rank-secret") + 1]).read_bytes() != keys[0]


def test_the_served_template_takes_its_effort_from_the_request(
    tmp_path: Path,
) -> None:
    _, argv, _ = run(tmp_path, SERVE + placement(rank="0"))
    served = Path(argv[argv.index("--chat-template") + 1]).read_text(encoding="utf-8")
    assert EFFORT_LINE in served
    assert served != TEMPLATE.read_text(encoding="utf-8")


@pytest.mark.parametrize(
    ("args", "fabric"),
    [
        (SERVE, {}),
        (SERVE + placement(world="2"), {}),
        (SERVE + placement(rank="4"), {}),
        (SERVE + placement(), {"VONK_MASTER_ADDR": "fe80::1"}),
        (SERVE + placement(), {"VONK_MASTER_PORT": "80"}),
        (SERVE + placement(), {"NCCL_IB_HCA": ""}),
        (SERVE + placement(), {"NCCL_IB_HCA": "=a:1,a:1"}),
        (SERVE + placement(), {"NCCL_IB_GID_INDEX": ""}),
        (SERVE + placement(rank="0"), {"NCCL_SOCKET_IFNAME": ""}),
    ],
)
def test_a_missing_or_malformed_placement_never_executes_the_engine(
    tmp_path: Path, args: list[str], fabric: dict[str, str]
) -> None:
    result, argv, _ = run(tmp_path, args, **fabric)
    assert result.returncode != 0
    assert argv == []

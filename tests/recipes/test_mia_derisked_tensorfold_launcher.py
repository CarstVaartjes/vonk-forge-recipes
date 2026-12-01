"""The Mia DERISKED/K4 TensorFold wrapper turns the Controller's placement into the kit's per-rank environment, or refuses."""

import os
import subprocess
import sys
from pathlib import Path

import pytest
from repo_root import ROOT

WRAPPER = ROOT / "adapters/glm/mia-derisked-tensorfold/tensorfold-serve"
CHECKPOINT_TEMPLATE_PATH = "/models/target/chat_template.jinja"
EFFORT_BASE = (
    "{%- set effective_reasoning_effort = reasoning_effort if reasoning_effort is defined "
    "and reasoning_effort in ['low', 'high'] else 'max' -%}"
)
EFFORT_LINE = (
    "{%- set effective_reasoning_effort = (reasoning_effort if reasoning_effort in "
    "['low', 'high'] else 'max') if (reasoning_effort is defined and reasoning_effort is "
    "not none) else none -%}"
)
FABRIC = {
    "VONK_MASTER_ADDR": "192.0.2.10",
    "VONK_MASTER_PORT": "29500",
    "NCCL_IB_HCA": "=rocep1s0f0:1,roceP2p1s0f0:1",
    "NCCL_IB_GID_INDEX": "3",
    "NCCL_SOCKET_IFNAME": "enp1s0f0np0",
}


def placement(tp: str, rank: str) -> list[str]:
    return [
        "--tp",
        tp,
        "--rank",
        rank,
        "--master",
        "VONK_MASTER_ADDR",
        "--master-port",
        "VONK_MASTER_PORT",
    ]


def run(
    tmp_path: Path,
    args: list[str],
    template: str = f"head {EFFORT_BASE} tail",
    **env: str,
) -> subprocess.CompletedProcess[str]:
    stub = tmp_path / "bin" / "tensorfold-native"
    stub.parent.mkdir(exist_ok=True)
    stub.write_text(
        f"#!{sys.executable}\nimport os, sys\n"
        "for a in sys.argv[1:]: print('A:' + a)\n"
        "for k, v in os.environ.items(): print('E:' + k + '=' + v)\n"
    )
    stub.chmod(0o755)
    checkpoint = tmp_path / "chat_template.jinja"
    checkpoint.write_text(template, encoding="utf-8")
    text = WRAPPER.read_text(encoding="utf-8")
    assert text.count(CHECKPOINT_TEMPLATE_PATH) == 1
    patched = tmp_path / "tensorfold-serve"
    patched.write_text(
        text.replace(CHECKPOINT_TEMPLATE_PATH, str(checkpoint)), encoding="utf-8"
    )
    base = {k: v for k, v in os.environ.items() if k not in FABRIC}
    base.update(
        PATH=f"{stub.parent}:{os.environ['PATH']}",
        HOME=str(tmp_path / "home"),
        TMPDIR=str(tmp_path / "tmp"),
    )
    return subprocess.run(
        ["bash", str(patched), *args],
        env={**base, **env},
        text=True,
        capture_output=True,
        check=False,
    )


@pytest.mark.parametrize(
    ("tp", "rank"), [("4", "0"), ("4", "3"), ("6", "0"), ("6", "5")]
)
def test_each_rank_gets_the_kits_placement(tmp_path: Path, tp: str, rank: str) -> None:
    result = run(tmp_path, ["--port", "8888", *placement(tp, rank)], **FABRIC)
    assert result.returncode == 0, result.stderr
    lines = result.stdout.splitlines()
    argv = [line[2:] for line in lines if line.startswith("A:")]
    env = dict(line[2:].split("=", 1) for line in lines if line.startswith("E:"))
    served = tmp_path / "tmp/vonk-template/chat_template.jinja"
    assert argv == [
        "serve",
        "/models/target",
        "--port",
        "8888",
        "--chat-template",
        str(served),
    ]
    assert env["TF_GLM_RANK"] == rank
    assert env["TF_GLM_WORLD"] == tp
    assert env["NCCL_COMM_ID"] == "192.0.2.10:29500"
    assert env["TF_TP_MASTER"] == "192.0.2.10"
    assert env["TF_TP_PORT"] == "29520"
    assert env["TF_TP_ROCE_HCA"] == "rocep1s0f0:3,roceP2p1s0f0:3"
    # The kit's EFFORT_LINE=thinking: thinking off passes no reasoning_effort, so no `Reasoning Effort: Max` line.
    assert served.read_text(encoding="utf-8") == f"head {EFFORT_LINE} tail"


def test_a_template_without_the_known_effort_line_does_not_start_the_engine(
    tmp_path: Path,
) -> None:
    result = run(tmp_path, placement("4", "0"), template="{{ messages }}", **FABRIC)
    assert result.returncode != 0
    assert result.stdout == ""
    assert "no effort line" in result.stderr


@pytest.mark.parametrize(
    "bad",
    [
        {"NCCL_IB_HCA": ""},
        {"NCCL_IB_HCA": "=a:1,a:1"},
        {"NCCL_IB_HCA": "=a:1,b:1,c:1"},
        {"NCCL_IB_HCA": "=a:2"},
        {"NCCL_IB_GID_INDEX": "x"},
        {"NCCL_IB_GID_INDEX": ""},
        {"NCCL_SOCKET_IFNAME": ""},
        {"VONK_MASTER_ADDR": "not-an-address"},
        {"VONK_MASTER_PORT": "80"},
        {"VONK_MASTER_PORT": "65520"},
    ],
)
def test_malformed_placement_does_not_start_the_engine(
    tmp_path: Path, bad: dict[str, str]
) -> None:
    result = run(tmp_path, placement("4", "0"), **{**FABRIC, **bad})
    assert result.returncode != 0
    assert result.stdout == ""
    assert "tensorfold-serve:" in result.stderr


@pytest.mark.parametrize(
    ("tp", "rank"), [("2", "0"), ("3", "1"), ("5", "0"), ("4", "4"), ("6", "6")]
)
def test_other_topologies_and_ranks_are_refused(
    tmp_path: Path, tp: str, rank: str
) -> None:
    result = run(tmp_path, placement(tp, rank), **FABRIC)
    assert result.returncode != 0
    assert result.stdout == ""

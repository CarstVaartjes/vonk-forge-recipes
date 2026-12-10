"""The Mia GLM-5.3-Flash wrappers: kit 1104 (two and four Sparks) turns the Controller's placement into the kit's per-rank
environment, or refuses; the single-Spark kit runs one rank, or the pair in its TP=2 mode. Both serve the effort-line template."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from repo_root import ROOT

WRAPPER = ROOT / "adapters/glm/mia-1104-tensorfold-dual/tensorfold-serve"
SINGLE_WRAPPER = ROOT / "adapters/_shared/1490c841-tensorfold-serve"  # placed in both 1210-kit adapters
VENDORED_TEMPLATE = WRAPPER.parent / "chat_template.jinja"
# The two template paths the wrapper reads inside the container.
IMAGE_TEMPLATE_PATH = "/opt/vonk/templates/chat_template.jinja"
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
PLACEMENT = [
    "--tp",
    "2",
    "--rank",
    "0",
    "--master",
    "VONK_MASTER_ADDR",
    "--master-port",
    "VONK_MASTER_PORT",
]


def placed(world: str, rank: str) -> list[str]:
    placement = list(PLACEMENT)
    placement[1], placement[3] = world, rank
    return placement


def seen(stdout: str) -> tuple[list[str], dict[str, str]]:
    argv = [line[2:] for line in stdout.splitlines() if line.startswith("A:")]
    env = dict(
        line[2:].split("=", 1) for line in stdout.splitlines() if line.startswith("E:")
    )
    return argv, env


# The single-Spark wrapper's checkpoint directory line, pointed under tmp_path like the template paths.
CHECKPOINT_LINE = "model=/models/target\n"
# A checkpoint config that names its bits: served as mounted.
CONFIG_WITH_BITS = '{\n  "quantization_config": {\n    "quant_method": "exl3",\n    "bits": 4\n  }\n}\n'


def wrapper_for(
    tmp_path: Path, wrapper: Path = WRAPPER, checkpoint_template: str | None = None
) -> Path:
    """The wrapper with its template paths (and checkpoint directory) under tmp_path: the container's /models and /opt are not here."""
    vendored = tmp_path / "opt" / "chat_template.jinja"
    checkpoint = tmp_path / "ckpt" / "chat_template.jinja"
    vendored.parent.mkdir(exist_ok=True)
    checkpoint.parent.mkdir(exist_ok=True)
    vendored.write_bytes(VENDORED_TEMPLATE.read_bytes())
    checkpoint.write_text(
        checkpoint_template
        if checkpoint_template is not None
        else VENDORED_TEMPLATE.read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    text = wrapper.read_text(encoding="utf-8")
    for old, new in (
        (IMAGE_TEMPLATE_PATH, vendored),
        (CHECKPOINT_TEMPLATE_PATH, checkpoint),
    ):
        assert text.count(old) == 1
        text = text.replace(old, str(new))
    if CHECKPOINT_LINE in text:
        text = text.replace(CHECKPOINT_LINE, f"model={checkpoint.parent}\n")
        config = checkpoint.parent / "config.json"
        if not config.exists():
            config.write_text(CONFIG_WITH_BITS, encoding="utf-8")
    patched = tmp_path / "tensorfold-serve"
    patched.write_text(text, encoding="utf-8")
    return patched


def run(
    tmp_path: Path,
    args: list[str],
    wrapper: Path = WRAPPER,
    /,
    checkpoint_template: str | None = None,
    **env: str,
):
    stub = tmp_path / "bin" / "tensorfold-native"
    stub.parent.mkdir(exist_ok=True)
    stub.write_text(
        f"#!{sys.executable}\nimport os, sys\n"
        "for a in sys.argv[1:]: print('A:' + a)\n"
        "for k, v in os.environ.items(): print('E:' + k + '=' + v)\n"
    )
    stub.chmod(0o755)
    base = {k: v for k, v in os.environ.items() if k not in FABRIC}
    base.update(
        PATH=f"{stub.parent}:{os.environ['PATH']}",
        HOME=str(tmp_path / "home"),
        TMPDIR=str(tmp_path / "tmp"),
    )
    return subprocess.run(
        ["bash", str(wrapper_for(tmp_path, wrapper, checkpoint_template)), *args],
        env={**base, **env},
        text=True,
        capture_output=True,
        check=False,
    )


@pytest.mark.parametrize("rank", ["0", "1"])
def test_both_ranks_get_the_kits_placement(tmp_path: Path, rank: str) -> None:
    placement = list(PLACEMENT)
    placement[3] = rank
    result = run(tmp_path, ["--port", "8888", "--vision", *placement], **FABRIC)
    assert result.returncode == 0, result.stderr
    argv, env = seen(result.stdout)
    assert argv == [
        "serve",
        "/models/target",
        "--port",
        "8888",
        "--vision",
        "--chat-template",
        f"{tmp_path}/tmp/vonk-template/chat_template.jinja",
    ]
    assert env["TF_GLM_RANK"] == rank
    assert env["TF_GLM_WORLD"] == "2"
    assert env["NCCL_COMM_ID"] == "192.0.2.10:29500"
    assert env["TF_ROCE_HCA"] == "rocep1s0f0,roceP2p1s0f0"
    assert env["NCCL_IB_HCA"] == FABRIC["NCCL_IB_HCA"]
    assert (tmp_path / "home").is_dir()
    assert (tmp_path / "tmp").is_dir()


def served_template(tmp_path: Path, args: list[str]) -> str:
    result = run(tmp_path, ["--port", "8888", *args, *PLACEMENT], **FABRIC)
    assert result.returncode == 0, result.stderr
    argv = seen(result.stdout)[0]
    served = Path(argv[argv.index("--chat-template") + 1])
    assert served == tmp_path / "tmp/vonk-template/chat_template.jinja"
    return served.read_text(encoding="utf-8")


@pytest.mark.parametrize("args", [[], ["--vision"]])
def test_the_served_template_takes_the_effort_line_from_reasoning_effort(
    tmp_path: Path, args: list[str]
) -> None:
    """The kit's EFFORT_LINE=thinking: thinking off passes no reasoning_effort, so no `Reasoning Effort: Max` line."""
    original = VENDORED_TEMPLATE.read_text(encoding="utf-8")
    served = served_template(tmp_path, args)
    assert served == original.replace(EFFORT_BASE, EFFORT_LINE)
    assert EFFORT_BASE not in served
    assert served.count(EFFORT_LINE) == 1
    # Thinking off passes no reasoning_effort: the line then sets none, so the template's `is not none` guard drops the
    # `Reasoning Effort` system line; thinking on keeps low/high and maps anything else to max.
    assert (
        "reasoning_effort is defined and reasoning_effort is not none) else none -%}"
        in served
    )


def test_the_vendored_template_stays_as_vendored(tmp_path: Path) -> None:
    before = VENDORED_TEMPLATE.read_bytes()
    served_template(tmp_path, ["--vision"])
    assert VENDORED_TEMPLATE.read_bytes() == before
    assert (tmp_path / "opt/chat_template.jinja").read_bytes() == before


def test_a_template_without_the_known_effort_line_does_not_start_the_engine(
    tmp_path: Path,
) -> None:
    result = run(
        tmp_path,
        list(PLACEMENT),
        checkpoint_template="{{ messages }}",
        **FABRIC,
    )
    assert result.returncode != 0
    assert result.stdout == ""
    assert "no effort line" in result.stderr


@pytest.mark.parametrize(
    "missing",
    [
        "VONK_MASTER_ADDR",
        "VONK_MASTER_PORT",
        "NCCL_IB_HCA",
        "NCCL_IB_GID_INDEX",
        "NCCL_SOCKET_IFNAME",
    ],
)
def test_a_missing_variable_does_not_start_the_engine(
    tmp_path: Path, missing: str
) -> None:
    result = run(
        tmp_path, list(PLACEMENT), **{k: v for k, v in FABRIC.items() if k != missing}
    )
    assert result.returncode != 0
    assert result.stdout == ""
    assert "tensorfold-serve:" in result.stderr


@pytest.mark.parametrize(
    "bad",
    [
        {"NCCL_IB_HCA": "=a:1,a:1"},
        {"NCCL_IB_HCA": "=a:1,b:1,c:1"},
        {"NCCL_IB_HCA": "=a:2"},
        {"NCCL_IB_GID_INDEX": "x"},
        {"VONK_MASTER_ADDR": "not-an-address"},
        {"VONK_MASTER_PORT": "80"},
    ],
)
def test_malformed_placement_does_not_start_the_engine(
    tmp_path: Path, bad: dict[str, str]
) -> None:
    result = run(tmp_path, list(PLACEMENT), **{**FABRIC, **bad})
    assert result.returncode != 0
    assert result.stdout == ""


@pytest.mark.parametrize("rank", ["0", "1", "2", "3"])
def test_four_ranks_get_the_kits_tp4_placement(tmp_path: Path, rank: str) -> None:
    """start-tp4.sh: world 4, no RoCE gather devices, and the bootstrap netdev on rank 0 only."""
    fabric = {**FABRIC, "NCCL_IB_HCA": "=a:1,b:1,c:1,d:1"}
    result = run(tmp_path, ["--port", "8888", *placed("4", rank)], **fabric)
    assert result.returncode == 0, result.stderr
    argv, env = seen(result.stdout)
    assert argv[:4] == ["serve", "/models/target", "--port", "8888"]
    assert env["TF_GLM_RANK"] == rank
    assert env["TF_GLM_WORLD"] == "4"
    assert env["NCCL_COMM_ID"] == "192.0.2.10:29500"
    assert env["NCCL_IB_HCA"] == fabric["NCCL_IB_HCA"]
    assert "TF_ROCE_HCA" not in env
    assert ("NCCL_SOCKET_IFNAME" in env) == (rank == "0")


def test_a_four_rank_follower_starts_without_the_bootstrap_netdev(
    tmp_path: Path,
) -> None:
    fabric = {k: v for k, v in FABRIC.items() if k != "NCCL_SOCKET_IFNAME"}
    assert run(tmp_path, placed("4", "1"), **fabric).returncode == 0
    result = run(tmp_path, placed("4", "0"), **fabric)
    assert result.returncode != 0
    assert result.stdout == ""


@pytest.mark.parametrize(("world", "rank"), [("2", "2"), ("4", "4"), ("4", "x")])
def test_a_rank_outside_the_world_is_refused(
    tmp_path: Path, world: str, rank: str
) -> None:
    result = run(tmp_path, placed(world, rank), **FABRIC)
    assert result.returncode != 0
    assert result.stdout == ""


def test_other_topologies_are_refused(tmp_path: Path) -> None:
    result = run(tmp_path, ["--tp", "3", *PLACEMENT[2:]], **FABRIC)
    assert result.returncode != 0
    assert result.stdout == ""


def test_the_single_spark_wrapper_runs_one_rank_with_the_effort_line_template(
    tmp_path: Path,
) -> None:
    """The single-Spark kit's start.sh: TF_GLM_RANK=0, TF_GLM_WORLD=1, no NCCL rendezvous."""
    result = run(tmp_path, ["--port", "8888", "--vision"], SINGLE_WRAPPER)
    assert result.returncode == 0, result.stderr
    argv, env = seen(result.stdout)
    served = tmp_path / "tmp/vonk-template/chat_template.jinja"
    assert argv == [
        "serve",
        str(tmp_path / "ckpt"),
        "--port",
        "8888",
        "--vision",
        "--chat-template",
        str(served),
    ]
    assert (env["TF_GLM_RANK"], env["TF_GLM_WORLD"], env["TF_CUDA_DEVICE"]) == (
        "0",
        "1",
        "0",
    )
    assert "NCCL_COMM_ID" not in env
    original = VENDORED_TEMPLATE.read_text(encoding="utf-8")
    assert served.read_text(encoding="utf-8") == original.replace(
        EFFORT_BASE, EFFORT_LINE
    )


def test_the_single_spark_wrapper_refuses_a_template_it_does_not_know(
    tmp_path: Path,
) -> None:
    result = run(tmp_path, [], SINGLE_WRAPPER, checkpoint_template="{{ messages }}")
    assert result.returncode != 0
    assert result.stdout == ""


def test_the_single_spark_wrapper_serves_the_kits_config_overlay_when_bits_is_missing(
    tmp_path: Path,
) -> None:
    """The kit's CONFIG_OVERLAY=auto: an EXL3 config naming no "bits" is served with "bits": 4 added, else unchanged."""
    checkpoint = tmp_path / "ckpt"
    (checkpoint / "assets").mkdir(parents=True)
    (checkpoint / "model-00001-of-00001.safetensors").write_bytes(b"w")
    mixed = CONFIG_WITH_BITS.replace('    "bits": 4\n', '    "avg_bits": 2.56\n')
    mixed = mixed.replace(
        '"exl3",\n    "avg_bits"', '"exl3",\n    "codebook": "mul1",\n    "avg_bits"'
    )
    (checkpoint / "config.json").write_text(mixed, encoding="utf-8")
    view = tmp_path / "tmp/vonk-model"

    result = run(tmp_path, ["--vision"], SINGLE_WRAPPER)
    assert result.returncode == 0, result.stderr
    assert seen(result.stdout)[0][1] == str(view)
    served = json.loads((view / "config.json").read_text(encoding="utf-8"))
    expected = json.loads(mixed)
    expected["quantization_config"]["bits"] = 4
    assert served == expected
    assert (view / "model-00001-of-00001.safetensors").resolve() == (
        checkpoint / "model-00001-of-00001.safetensors"
    ).resolve()
    assert (view / "assets").resolve() == (checkpoint / "assets").resolve()
    first = (view / "config.json").stat().st_ino
    assert run(tmp_path, ["--vision"], SINGLE_WRAPPER).returncode == 0
    assert (
        view / "config.json"
    ).stat().st_ino == first  # unchanged bytes: not rewritten

    (checkpoint / "config.json").write_text(
        '{"quantization_config": {"quant_method": "mlx"}}', encoding="utf-8"
    )
    refused = run(tmp_path, ["--vision"], SINGLE_WRAPPER)
    assert refused.returncode != 0
    assert refused.stdout == ""


@pytest.mark.parametrize("rank", ["0", "1"])
def test_the_single_spark_kits_tp2_mode_gets_the_kits_pair_placement(
    tmp_path: Path, rank: str
) -> None:
    """The kit's TP=2: both ranks share the serve arguments; the placement is the pair's environment."""
    result = run(
        tmp_path, ["--port", "8888", *placed("2", rank)], SINGLE_WRAPPER, **FABRIC
    )
    assert result.returncode == 0, result.stderr
    argv, env = seen(result.stdout)
    assert argv[:4] == ["serve", str(tmp_path / "ckpt"), "--port", "8888"]
    assert (env["TF_GLM_RANK"], env["TF_GLM_WORLD"]) == (rank, "2")
    assert env["NCCL_COMM_ID"] == "192.0.2.10:29500"
    assert env["TF_ROCE_HCA"] == "rocep1s0f0,roceP2p1s0f0"
    assert env["NCCL_SOCKET_IFNAME"] == FABRIC["NCCL_SOCKET_IFNAME"]


@pytest.mark.parametrize(
    ("args", "drop"),
    [
        (placed("4", "0"), ""),
        (placed("2", "2"), ""),
        (placed("2", "1"), "NCCL_SOCKET_IFNAME"),
        (placed("2", "0"), "NCCL_IB_GID_INDEX"),
        (placed("2", "0"), "VONK_MASTER_ADDR"),
    ],
)
def test_the_single_spark_kits_tp2_mode_refuses_another_placement(
    tmp_path: Path, args: list[str], drop: str
) -> None:
    fabric = {k: v for k, v in FABRIC.items() if k != drop}
    result = run(tmp_path, args, SINGLE_WRAPPER, **fabric)
    assert result.returncode != 0
    assert result.stdout == ""

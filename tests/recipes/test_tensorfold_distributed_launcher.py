"""Exercise launcher argument preservation and fail-closed rendezvous resolution."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from repo_root import ROOT

LAUNCHERS = [
    ("qwen/qwen3-8-27b-taussoe-tensorfold-single", "/models/target", "tensorfold"),
    ("qwen/flash-next-taussoe-tensorfold-single", "/models", "tensorfold"),
    (
        "qwen/mia-flash-next-tensorfold-dual-nvfp4",
        "/models/target",
        "tensorfold-native",
    ),
    (
        "qwen/mia-flash-next-tensorfold-dual-int4-autoround",
        "/models/target",
        "tensorfold-native",
    ),
    ("nemotron/mia-bolt-tensorfold-single", "/models/target", "tensorfold-native"),
    ("deepseek/sfxnz-v41-tensorfold-dual", "/models/target", "tensorfold"),
    ("glm/mia-full-tensorfold-triple", "/models/target", "tensorfold"),
]


@pytest.mark.parametrize(("adapter", "model_root", "engine"), LAUNCHERS)
@pytest.mark.parametrize("distributed", [False, True])
def test_launcher_preserves_arguments_and_resolves_placement(
    tmp_path: Path, adapter: str, model_root: str, engine: str, distributed: bool
) -> None:
    executable = tmp_path / engine
    executable.write_text(
        f"#!{sys.executable}\nimport json, sys\nprint(json.dumps(sys.argv[1:]))\n"
    )
    executable.chmod(0o755)
    env = dict(os.environ, PATH=f"{tmp_path}:{os.environ['PATH']}")
    for name in ("HOME", "TORCH_EXTENSIONS_DIR", "TRITON_CACHE_DIR", "TMPDIR"):
        env[name] = str(tmp_path / name)
    args = ["--name", "model with spaces", "--context", "262144"]
    expected = list(args)
    if distributed:
        env.update(VONK_MASTER_ADDR="192.0.2.10", VONK_MASTER_PORT="29500")
        args += [
            "--tp",
            "2",
            "--rank",
            "1",
            "--master",
            "VONK_MASTER_ADDR",
            "--master-port",
            "VONK_MASTER_PORT",
        ]
        expected += [
            "--tp",
            "2",
            "--rank",
            "1",
            "--master",
            "192.0.2.10",
            "--master-port",
            "29500",
        ]
    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "adapters" / adapter / "tensorfold-serve"),
            *args,
        ],
        env=env,
        text=True,
        capture_output=True,
        check=True,
    )
    assert json.loads(result.stdout) == ["serve", model_root, *expected]
    assert (tmp_path / "HOME/.cache/tensorfold").is_dir()


@pytest.mark.parametrize(
    ("address", "port"),
    [("bad-address", "29500"), ("192.0.2.10", "80"), ("192.0.2.10", "65536")],
)
def test_invalid_placement_never_executes_engine(
    tmp_path: Path, address: str, port: str
) -> None:
    marker = tmp_path / "executed"
    executable = tmp_path / "tensorfold"
    executable.write_text(f"#!/bin/sh\ntouch '{marker}'\n")
    executable.chmod(0o755)
    env = dict(
        os.environ,
        PATH=f"{tmp_path}:{os.environ['PATH']}",
        VONK_MASTER_ADDR=address,
        VONK_MASTER_PORT=port,
    )
    for name in ("HOME", "TORCH_EXTENSIONS_DIR", "TRITON_CACHE_DIR", "TMPDIR"):
        env[name] = str(tmp_path / name)
    result = subprocess.run(
        [
            sys.executable,
            str(
                ROOT
                / "adapters/qwen/qwen3-8-27b-taussoe-tensorfold-single/tensorfold-serve"
            ),
            "--master",
            "VONK_MASTER_ADDR",
            "--master-port",
            "VONK_MASTER_PORT",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode != 0
    assert "needs a valid" in result.stderr
    assert not marker.exists()


INKSPARK = (
    ROOT / "adapters/inkling/ajensenwaud-inkspark-tensorfold-dual/tensorfold-serve"
)


def _placement(world: str, port: str) -> list[str]:
    """The flags the platform appends for rank 1 of a distributed TensorFold recipe."""
    return [
        "--tp",
        world,
        "--rank",
        "1",
        "--master",
        "VONK_MASTER_ADDR",
        "--master-port",
        port,
    ]


def _inkspark(
    tmp_path: Path, args: list[str], launcher: Path = INKSPARK, **placement: str
):
    marker = tmp_path / "engine.json"
    executable = tmp_path / "tensorfold-native"
    executable.write_text(
        f"#!{sys.executable}\nimport json, os, sys\n"
        f"open({str(marker)!r}, 'w').write(json.dumps([sys.argv[1:], "
        "{k: os.environ.get(k) for k in ('TF_INKLING2_RANK', 'TF_INKLING2_WORLD', 'NCCL_COMM_ID')}]))\n"
    )
    executable.chmod(0o755)
    env = dict(os.environ, PATH=f"{tmp_path}:{os.environ['PATH']}", **placement)
    for name in ("HOME", "TMPDIR", "CUDA_CACHE_PATH"):
        env[name] = str(tmp_path / name)
    result = subprocess.run(
        [sys.executable, str(launcher), *args],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    ran = json.loads(marker.read_text()) if marker.exists() else None
    return result, ran


def test_inkspark_moves_the_platform_placement_into_the_kits_environment(
    tmp_path: Path,
) -> None:
    serve = ["--name", "Inkling-2-Small", "--context", "1048576", "--vision"]
    result, ran = _inkspark(
        tmp_path,
        serve + _placement("2", "VONK_MASTER_PORT"),
        VONK_MASTER_ADDR="192.0.2.10",
        VONK_MASTER_PORT="29591",
    )
    assert result.returncode == 0, result.stderr
    assert ran == [
        ["serve", "/models/target", *serve],
        {
            "TF_INKLING2_RANK": "1",
            "TF_INKLING2_WORLD": "2",
            "NCCL_COMM_ID": "192.0.2.10:29591",
        },
    ]
    assert (tmp_path / "HOME/.cache/tensorfold").is_dir()


@pytest.mark.parametrize(
    ("args", "address"),
    [
        (["--name", "x"], "192.0.2.10"),
        (_placement("4", "29591"), "192.0.2.10"),
        (_placement("2", "29591"), "fe80::1"),
    ],
)
def test_inkspark_without_a_two_rank_placement_never_executes_engine(
    tmp_path: Path, args: list[str], address: str
) -> None:
    result, ran = _inkspark(tmp_path, args, VONK_MASTER_ADDR=address)
    assert result.returncode != 0
    assert ran is None


MIA_SMALL = ROOT / "adapters/inkling/mia-small-tensorfold/place_rank.py"


@pytest.mark.parametrize("world", ["2", "4"])
def test_mia_small_moves_the_platform_placement_into_the_kits_environment(
    tmp_path: Path, world: str
) -> None:
    serve = ["--name", "Inkling-2-Small", "--context", "524288", "--vision"]
    result, ran = _inkspark(
        tmp_path,
        serve + _placement(world, "VONK_MASTER_PORT"),
        launcher=MIA_SMALL,
        VONK_MASTER_ADDR="192.0.2.10",
        VONK_MASTER_PORT="29591",
    )
    assert result.returncode == 0, result.stderr
    assert ran == [
        ["serve", "/models/ink", *serve],
        {
            "TF_INKLING2_RANK": "1",
            "TF_INKLING2_WORLD": world,
            "NCCL_COMM_ID": "192.0.2.10:29591",
        },
    ]


@pytest.mark.parametrize(
    ("args", "address"),
    [
        (["--name", "x"], "192.0.2.10"),
        (_placement("3", "29591"), "192.0.2.10"),
        (
            [
                "--tp",
                "2",
                "--rank",
                "2",
                "--master",
                "VONK_MASTER_ADDR",
                "--master-port",
                "29591",
            ],
            "192.0.2.10",
        ),
        (_placement("4", "29591"), "fe80::1"),
    ],
)
def test_mia_small_without_a_two_or_four_rank_placement_never_executes_engine(
    tmp_path: Path, args: list[str], address: str
) -> None:
    result, ran = _inkspark(
        tmp_path, args, launcher=MIA_SMALL, VONK_MASTER_ADDR=address
    )
    assert result.returncode != 0
    assert ran is None


NEKO_NEMOTRON = (
    ROOT / "adapters/nemotron/neko-legends-super-vl-tensorfold-four/tensorfold-serve"
)
NEKO_KEYS = (
    "TF_TP_WORLD",
    "TF_TP_RANK",
    "TF_TP_MASTER",
    "TF_TP_PORT",
    "TF_TP_ROCE_HCA",
    "TF_NEMOTRON_DISK",
)
NEKO_FABRIC = {
    "VONK_MASTER_ADDR": "192.0.2.10",
    "VONK_MASTER_PORT": "29650",
    "NCCL_IB_HCA": "=roceP2p1s0f1:1",
    "NCCL_IB_GID_INDEX": "3",
    "NCCL_SOCKET_IFNAME": "=enP2p1s0f1np1",
}


def _neko_nemotron(tmp_path: Path, args: list[str], **fabric: str):
    marker = tmp_path / "engine.json"
    executable = tmp_path / "tensorfold-native"
    executable.write_text(
        f"#!{sys.executable}\nimport json, os, sys\n"
        f"open({str(marker)!r}, 'w').write(json.dumps([sys.argv[1:], "
        f"{{k: os.environ.get(k) for k in {NEKO_KEYS!r}}}]))\n"
    )
    executable.chmod(0o755)
    # Only what the test sets: a host's own TF_*/NCCL_*/XDG_* variables never reach the wrapper.
    env = {"PATH": f"{tmp_path}:{os.environ['PATH']}", **fabric}
    for name in ("HOME", "TMPDIR", "XDG_CACHE_HOME"):
        env[name] = str(tmp_path / name)
    result = subprocess.run(
        ["bash", str(NEKO_NEMOTRON), *args],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    ran = json.loads(marker.read_text()) if marker.exists() else None
    return result, ran


def test_neko_nemotron_moves_the_platform_placement_into_the_creators_environment(
    tmp_path: Path,
) -> None:
    serve = ["--name", "model with spaces", "--context", "307200"]
    result, ran = _neko_nemotron(
        tmp_path, serve + _placement("4", "VONK_MASTER_PORT"), **NEKO_FABRIC
    )
    assert result.returncode == 0, result.stderr
    disk = str(tmp_path / "XDG_CACHE_HOME/tensorfold/nemotron-prompt-disk")
    assert ran == [
        ["serve", "/models/target", *serve],
        {
            "TF_TP_WORLD": "4",
            "TF_TP_RANK": "1",
            "TF_TP_MASTER": "192.0.2.10",
            "TF_TP_PORT": "29650",
            "TF_TP_ROCE_HCA": "roceP2p1s0f1:3",
            "TF_NEMOTRON_DISK": disk,
        },
    ]


@pytest.mark.parametrize(
    ("args", "bad"),
    [
        (_placement("2", "VONK_MASTER_PORT"), {}),
        (_placement("4", "VONK_MASTER_PORT"), {"VONK_MASTER_ADDR": "fe80::1"}),
        (_placement("4", "VONK_MASTER_PORT"), {"NCCL_IB_GID_INDEX": ""}),
    ],
)
def test_neko_nemotron_without_a_four_rank_fabric_placement_never_executes_engine(
    tmp_path: Path, args: list[str], bad: dict[str, str]
) -> None:
    result, ran = _neko_nemotron(tmp_path, args, **{**NEKO_FABRIC, **bad})
    assert result.returncode != 0
    assert ran is None


def _run_spark_kit(
    tmp_path: Path,
    adapter: str,
    engines: tuple[str, ...],
    keys: tuple[str, ...],
    args: list[str],
    **extra: str,
):
    """Run a two-Spark kit launcher over fake engines: its result, and the command and `keys` the engine saw."""
    marker = tmp_path / "engine.json"
    for name in engines:
        executable = tmp_path / name
        executable.write_text(
            f"#!{sys.executable}\nimport json, os, sys\n"
            f"open({str(marker)!r}, 'w').write(json.dumps([[{name!r}, *sys.argv[1:]], "
            f"{{k: os.environ.get(k) for k in {keys!r}}}]))\n"
        )
        executable.chmod(0o755)
    env = {
        "PATH": f"{tmp_path}:{os.environ['PATH']}",
        "VONK_MASTER_ADDR": "192.0.2.10",
        "VONK_MASTER_PORT": "29681",
        "NCCL_SOCKET_IFNAME": "=enp1s0f0np0",
        "NCCL_IB_HCA": "=rocep1s0f0:1,roceP2p1s0f0:1",
        "NCCL_IB_GID_INDEX": "3",
        "HOME": str(tmp_path / "HOME"),
        "TMPDIR": str(tmp_path / "TMPDIR"),
        **extra,
    }
    result = subprocess.run(
        [sys.executable, str(ROOT / "adapters" / adapter / "tensorfold-serve"), *args],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    ran = json.loads(marker.read_text()) if marker.exists() else None
    return result, ran


LINGSPARK = (
    "ling/ajensenwaud-lingspark-tensorfold-dual",
    ("tensorfold-native",),
    (
        "TF_LING_RANK",
        "TF_LING_WORLD",
        "NCCL_COMM_ID",
        "TENSORFOLD_MEMORY_RESERVE_GIB",
        "TF_RANK_SECRET_FILE",
    ),
)


@pytest.mark.parametrize(("rank", "reserve"), [("0", "7"), ("1", "6")])
def test_lingspark_places_the_rank_and_reserves_for_the_vision_tower_on_rank_0(
    tmp_path: Path, rank: str, reserve: str
) -> None:
    serve = ["--name", "Ling-3.2-flash", "--context", "1048576", "--vision"]
    placement = _placement("2", "VONK_MASTER_PORT")
    placement[3] = rank
    result, ran = _run_spark_kit(
        tmp_path, *LINGSPARK, serve + placement, TENSORFOLD_MEMORY_RESERVE_GIB="6"
    )
    assert result.returncode == 0, result.stderr
    assert ran is not None
    argv, env = ran
    assert argv == ["tensorfold-native", "serve", "/models/target", *serve]
    assert env["TF_LING_RANK"] == rank
    assert env["TF_LING_WORLD"] == "2"
    assert env["NCCL_COMM_ID"] == "192.0.2.10:29681"
    assert env["TENSORFOLD_MEMORY_RESERVE_GIB"] == reserve
    key = Path(env["TF_RANK_SECRET_FILE"])
    assert key.stat().st_mode & 0o777 == 0o600
    assert 32 <= key.stat().st_size <= 4096


@pytest.mark.parametrize(
    ("args", "address"),
    [
        (["--name", "x"], "192.0.2.10"),
        (_placement("4", "29591"), "192.0.2.10"),
        (_placement("2", "29591"), "fe80::1"),
        (_placement("2", "65535"), "192.0.2.10"),
    ],
)
def test_lingspark_without_a_two_rank_placement_never_executes_engine(
    tmp_path: Path, args: list[str], address: str
) -> None:
    result, ran = _run_spark_kit(
        tmp_path,
        *LINGSPARK,
        args,
        VONK_MASTER_ADDR=address,
        TENSORFOLD_MEMORY_RESERVE_GIB="6",
    )
    assert result.returncode != 0
    assert ran is None


def test_lingspark_ranks_write_identical_key_bytes(tmp_path: Path) -> None:
    keys = []
    for rank in ("0", "1"):
        placement = _placement("2", "VONK_MASTER_PORT")
        placement[3] = rank
        directory = tmp_path / f"rank{rank}"
        directory.mkdir()
        result, ran = _run_spark_kit(
            directory,
            *LINGSPARK,
            ["--vision", *placement],
            TENSORFOLD_MEMORY_RESERVE_GIB="6",
        )
        assert result.returncode == 0, result.stderr
        assert ran is not None
        keys.append(Path(ran[1]["TF_RANK_SECRET_FILE"]).read_bytes())
    assert keys[0] == keys[1]


MUSPARK = (
    "llm/ajensenwaud-muspark-tensorfold-dual",
    ("tensorfold-native", "tf-muse"),
    (
        "TF_TP_WORLD",
        "TF_TP_RANK",
        "TF_TP_MASTER",
        "TF_TP_PORT",
        "TF_TP_ROCE_HCA",
    ),
)
MUSE_SERVE = ["--name", "Muse-Spark-Open", "--parallel", "1", "--no-drafts"]


@pytest.mark.parametrize(
    ("rank", "command"),
    [
        ("0", ["tensorfold-native", "serve", "/models/target", *MUSE_SERVE]),
        ("1", ["tf-muse", "follow", "/models/target"]),
    ],
)
def test_muspark_serves_on_rank_0_and_follows_on_rank_1_over_the_same_link(
    tmp_path: Path, rank: str, command: list[str]
) -> None:
    placement = _placement("2", "VONK_MASTER_PORT")
    placement[3] = rank
    result, ran = _run_spark_kit(tmp_path, *MUSPARK, MUSE_SERVE + placement)
    assert result.returncode == 0, result.stderr
    assert ran == [
        command,
        {
            "TF_TP_WORLD": "2",
            "TF_TP_RANK": rank,
            "TF_TP_MASTER": "192.0.2.10",
            "TF_TP_PORT": "29681",
            "TF_TP_ROCE_HCA": "rocep1s0f0:3,roceP2p1s0f0:3",
        },
    ]


@pytest.mark.parametrize(
    ("args", "bad"),
    [
        (MUSE_SERVE, {}),
        (MUSE_SERVE + _placement("4", "29681"), {}),
        # the engine's plan link listens on the rendezvous port + 7
        (MUSE_SERVE + _placement("2", "65530"), {}),
        (MUSE_SERVE + _placement("2", "29681"), {"VONK_MASTER_ADDR": "fe80::1"}),
        (MUSE_SERVE + _placement("2", "29681"), {"NCCL_IB_HCA": "=a:1,b:1,c:1"}),
        (MUSE_SERVE + _placement("2", "29681"), {"NCCL_IB_HCA": "=rocep1s0f0:2"}),
        (MUSE_SERVE + _placement("2", "29681"), {"NCCL_IB_GID_INDEX": ""}),
    ],
)
def test_muspark_without_a_complete_two_rank_launch_never_executes_an_engine(
    tmp_path: Path, args: list[str], bad: dict[str, str]
) -> None:
    result, ran = _run_spark_kit(tmp_path, *MUSPARK, args, **bad)
    assert result.returncode != 0
    assert ran is None


RIPPLESPARK = (
    "ripple/ajensenwaud-ripplespark-tensorfold-dual",
    ("tensorfold-native", "tf-ricursive"),
    (
        "TF_RICURSIVE_RANK",
        "TF_RICURSIVE_WORLD",
        "TF_RICURSIVE_CONTEXT",
        "TF_RICURSIVE_SLOTS",
        "TF_RICURSIVE_DRAFTER",
        "NCCL_COMM_ID",
        "TF_ROCE_GID_INDEX",
    ),
)
RIPPLE_SERVE = [
    "--name",
    "Ripple-65B-Preview",
    "--parallel",
    "4",
    "--context",
    "262144",
    "--drafter",
    "/models/draft",
]


@pytest.mark.parametrize(
    ("rank", "command", "drafter"),
    [
        ("0", ["tensorfold-native", "serve", "/models/target", *RIPPLE_SERVE], None),
        ("1", ["tf-ricursive", "/models/target", "follow"], "/models/draft"),
    ],
)
def test_ripplespark_serves_on_rank_0_and_follows_with_the_same_shape_on_rank_1(
    tmp_path: Path, rank: str, command: list[str], drafter: str | None
) -> None:
    placement = _placement("2", "VONK_MASTER_PORT")
    placement[3] = rank
    result, ran = _run_spark_kit(tmp_path, *RIPPLESPARK, RIPPLE_SERVE + placement)
    assert result.returncode == 0, result.stderr
    assert ran == [
        command,
        {
            "TF_RICURSIVE_RANK": rank,
            "TF_RICURSIVE_WORLD": "2",
            "TF_RICURSIVE_CONTEXT": "262144",
            "TF_RICURSIVE_SLOTS": "4",
            "TF_RICURSIVE_DRAFTER": drafter,
            "NCCL_COMM_ID": "192.0.2.10:29681",
            "TF_ROCE_GID_INDEX": "3",
        },
    ]


@pytest.mark.parametrize(
    ("args", "bad"),
    [
        (RIPPLE_SERVE, {}),
        (RIPPLE_SERVE + _placement("4", "29681"), {}),
        (RIPPLE_SERVE + _placement("2", "65535"), {}),
        (RIPPLE_SERVE + _placement("2", "29681"), {"VONK_MASTER_ADDR": "fe80::1"}),
        (RIPPLE_SERVE + _placement("2", "29681"), {"NCCL_IB_GID_INDEX": ""}),
        (RIPPLE_SERVE[:-2] + _placement("2", "29681"), {}),
    ],
)
def test_ripplespark_without_a_complete_two_rank_launch_never_executes_an_engine(
    tmp_path: Path, args: list[str], bad: dict[str, str]
) -> None:
    result, ran = _run_spark_kit(tmp_path, *RIPPLESPARK, args, **bad)
    assert result.returncode != 0
    assert ran is None

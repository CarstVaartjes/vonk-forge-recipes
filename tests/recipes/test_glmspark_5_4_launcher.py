from __future__ import annotations

import importlib.machinery
import importlib.util
import os
from pathlib import Path
from types import ModuleType

import pytest

ROOT = Path(__file__).resolve().parents[2]
LAUNCHER = (
    ROOT / "adapters/glm/ajensenwaud-glmspark-5-4-tensorfold-triple/tensorfold-serve"
)


def _load_launcher() -> ModuleType:
    loader = importlib.machinery.SourceFileLoader(
        "glmspark_5_4_tensorfold_serve", str(LAUNCHER)
    )
    spec = importlib.util.spec_from_loader(loader.name, loader)
    assert spec is not None
    module = importlib.util.module_from_spec(spec)
    loader.exec_module(module)
    return module


def _base_env(tmp_path: Path, **extra: str) -> dict[str, str]:
    return {
        "HOME": str(tmp_path / "home"),
        "TMPDIR": str(tmp_path / "tmp"),
        "NCCL_SOCKET_IFNAME": "enp1s0f0np0",
        "NCCL_IB_HCA": "=rocep1s0f0:1,roceP2p1s0f0:1",
        "NCCL_IB_GID_INDEX": "3",
        "VONK_MASTER_ADDR": "192.0.2.10",
        "VONK_MASTER_PORT": "29583",
        "VONK_LOCAL_ADDR": "192.0.2.10",
        **extra,
    }


def _serve_args(rank: str, host: str = "0.0.0.0", port: str = "8888") -> list[str]:
    return [
        "tensorfold-serve",
        "--host",
        host,
        "--port",
        port,
        "--name",
        "GLM-5.4",
        "--context",
        "131072",
        "--parallel",
        "1",
        "--drafter",
        "/models/drafter",
        "--vision",
        "--tp",
        "3",
        "--rank",
        rank,
        "--master",
        "VONK_MASTER_ADDR",
        "--master-port",
        "VONK_MASTER_PORT",
    ]


@pytest.mark.parametrize("rank", ["0", "1", "2"])
def test_glmspark_5_4_places_rank_fabric_and_loopback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, rank: str
) -> None:
    module = _load_launcher()
    captured: list[tuple[str, list[str], dict[str, str]]] = []
    local_addr = f"192.0.2.{10 + int(rank)}"
    env = _base_env(tmp_path, VONK_LOCAL_ADDR=local_addr)
    monkeypatch.setattr(os, "environ", dict(env))
    monkeypatch.setattr("sys.argv", _serve_args(rank))

    def fake_execv(path: str, argv: list[str]) -> None:
        captured.append((path, argv, dict(os.environ)))
        raise SystemExit(0)

    monkeypatch.setattr(os, "execv", fake_execv)
    with pytest.raises(SystemExit) as exc:
        module.main()
    assert exc.value.code == 0
    assert len(captured) == 1
    path, argv, out_env = captured[0]

    assert out_env["TF_TP_ROCE_HCA"] == "rocep1s0f0:3,roceP2p1s0f0:3"
    assert out_env["TF_TP_MASTER"] == "192.0.2.10"
    assert out_env["TF_TP_PORT"] == str(29583 + 18)
    key = Path(out_env["TF_RANK_SECRET_FILE"])
    assert key.is_file()
    assert key.stat().st_mode & 0o777 == 0o600
    assert 32 <= key.stat().st_size <= 4096

    if rank == "0":
        assert path == module.LOOPBACK
        assert argv[:4] == [module.LOOPBACK, module.ENGINE, "serve", module.MODEL]
        assert "--host" in argv
        assert argv[argv.index("--host") + 1] == "0.0.0.0"
        assert out_env["TF_TP_LISTEN"] == local_addr
    else:
        assert path == module.ENGINE
        assert argv[:3] == [module.ENGINE, "serve", module.MODEL]
        assert argv[argv.index("--host") + 1] == "127.0.0.1"
        assert "TF_TP_LISTEN" not in out_env
    assert argv[argv.index("--rank-secret") + 1] == str(key)
    assert argv[argv.index("--tp") + 1] == "3"
    assert argv[argv.index("--rank") + 1] == rank


def test_glmspark_5_4_ranks_share_identical_secret_bytes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = _load_launcher()
    contents: list[bytes] = []
    for rank in ("0", "1", "2"):
        rank_dir = tmp_path / f"r{rank}"
        env = _base_env(rank_dir, VONK_LOCAL_ADDR=f"192.0.2.{10 + int(rank)}")
        monkeypatch.setattr(os, "environ", dict(env))
        monkeypatch.setattr("sys.argv", _serve_args(rank))

        def fake_execv(_path: str, _argv: list[str]) -> None:
            contents.append(Path(os.environ["TF_RANK_SECRET_FILE"]).read_bytes())
            raise SystemExit(0)

        monkeypatch.setattr(os, "execv", fake_execv)
        with pytest.raises(SystemExit):
            module.main()
    assert len(contents) == 3
    assert contents[0] == contents[1] == contents[2]


@pytest.mark.parametrize(
    ("argv_override", "env_override"),
    [
        (
            [
                *_serve_args("0")[:-8],
                "--tp",
                "2",
                "--rank",
                "0",
                "--master",
                "192.0.2.10",
                "--master-port",
                "29583",
            ],
            {},
        ),
        (_serve_args("3"), {}),
        (_serve_args("0"), {"VONK_MASTER_ADDR": "fe80::1"}),
        (_serve_args("0"), {"VONK_LOCAL_ADDR": ""}),
        (_serve_args("0"), {"VONK_MASTER_PORT": "65520"}),
        (_serve_args("0"), {"NCCL_IB_GID_INDEX": ""}),
        (_serve_args("0"), {"NCCL_IB_HCA": "rocep1s0f0:1,rocep1s0f0:1"}),
    ],
)
def test_glmspark_5_4_refuses_invalid_placement_or_fabric(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    argv_override: list[str],
    env_override: dict[str, str],
) -> None:
    module = _load_launcher()
    called = False
    monkeypatch.setattr(os, "environ", _base_env(tmp_path, **env_override))
    monkeypatch.setattr("sys.argv", argv_override)

    def fake_execv(_path: str, _argv: list[str]) -> None:
        nonlocal called
        called = True
        raise AssertionError("execv should not run")

    monkeypatch.setattr(os, "execv", fake_execv)
    with pytest.raises(SystemExit) as exc:
        module.main()
    assert exc.value.code != 0
    assert not called

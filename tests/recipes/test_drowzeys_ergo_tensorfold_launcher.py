"""drowzeys' Ergo kits on four Sparks: the shared tf-ergo-cuda rank wrapper (adapters/_shared/ergo-tensorfold-serve)."""

import json
import os
import signal
import stat
import struct
import sys
from importlib.machinery import SourceFileLoader
from importlib.util import module_from_spec, spec_from_loader
from pathlib import Path

import pytest
from repo_root import ROOT

PLACEMENT = [
    "--tp",
    "4",
    "--master",
    "VONK_MASTER_ADDR",
    "--master-port",
    "VONK_MASTER_PORT",
]
ENVIRON = {
    "VONK_MASTER_ADDR": "192.0.2.10",
    "VONK_MASTER_PORT": "29500",
    "NCCL_IB_HCA": "=rocep1s0f1:1,roceP2p1s0f1:1",
}
SERVE = ["--host", "0.0.0.0", "--port", "8401", "--name", "ergo", "--context", "16384"]


@pytest.fixture
def serve():
    loader = SourceFileLoader(
        "ergo_tensorfold_serve", str(ROOT / "adapters/_shared/ergo-tensorfold-serve")
    )
    spec = spec_from_loader(loader.name, loader)
    assert spec
    module = module_from_spec(spec)
    loader.exec_module(module)
    handlers = {
        number: signal.getsignal(number) for number in (signal.SIGTERM, signal.SIGINT)
    }
    yield module
    for number, handler in handlers.items():  # supervise() installs its own
        signal.signal(number, handler)


def test_ranks_get_the_transport_and_one_shared_key(serve, tmp_path):
    keys = set()
    for rank in ("0", "3"):
        tmpdir = tmp_path / rank
        tmpdir.mkdir()
        environ = dict(ENVIRON, TMPDIR=str(tmpdir))
        values = serve.parse([*SERVE, "--rank", rank, *PLACEMENT])
        env = serve.transport(
            environ, *serve.placement(values, environ), values["--context"]
        )
        placed = {
            name: env[name]
            for name in ("TF_TP_WORLD", "TF_TP_RANK", "TF_TP_MASTER", "TF_TP_PORT")
        }
        assert placed == {
            "TF_TP_WORLD": "4",
            "TF_TP_RANK": rank,
            "TF_TP_MASTER": "192.0.2.10",
            "TF_TP_PORT": "29501",
        }
        assert env["TF_TP_ROCE_HCA"] == "rocep1s0f1"
        assert env["ERGO_CONTEXT"] == "16384"
        key = Path(env["TF_RANK_SECRET_FILE"])
        assert stat.S_IMODE(key.stat().st_mode) == 0o600
        keys.add(key.read_bytes())
    assert len(keys) == 1
    assert 32 <= len(keys.pop()) <= 4096


@pytest.mark.parametrize(
    "argv",
    [
        [
            "--tp",
            "2",
            "--rank",
            "0",
            "--master",
            "192.0.2.10",
            "--master-port",
            "29500",
        ],
        [
            "--tp",
            "4",
            "--rank",
            "0",
            "--master",
            "VONK_MASTER_ADDR",
            "--master-port",
            "29500",
        ],
        [
            "--tp",
            "4",
            "--rank",
            "0",
            "--master",
            "192.0.2.10",
            "--master-port",
            "65530",
        ],
    ],
)
def test_placement_fails_closed(serve, argv):
    values = serve.parse([*SERVE, *argv])
    with pytest.raises(SystemExit):
        serve.placement(values, {})


def test_unknown_argument_refuses(serve):
    with pytest.raises(SystemExit):
        serve.parse([*SERVE, "--parallel", "2", "--rank", "0", *PLACEMENT])


def test_draft_view_indexes_the_single_file(serve, tmp_path):
    draft = tmp_path / "draft"
    draft.mkdir()
    header = json.dumps({"b": {}, "a": {}, "__metadata__": {}}).encode()
    (draft / "model.safetensors").write_bytes(struct.pack("<Q", len(header)) + header)
    (draft / "config.json").write_text("{}")
    view = Path(serve.draft_view(str(draft), str(tmp_path / "tmp")))
    index = json.loads((view / "model.safetensors.index.json").read_text())
    assert index["weight_map"] == {"a": "model.safetensors", "b": "model.safetensors"}
    assert (view / "model.safetensors").resolve() == (
        draft / "model.safetensors"
    ).resolve()


def k4_file(path, layer):
    """A tiny k4 layer file: a routed tensor first, then the two shared tensors, as the release lays them out."""
    tensors = {
        "trellis.up.mul1": b"r" * 8,
        "shared.trellis.up.mul1": bytes([layer]) * 4,
        "shared.trellis.down.mul1": b"d" * 4,
    }
    header: dict[str, object] = {
        "__metadata__": {"k": "4", "codebook": "mul1 0x83DCD12D, E4M3"}
    }
    at = 0
    for name, data in tensors.items():
        header[name] = {
            "dtype": "U8",
            "shape": [len(data)],
            "data_offsets": [at, at + len(data)],
        }
        at += len(data)
    text = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(text)) + text + b"".join(tensors.values()))
    return 8 + len(text)


def test_rank_folder_keeps_its_own_slices_and_resumes(serve, tmp_path, monkeypatch):
    target = tmp_path / "target"
    (target / "experts").mkdir(parents=True)
    bases = {
        layer: k4_file(
            target / f"experts/exlr8-layer-{layer:03d}.k4.safetensors", layer
        )
        for layer in (1, 2, 3)
    }
    monkeypatch.setattr(serve, "TARGET", str(target))
    monkeypatch.setattr(serve, "LAYERS", range(1, 4))
    monkeypatch.setattr(serve, "K4_SHARED_TENSOR", 4)
    cache = tmp_path / "cache"
    stale = (
        cache / "ergo-exlr8-k2-r3"
    )  # this Spark held rank 3 before the ranks were re-mapped
    stale.mkdir(parents=True)
    (stale / "moe_L01.x8s").write_text("rank 3")
    calls = []

    def run(command, check):
        _, _, source, shared, stage, world, first, last, manifest = command
        assert (source, shared, world, last, manifest) == (
            str(target),
            str(cache / "ergo-exlr8-k2-k4shared"),
            "4",
            first,
            "k2",
        )
        calls.append(int(first))
        for rank in range(4):
            (Path(stage) / f"r{rank}").mkdir(parents=True, exist_ok=True)
            (Path(stage) / f"r{rank}" / f"moe_L{int(first):02d}.x8s").write_text(
                f"rank {rank}"
            )
        failed = int(first) == 2 and len(calls) == 2  # the first try at layer 2 fails
        return type("Done", (), {"returncode": 1 if failed else 0})()

    with pytest.raises(SystemExit):
        serve.rank_folder("k2", 1, str(cache), run)
    folder = cache / "ergo-exlr8-k2-r1"
    assert sorted(p.name for p in folder.iterdir()) == ["moe_L01.x8s"]
    shared = cache / "ergo-exlr8-k2-k4shared/exlr8-layer-003.k4shared.safetensors"
    cut = shared.stat().st_mtime_ns
    assert serve.rank_folder("k2", 1, str(cache), run) == str(folder)
    assert calls == [1, 2, 2, 3]
    assert shared.stat().st_mtime_ns == cut  # cut once
    assert {(folder / f"moe_L0{layer}.x8s").read_text() for layer in (1, 2, 3)} == {
        "rank 1"
    }
    assert (folder / "ergo_tp_slice").read_text() == "4 1 split\n"
    assert str((folder / "dense").readlink()) == f"{target}/dense"
    assert not (cache / "ergo-exlr8-k2-stage").exists()
    assert not stale.exists()
    # fetch_k4shared.py's layout: a 64 KiB header, the two tensors, their offsets in the source file
    raw = shared.read_bytes()
    size = struct.unpack("<Q", raw[:8])[0]
    header = json.loads(raw[8 : 8 + size])
    assert 8 + size == serve.K4_HEADER
    begin, end = header["shared.trellis.up.mul1"]["data_offsets"]
    assert raw[serve.K4_HEADER + begin : serve.K4_HEADER + end] == bytes([3]) * 4
    assert header["__metadata__"]["shared.trellis.up.mul1.source_offset"] == str(
        bases[3] + 8
    )
    assert header["__metadata__"]["shared.trellis.down.mul1.source_offset"] == str(
        bases[3] + 12
    )


def test_rank_zero_starts_the_front_end_once_the_engine_serves_and_ends_with_it(
    serve, tmp_path
):
    marker = tmp_path / "front-started"
    engine = [
        sys.executable,
        "-c",
        "import time; print('RESULT rank 0: serving on control port 8189', flush=True); time.sleep(60)",
    ]
    front = [
        sys.executable,
        "-c",
        f"import sys; open({str(marker)!r}, 'w').close(); sys.exit(3)",
    ]
    assert serve.supervise(engine, front, dict(os.environ), str(tmp_path)) == 3
    assert marker.exists()


def test_rank_zero_exits_when_the_engine_fails_before_serving(serve, tmp_path):
    engine = [sys.executable, "-c", "import sys; sys.exit(7)"]
    front = [sys.executable, "-c", "raise SystemExit('the front end must not start')"]
    assert serve.supervise(engine, front, dict(os.environ), str(tmp_path)) == 7

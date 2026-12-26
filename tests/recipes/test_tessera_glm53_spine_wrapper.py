"""The spine-aware GLM-5.3 wrapper serves the weights with the drafter's files laid over them, as one rank of four."""

from __future__ import annotations

import os
import subprocess
from itertools import pairwise
from pathlib import Path

from repo_root import ROOT

WRAPPER = ROOT / "adapters/glm/1890peachypeachy-tessera-glm53-four/tessera-spine-serve"


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def test_a_rank_serves_the_paired_view_again_after_a_restart(tmp_path: Path) -> None:
    mounts = tmp_path / "mounts"
    _write(mounts / "target/config.json", "target")
    _write(mounts / "target/dense/exlr8-vocab.safetensors", "target")
    _write(mounts / "target/dense/exlr8-dense-000.safetensors", "target")
    _write(mounts / "target/manifests/exlr8-manifest-bit280.json", "target")
    _write(mounts / "draft/dense/exlr8-vocab.safetensors", "draft")
    _write(mounts / "draft/drafter/config.json", "draft")
    _write(mounts / "draft/manifests/exlr8-manifest-bit280-spine-aware.json", "draft")
    wrapper = tmp_path / "tessera-serve"
    wrapper.write_text(
        WRAPPER.read_text().replace("mounts=/models", f"mounts={mounts}")
    )
    fake = tmp_path / "bin/tesserax"
    _write(fake, '#!/bin/sh\nprintf "%s\\n" "$@"\n')
    fake.chmod(0o755)
    environment = {
        "PATH": f"{fake.parent}:{os.environ['PATH']}",
        "XDG_CACHE_HOME": str(tmp_path / "cache"),
        "VONK_RANK": "2",
        "VONK_PEER_ADDRS": "10.0.0.1,10.0.0.2,10.0.0.3,10.0.0.4",
        "VONK_MASTER_PORT": "29500",
        "NCCL_IB_HCA": "=rocep1s0f1:1,roceP2p1s0f1:1",
    }

    words: list[str] = []
    for _start in range(2):
        words = subprocess.run(
            ["bash", str(wrapper), "--max-model-len", "786432"],
            env=environment,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.splitlines()

    value = dict(pairwise(words))
    view = Path(value["--model"])
    assert {
        str(path.relative_to(view)): path.read_text()
        for path in view.rglob("*", recurse_symlinks=True)
        if path.is_file()
    } == {
        "config.json": "target",
        "dense/exlr8-vocab.safetensors": "draft",
        "dense/exlr8-dense-000.safetensors": "target",
        "manifests/exlr8-manifest-bit280.json": "target",
        "manifests/exlr8-manifest-bit280-spine-aware.json": "draft",
        "drafter/config.json": "draft",
    }
    assert value["--manifest"] == "bit280-spine-aware"
    assert value["--max-model-len"] == "786432"
    assert value["--rank"] == "2"
    assert value["--peers"] == ",".join(f"10.0.0.{n}:29500" for n in (1, 2, 3, 4))
    assert value["--verbs"] == "rocep1s0f1,roceP2p1s0f1"

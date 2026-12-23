"""``nemochonk-serve`` prepares MiaAI-Lab's container entrypoint and becomes it, run here with fakes of it and of the sidecar builder.

The entrypoint gets the recipe's settings as the creator's variables. The draft-head sidecar is made once, on the first start:
a later start reuses it, a failed build serves without it, and a start stopped during the build leaves nothing a later start
would take for a finished file.
"""

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest
from repo_root import ROOT

LAUNCHER = ROOT / "adapters/mistral/mia-nemochonk-engine-single/nemochonk-serve"
ARGS = [
    "--host",
    "0.0.0.0",
    "--port",
    "8888",
    "--max-seq-len",
    "1048576",
    "--slots",
    "8",
]
ENTRYPOINT = """#!/bin/bash
printf '%s\\n' "$1" "$HOST" "$PORT" "$MAX_SEQ_LEN" "$MAX_SLOTS" "$MODEL_DIR" "$SOCK_PATH" "$PCA_SIDECAR" "${SKIP_PCA:-}" > "$ENTRY_LOG"
exit 7
"""
# Writes half the sidecar, then waits (until its launcher is gone), fails or finishes as $BUILD says.
BUILDER = """import os, sys, time
out = open(sys.argv[sys.argv.index("--out") + 1], "w")
out.write("half")
out.flush()
if os.environ["BUILD"] == "fail":
    sys.exit(1)
parent = os.getppid()
while os.environ["BUILD"] == "hang" and os.getppid() == parent:
    time.sleep(0.02)
out.write(" whole")
"""
FIELDS = [
    "command",
    "host",
    "port",
    "context",
    "slots",
    "model",
    "socket",
    "sidecar",
    "skip",
]


class Launch:
    def __init__(self, root: Path) -> None:
        self.cache = root / "cache/nemochonk-engine"
        self.log = root / "entry.log"
        for folder in ("kit/docker", "kit/scripts", "models"):
            (root / folder).mkdir(parents=True)
        (root / "kit/docker/entrypoint.sh").write_text(ENTRYPOINT)
        (root / "kit/docker/entrypoint.sh").chmod(0o755)
        (root / "kit/scripts/build_pca_head.py").write_text(BUILDER)
        (root / "models/consolidated.safetensors.index.json").write_text(json.dumps({}))
        self.environ = {
            "PATH": os.environ["PATH"],
            "ROOT": str(root / "kit"),
            "MODEL_DIR": str(root / "models"),
            "HOME": str(root / "cache/home"),
            "XDG_CACHE_HOME": str(root / "cache"),
            "TMPDIR": str(root),
            "PY_BIN": sys.executable,
            "ENTRY_LOG": str(self.log),
        }

    def start(self, build: str, *arguments: str) -> subprocess.Popen[bytes]:
        self.log.unlink(missing_ok=True)
        return subprocess.Popen(
            ["bash", str(LAUNCHER), *(arguments or ARGS)],
            env={**self.environ, "BUILD": build},
        )

    def served(self) -> dict[str, str]:
        return dict(zip(FIELDS, self.log.read_text().split("\n"), strict=False))


@pytest.fixture
def launch(tmp_path: Path) -> Launch:
    return Launch(tmp_path)


def test_the_first_start_makes_the_sidecar_and_later_starts_reuse_it(
    launch: Launch, tmp_path: Path
) -> None:
    assert launch.start("finish").wait(timeout=30) == 7
    served = launch.served()
    sidecar = Path(served.pop("sidecar"))
    assert served == {
        "command": "serve",
        "host": "0.0.0.0",
        "port": "8888",
        "context": "1048576",
        "slots": "8",
        "model": str(tmp_path / "models"),
        "socket": str(tmp_path / "nemochonk_engine.sock"),
        "skip": "",
    }
    assert sidecar.read_text() == "half whole"
    # A builder that would fail is never asked.
    assert launch.start("fail").wait(timeout=30) == 7
    assert launch.served()["sidecar"] == str(sidecar)
    assert launch.served()["skip"] == ""


def test_a_failed_sidecar_build_still_serves_and_is_tried_again(launch: Launch) -> None:
    assert launch.start("fail").wait(timeout=30) == 7
    assert launch.served()["skip"] == "1"
    assert launch.start("finish").wait(timeout=30) == 7
    assert launch.served()["skip"] == ""
    assert Path(launch.served()["sidecar"]).read_text() == "half whole"


def test_a_stop_during_the_build_leaves_no_sidecar_to_reuse(launch: Launch) -> None:
    process = launch.start("hang")
    deadline = time.monotonic() + 30
    while not list(launch.cache.glob("*")) and time.monotonic() < deadline:
        time.sleep(0.01)
    process.send_signal(signal.SIGTERM)
    assert process.wait(timeout=30) == 143
    assert not launch.log.exists()
    assert launch.start("finish").wait(timeout=30) == 7
    assert Path(launch.served()["sidecar"]).read_text() == "half whole"


@pytest.mark.parametrize(
    "arguments", [ARGS[:-2], [*ARGS[:-1], "many"], [*ARGS, "--api-key", "x"], ARGS[2:]]
)
def test_a_launch_it_cannot_place_is_refused_before_anything_starts(
    launch: Launch, arguments: list[str]
) -> None:
    assert launch.start("finish", *arguments).wait(timeout=30) == 2
    assert not launch.cache.exists()
    assert not launch.log.exists()

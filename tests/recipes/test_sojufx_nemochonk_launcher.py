"""sojufx's NemoChonk launcher: the 2-bit head screen is built once from the model, a stopped first start heals."""

import os
import subprocess
from pathlib import Path

from repo_root import ROOT

LAUNCHER = ROOT / "adapters/mistral/sojufx-nemochonk-nano-nvfp4-single/vllm"
# The fake interpreter logs each call; the builder fake writes its target through a .tmp file like the real script.
FAKE_PYTHON = """#!/bin/bash
echo "python $*" >> "$LOG"
case "$1" in
  -c) echo "$SITE" ;;
  -m) ;;
  *make_q2_head.py) [ -n "${STOP:-}" ] && exit 1; echo screen > "$3.tmp"; mv "$3.tmp" "$3" ;;
esac
"""


def start(tmp_path: Path, *args: str, q2: str = "1", stop: bool = False) -> list[str]:
    cache = tmp_path / "cache"
    fake = tmp_path / "python"
    fake.write_text(FAKE_PYTHON)
    fake.chmod(0o755)
    script = tmp_path / "launcher"
    script.write_text(
        LAUNCHER.read_text()
        .replace("/outputs/cache", str(cache))
        .replace("/opt/sglang/bin/python", str(fake))
    )
    env = {
        **os.environ,
        "LOG": str(tmp_path / "log"),
        "SITE": "/site",
        "NEMO_Q2_HEAD": q2,
    }
    if stop:
        env["STOP"] = "1"
    result = subprocess.run(["sh", str(script), *args], env=env, check=False)
    assert (result.returncode != 0) == stop
    return (tmp_path / "log").read_text().splitlines()


def builds(lines: list[str]) -> int:
    return sum("make_q2_head.py /models" in line for line in lines)


def test_screen_is_built_once_then_engine_starts(tmp_path: Path) -> None:
    first = start(tmp_path, "serve", "/models")
    assert builds(first) == 1
    assert first[-1] == "python -m vllm.entrypoints.cli.main serve /models"
    assert (tmp_path / "cache/nemochonk/q2-head-g64-v1.pt").is_file()
    second = start(tmp_path, "serve")
    assert builds(second) == 1  # the log is shared: no second build


def test_stopped_first_start_heals(tmp_path: Path) -> None:
    start(tmp_path, stop=True)
    target = tmp_path / "cache/nemochonk/q2-head-g64-v1.pt"
    assert not target.exists()
    target.with_name(target.name + ".build").write_text("half")
    lines = start(tmp_path)
    assert builds(lines) == 2
    assert target.read_text() == "screen\n"
    assert not target.with_name(target.name + ".build").exists()


def test_screen_off_builds_nothing(tmp_path: Path) -> None:
    assert builds(start(tmp_path, q2="0")) == 0

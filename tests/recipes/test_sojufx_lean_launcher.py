"""sojufx's lean launcher: the drafter conversion runs once, a leftover work folder is cleaned, the argument is rewritten.

``sglang-serve`` converts the mounted DFlash2 drafter once into the installation's cache (a finished folder is renamed
into place after a ``sync``), removes any leftover work folder on every start, seeds the tactic file under ``$HOME`` and
starts the server on the converted folder wherever the arguments name ``/models/draft``. Run with a fake ``python3``.
"""

import os
import subprocess
from pathlib import Path

from repo_root import ROOT

LAUNCHER = ROOT / "adapters/qwen/sojufx-qwen4-sglang-lean-single/sglang-serve"
# The fake logs each call; the converter fake writes its --output folder, the server fake just logs its arguments.
FAKE_PYTHON = """#!/bin/bash
echo "python3 $*" >> "$LOG"
if [ "$1" = -m ]; then exit 0; fi
while [ $# -gt 0 ]; do
  case "$1" in --output) out=$2; shift 2 ;; *) shift ;; esac
done
mkdir -p "$out"
echo converted > "$out/model.safetensors"
"""


def start(tmp_path: Path, *args: str) -> list[str]:
    """Run a copy of the launcher with its absolute paths moved under ``tmp_path``; return the fake's log lines."""
    draft, cache, seed = (
        tmp_path / "mounted-draft",
        tmp_path / "cache",
        tmp_path / "seed.json",
    )
    draft.mkdir(parents=True, exist_ok=True)
    (draft / "config.json").write_text("{}")
    seed.write_text("{}")
    source = LAUNCHER.read_text()
    text = source
    for old, new in (
        ("/models/draft", str(draft)),
        ("/outputs/cache", str(cache)),
        ("/opt/vonk/tactics-seed.json", str(seed)),
    ):
        text = text.replace(old, new)
    script = tmp_path / "launcher"
    script.write_text(text)
    fake = tmp_path / "bin/python3"
    fake.parent.mkdir(exist_ok=True)
    fake.write_text(FAKE_PYTHON)
    fake.chmod(0o755)
    log = tmp_path / "log"
    env = {
        **os.environ,
        "PATH": f"{fake.parent}:{os.environ['PATH']}",
        "LOG": str(log),
        "HOME": str(tmp_path / "home"),
    }
    subprocess.run(["sh", str(script), *args], env=env, check=True)
    return log.read_text().splitlines()


def test_arguments_name_the_converted_folder(tmp_path: Path) -> None:
    draft = tmp_path / "mounted-draft"
    lines = start(
        tmp_path,
        "--x",
        "1",
        "--speculative-draft-model-path",
        str(draft),
        f"--y={draft}",
    )
    converted = tmp_path / "cache/sojufx-lean/draft-mxfp8-gateup"
    assert lines[-1] == (
        f"python3 -m sglang.launch_server --x 1 --speculative-draft-model-path {converted} --y={converted}"
    )
    assert (
        tmp_path
        / "home/.cache/sglang/flashinfer/autotune/0.7.4/sm121/99e8ce65f11a137a/rank_tp0_pp0_dp0.json"
    ).is_file()


def test_conversion_runs_once(tmp_path: Path) -> None:
    first = start(tmp_path)
    second = start(tmp_path)
    assert sum("mx8_draft_convert.py" in line for line in first) == 1
    assert (
        sum("mx8_draft_convert.py" in line for line in second) == 1
    )  # the log is shared: no second run
    assert not (tmp_path / "cache/sojufx-lean/work").exists()


def test_leftover_work_folder_is_removed_and_conversion_redone(tmp_path: Path) -> None:
    stale = tmp_path / "cache/sojufx-lean/work/out"
    stale.mkdir(parents=True)
    (stale / "half").write_text("x")
    lines = start(tmp_path)
    assert sum("mx8_draft_convert.py" in line for line in lines) == 1
    assert not (tmp_path / "cache/sojufx-lean/work").exists()
    assert (
        tmp_path / "cache/sojufx-lean/draft-mxfp8-gateup/model.safetensors"
    ).is_file()

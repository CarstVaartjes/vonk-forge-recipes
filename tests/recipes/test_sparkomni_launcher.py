# SPDX-License-Identifier: Apache-2.0
"""Behaviour tests for the SparkOmni Glitter POSIX launcher wrapper."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LAUNCHER = ROOT / "adapters/minicpm/enntity-glitter-sparkomni/pytorch-server"


def _run(
    *args: str, env_extra: dict[str, str] | None = None
) -> subprocess.CompletedProcess[str]:
    env = {**os.environ, **(env_extra or {})}
    return subprocess.run(
        [str(LAUNCHER), *args],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )


def test_launcher_maps_platform_flags_and_defaults_model(tmp_path: Path) -> None:
    fake_bin = tmp_path / "sparkomni-server"
    fake_bin.write_text("#!/bin/sh\nexit 0\n")
    fake_bin.chmod(0o755)
    res = _run(
        "--dry-run",
        "--host",
        "0.0.0.0",
        "--port",
        "8000",
        "--served-model-name",
        "minicpm-o-5-5",
        "--max-model-len",
        "262144",
        "--slot-ctx",
        "32768",
        "--max-concurrent",
        "8",
        "--chunk",
        "16384",
        env_extra={"SPARKOMNI_BIN": str(fake_bin)},
    )
    assert res.returncode == 0, res.stderr
    assert res.stdout.splitlines() == [
        str(fake_bin),
        "--model",
        "/models",
        "--host",
        "0.0.0.0",
        "--port",
        "8000",
        "--model-id",
        "minicpm-o-5-5",
        "--max-ctx",
        "262144",
        "--slot-ctx",
        "32768",
        "--max-concurrent",
        "8",
        "--chunk",
        "16384",
    ]


def test_launcher_clamps_slot_ctx_to_max_model_len(tmp_path: Path) -> None:
    fake_bin = tmp_path / "sparkomni-server"
    fake_bin.write_text("#!/bin/sh\nexit 0\n")
    fake_bin.chmod(0o755)
    res = _run(
        "--dry-run",
        "--max-model-len",
        "16384",
        "--slot-ctx",
        "32768",
        env_extra={"SPARKOMNI_BIN": str(fake_bin)},
    )
    assert res.returncode == 0, res.stderr
    lines = res.stdout.splitlines()
    assert lines[lines.index("--max-ctx") + 1] == "16384"
    assert lines[lines.index("--slot-ctx") + 1] == "16384"


def test_launcher_check_and_invalid_arguments(tmp_path: Path) -> None:
    fake_bin = tmp_path / "sparkomni-server"
    fake_bin.write_text("#!/bin/sh\nexit 0\n")
    fake_bin.chmod(0o755)
    assert _run("--check", env_extra={"SPARKOMNI_BIN": str(fake_bin)}).returncode == 0
    assert (
        _run(
            "--check", env_extra={"SPARKOMNI_BIN": str(tmp_path / "missing")}
        ).returncode
        != 0
    )
    assert _run("--unknown-flag").returncode == 2
    assert _run("--max-model-len", "not-a-number").returncode == 2
    assert _run("--max-model-len").returncode == 2

"""The REXL3 image's ``/opt/vonk/bin/rexl3-serve`` raises the open-file limit as the creator's kit does, then execs the engine.

The kit's ``scripts/serve.sh`` runs ``ulimit -n 65536`` before ``rexl3-serve``; the platform's container has no field for it.
The launcher passes every argument through unchanged, so the recipe's own arguments are the ones launched.
"""

import resource
import subprocess
from pathlib import Path

import pytest
from repo_root import ROOT

LAUNCHERS = [
    ROOT / "adapters/llm/vcruz305-rexl3-muse-glimmer/rexl3-serve",
    ROOT / "adapters/deepseek/vcruz305-rexl3-1214-single/rexl3-serve",
]
ENGINE_PATH = "/opt/vonk/libexec/rexl3-serve"
# Prints its arguments one a line, then the open-file limit it runs with.
FAKE_ENGINE = '#!/bin/sh\nfor argument in "$@"; do echo "arg:$argument"; done\necho "nofile:$(ulimit -n)"\n'


@pytest.mark.parametrize("launcher_path", LAUNCHERS, ids=lambda path: path.parent.name)
def test_the_engine_gets_every_argument_and_a_raised_open_file_limit(
    tmp_path: Path, launcher_path: Path
) -> None:
    engine = tmp_path / "rexl3-serve"
    engine.write_text(FAKE_ENGINE)
    engine.chmod(0o755)
    text = launcher_path.read_text()
    assert ENGINE_PATH in text
    launcher = tmp_path / "launcher"
    launcher.write_text(text.replace(ENGINE_PATH, str(engine)))
    arguments = [
        "--model",
        "/models/target",
        "--served-model-name",
        "a name with spaces",
        "--allow-unvalidated-pack",
    ]
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    low = min(256, soft)

    def start_low() -> None:
        resource.setrlimit(resource.RLIMIT_NOFILE, (low, hard))

    result = subprocess.run(
        ["sh", str(launcher), *arguments],
        capture_output=True,
        text=True,
        check=True,
        preexec_fn=start_low,
    )
    lines = result.stdout.splitlines()
    assert lines[:-1] == [f"arg:{argument}" for argument in arguments]
    wanted = 65536 if hard == resource.RLIM_INFINITY or hard >= 65536 else hard
    assert lines[-1] == f"nofile:{wanted}"

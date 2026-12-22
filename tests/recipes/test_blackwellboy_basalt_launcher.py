"""Blackwellboy's Basalt entrypoint hands the recipe's arguments to `basalt serve` unchanged and becomes it."""

import subprocess
from pathlib import Path

from repo_root import ROOT

LAUNCHER = ROOT / "adapters/qwen/blackwellboy-be-basalt-single/basalt-serve"


def test_the_server_gets_the_recipe_arguments(tmp_path: Path) -> None:
    engine = tmp_path / "basalt"
    engine.write_text('#!/bin/sh\nprintf "%s\\n" "$$" "$@"\nexit 7\n')
    engine.chmod(0o755)
    launcher = tmp_path / "basalt-serve"
    launcher.write_text(
        LAUNCHER.read_text().replace("/opt/basalt/bin/basalt", str(engine))
    )
    launcher.chmod(0o755)
    arguments = ["--allowed-host", "*", "--exp", "dec_gguf=1,tile_min=9"]

    with subprocess.Popen(
        [str(launcher), *arguments], cwd=tmp_path, stdout=subprocess.PIPE, text=True
    ) as process:
        output, _ = process.communicate(timeout=10)

    assert output.splitlines() == [str(process.pid), "serve", *arguments]
    assert process.returncode == 7

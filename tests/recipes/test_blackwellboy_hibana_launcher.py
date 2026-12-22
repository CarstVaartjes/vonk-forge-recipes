"""Blackwellboy's Hibana image starts the engine with the recipe's settings and a ready extension cache."""

import json
import os
import subprocess
import sys
from itertools import pairwise
from pathlib import Path

from repo_root import ROOT

LAUNCHER = ROOT / "adapters/qwen/blackwellboy-be-hibana-single/hibana-serve"
STATE_NAMES = (
    "HOME",
    "XDG_CACHE_HOME",
    "CUDA_CACHE_PATH",
    "FLASHINFER_WORKSPACE_BASE",
    "TORCH_EXTENSIONS_DIR",
    "TRITON_CACHE_DIR",
    "HIBANA_RESULTS",
)


def test_the_engine_gets_the_recipe_settings_and_a_ready_cache(tmp_path: Path) -> None:
    prebuilt = tmp_path / "prebuilt"
    (prebuilt / "hibana_a").mkdir(parents=True)
    (prebuilt / "hibana_a" / "build.so").write_text("built")
    engine = tmp_path / "hibana"
    engine.write_text(
        f"#!{sys.executable}\nimport json, sys\nprint(json.dumps(sys.argv[1:]))\n"
    )
    engine.chmod(0o755)
    launcher = tmp_path / "launcher.py"
    launcher.write_text(
        LAUNCHER.read_text()
        .replace("/opt/hibana-prebuilt/torch_extensions", str(prebuilt))
        .replace("/opt/hibana/.venv/bin/hibana", str(engine))
    )
    state = {name: str(tmp_path / "cache" / name.lower()) for name in STATE_NAMES}
    extensions = Path(state["TORCH_EXTENSIONS_DIR"])
    stale = extensions / "hibana_first_use" / "lock"
    stale.parent.mkdir(parents=True)
    stale.touch()

    result = subprocess.run(
        [
            sys.executable,
            str(launcher),
            *("--host", "0.0.0.0", "--port", "30008", "--profile", "throughput"),
            *("--max-context", "262144", "--max-batch", "128"),
        ],
        capture_output=True,
        text=True,
        check=True,
        env={"PATH": os.environ["PATH"], **state},
    )

    received = json.loads(result.stdout)
    assert received[:2] == ["serve", "qwen4"]
    assert {"--throughput", "--no-fetch"} <= set(received)
    options = dict(pairwise(received))
    assert options["--host"] == "0.0.0.0"
    assert options["--port"] == "30008"
    assert options["--context-length"] == "262144"
    assert options["--max-batch"] == "128"
    assert (extensions / "hibana_a" / "build.so").is_file()
    assert not stale.exists()
    assert all(Path(path).is_dir() for path in state.values())

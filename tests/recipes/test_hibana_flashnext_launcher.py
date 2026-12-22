"""prestonlogan's Flash Next image hands the recipe's settings to the creator's serve script.

The launcher runs against a stand-in script, so the test shows what the vendored ``tools/serve.sh`` receives without running it.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

from repo_root import ROOT

LAUNCHER = ROOT / "adapters/qwen/prestonlogan-hibana-flashnext-single/hibana-serve"
STATE_NAMES = (
    "HOME",
    "XDG_CACHE_HOME",
    "CUDA_CACHE_PATH",
    "FLASHINFER_WORKSPACE_BASE",
    "TORCH_EXTENSIONS_DIR",
    "TRITON_CACHE_DIR",
)


def test_the_script_gets_the_recipe_arguments_and_a_ready_cache(tmp_path: Path) -> None:
    prebuilt = tmp_path / "prebuilt"
    (prebuilt / "hibana_a").mkdir(parents=True)
    (prebuilt / "hibana_a" / "build.so").write_text("built")
    script = tmp_path / "serve.sh"
    script.write_text(
        f"exec '{sys.executable}' -c 'import json, os; print(json.dumps(dict(os.environ)))'\n"
    )
    launcher = tmp_path / "launcher.py"
    launcher.write_text(
        LAUNCHER.read_text()
        .replace("/opt/hibana-prebuilt/torch_extensions", str(prebuilt))
        .replace("/opt/vonk/tools/serve.sh", str(script))
    )
    state = {name: str(tmp_path / "cache" / name.lower()) for name in STATE_NAMES}
    result = subprocess.run(
        [
            sys.executable,
            str(launcher),
            *("--host", "0.0.0.0", "--port", "8888"),
            *("--max-context", "262144", "--max-batch", "4"),
        ],
        capture_output=True,
        text=True,
        check=True,
        env={"PATH": os.environ["PATH"], "TUNING": "v1.1", **state},
    )
    received = json.loads(result.stdout)
    expected = {
        "HOST": "0.0.0.0",
        "PORT": "8888",
        "CONTEXT": "262144",
        "PARALLEL": "4",
        "TUNING": "v1.1",
    }
    assert {name: received[name] for name in expected} == expected
    assert (Path(state["TORCH_EXTENSIONS_DIR"]) / "hibana_a" / "build.so").is_file()
    assert all(Path(path).is_dir() for path in state.values())

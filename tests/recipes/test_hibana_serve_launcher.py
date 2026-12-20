"""The Hibana image's ``/opt/vonk/bin/hibana-serve`` serves as the creator's ``tools/serve.py`` does and seeds the extension cache.

The creator's serve.py calls ``hibana.api.server.serve`` directly (the ``hibana serve`` command relaxes the acceptance of drafted
tokens). The launcher takes the host, port, context and batch size from the recipe's arguments and the speculation depth from
``HIBANA_SPEC``. The platform's root is read-only, so it copies the image's prebuilt CUDA extensions into the writable
``TORCH_EXTENSIONS_DIR`` once and leaves a build that is already there untouched.
"""

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

from repo_root import ROOT

LAUNCHER = ROOT / "adapters/mistral/prestonlogan-hibana-nemochonk-single/hibana-serve"
PREBUILT = "/opt/hibana-prebuilt/torch_extensions"
FAKE_SERVE = (
    "import json, os\n"
    "def serve(**kwargs):\n"
    "    print(json.dumps({'kwargs': kwargs, 'listing': sorted(os.listdir(os.environ['TORCH_EXTENSIONS_DIR']))}))\n"
)
STATE_NAMES = (
    "HOME",
    "XDG_CACHE_HOME",
    "CUDA_CACHE_PATH",
    "FLASHINFER_WORKSPACE_BASE",
    "TRITON_CACHE_DIR",
)


def run(tmp_path: Path, *, existing: bool) -> dict[str, Any]:
    package = tmp_path / "fake" / "hibana" / "api"
    package.mkdir(parents=True)
    (package.parent / "__init__.py").write_text("")
    (package / "__init__.py").write_text("")
    (package / "server.py").write_text(FAKE_SERVE)
    prebuilt = tmp_path / "prebuilt"
    for name in ("hibana_a", "hibana_b"):
        (prebuilt / name).mkdir(parents=True)
        (prebuilt / name / "build.so").write_text(name)
    target = tmp_path / "cache" / "torch_extensions"
    if existing:
        (target / "hibana_a").mkdir(parents=True)
        (target / "hibana_a" / "build.so").write_text("kept")
        (target / "hibana_a" / "lock").write_text("")
    text = LAUNCHER.read_text()
    assert PREBUILT in text
    launcher = tmp_path / "launcher.py"
    launcher.write_text(text.replace(PREBUILT, str(prebuilt)))
    state = {name: str(tmp_path / "cache" / name.lower()) for name in STATE_NAMES}
    result = subprocess.run(
        [
            sys.executable,
            str(launcher),
            "--host",
            "0.0.0.0",
            "--port",
            "8888",
            "--max-context",
            "1048576",
            "--max-batch",
            "8",
        ],
        capture_output=True,
        text=True,
        check=True,
        env={
            **os.environ,
            **state,
            "PYTHONPATH": str(tmp_path / "fake"),
            "TORCH_EXTENSIONS_DIR": str(target),
            "HIBANA_SPEC": "3",
        },
    )
    answer = json.loads(result.stdout)
    answer["kept"] = (target / "hibana_a" / "build.so").read_text()
    answer["copied"] = (target / "hibana_b" / "build.so").read_text()
    answer["lock_left"] = (target / "hibana_a" / "lock").exists()
    answer["state_created"] = all(Path(path).is_dir() for path in state.values())
    return answer


def test_serve_gets_the_creators_arguments_and_the_state_directories_exist(
    tmp_path: Path,
) -> None:
    answer = run(tmp_path, existing=False)
    assert answer["kwargs"] == {
        "host": "0.0.0.0",
        "port": 8888,
        "target": "nemochonk",
        "proposer": "mtp",
        "spec": 3,
        "state_strategy": "snapshots",
        "max_batch": 8,
        "max_context": 1048576,
    }
    assert answer["state_created"]


def test_prebuilt_extensions_are_copied_once_and_never_over_a_build_there(
    tmp_path: Path,
) -> None:
    fresh = run(tmp_path / "fresh", existing=False)
    assert fresh["listing"] == ["hibana_a", "hibana_b"]
    assert fresh["kept"] == "hibana_a"
    held = run(tmp_path / "held", existing=True)
    assert held["listing"] == ["hibana_a", "hibana_b"]
    assert held["kept"] == "kept"
    assert held["copied"] == "hibana_b"
    assert (
        held["lock_left"] is False
    )  # a killed build's stale lock is cleared and serve() is reached

"""The Nemotron-Labs-Image job against a stand-in for the kit's server.py: inputs, outputs and a server that stops.

The stand-in mirrors only the interface the job relies on: MODEL_DIR, HOST and PORT from the environment, a file
written beside the script, ``GET /api/health`` and ``POST /api/generate``.
"""

import hashlib
import importlib.util
import json
import os
import socket
import sys
from pathlib import Path

import pytest
from repo_root import ROOT

from recipe_tooling.qualification.documents import recipe

SLUG = "nemotron-labs-image-30b-a3b-nvfp4-zacksample-pytorch-single"
STAND_IN_SERVER = """
import base64, json, os, sys, time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

(Path(__file__).parent / "out").mkdir()
mode = os.environ["STAND_IN"]
Path(os.environ["STAND_IN_PID"]).write_text(str(os.getpid()))
if mode == "dies":
    sys.exit(3)
if mode == "hangs":
    time.sleep(600)

class Handler(BaseHTTPRequestHandler):
    def _send(self, body):
        body = json.dumps(body).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self._send({"ok": self.path == "/api/health"})

    def do_POST(self):
        asked = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        drawn = 0 if mode == "draws-nothing" else asked["n"] - (mode == "drops-one")
        picture = base64.b64encode(json.dumps(asked).encode()).decode()
        self._send({"images": [picture] * drawn, "errors": ["grid 63 rows"] * (asked["n"] - drawn)})

    def log_message(self, *args):
        pass

HTTPServer((os.environ["HOST"], int(os.environ["PORT"])), Handler).serve_forever()
"""


@pytest.fixture
def run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Run the job on the recipe's own arguments; returns the output directory."""
    document = recipe(SLUG)
    spec = importlib.util.spec_from_file_location(
        "nemotron_image_job",
        ROOT / document.execution.build.context.path / "job.py",
    )
    assert spec is not None
    assert spec.loader is not None
    job = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(job)
    server = tmp_path / "server.py"
    server.write_text(STAND_IN_SERVER)
    inputs, outputs = tmp_path / "inputs", tmp_path / "outputs"
    inputs.mkdir()
    outputs.mkdir()
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    for name, value in {
        "INPUT_ROOT": inputs,
        "SERVER": server,
        "PORT": port,
        "POLL_SECONDS": 0.05,
    }.items():
        monkeypatch.setattr(job, name, value)
    monkeypatch.setenv("STAND_IN_PID", str(tmp_path / "pid"))

    def start(
        mode: str, *, prompt: str = "a red fox", timeout: int = 60, **knobs: object
    ) -> Path:
        payload = prompt.encode()
        manifest = {
            "schema_version": 1,
            "total_bytes": len(payload),
            "files": [
                {
                    "slot": "prompt",
                    "name": "prompt.txt",
                    "media_type": "text/plain",
                    "size_bytes": len(payload),
                    "sha256": hashlib.sha256(payload).hexdigest(),
                }
            ],
        }
        (inputs / "prompt.txt").write_bytes(payload)
        (inputs / "manifest.json").write_text(json.dumps(manifest))
        monkeypatch.setenv("STAND_IN", mode)
        if mode == "hangs":  # it never listens: no test can answer on a privileged port
            monkeypatch.setattr(job, "PORT", 1)
        monkeypatch.setenv("VONK_JOB_TIMEOUT_SECONDS", str(timeout))
        settings = {**document.settings.knobs}
        argv = ["job.py", "--output-dir", str(outputs)]
        for argument in document.runtime.arguments:
            value = argument.value
            if argument.setting:
                value = knobs.get(argument.setting, settings[argument.setting].value)
            argv += [f"--{argument.name}", str(value)]
        monkeypatch.setattr(sys, "argv", argv)
        job.main()
        return outputs

    return start


def _server_is_gone(tmp_path: Path) -> bool:
    try:
        os.kill(int((tmp_path / "pid").read_text()), 0)
    except ProcessLookupError:
        return True
    return False


def test_each_requested_image_is_published_and_the_server_is_stopped(
    run, tmp_path: Path
) -> None:
    outputs = run("draws", size="1184x880", images=3, seed=7)
    assert sorted(p.name for p in outputs.iterdir()) == [
        "image_01.png",
        "image_02.png",
        "image_03.png",
    ]
    assert json.loads((outputs / "image_01.png").read_text()) == {
        "prompt": "a red fox",
        "width": 1184,
        "height": 880,
        "n": 3,
        "seed": 7,
    }
    assert _server_is_gone(tmp_path)


def test_an_image_the_model_did_not_finish_does_not_lose_the_others(run) -> None:
    outputs = run("drops-one", images=4)
    assert len(list(outputs.iterdir())) == 3


@pytest.mark.parametrize(
    ("mode", "timeout"), [("draws-nothing", 60), ("dies", 60), ("hangs", 1)]
)
def test_a_job_without_images_fails_and_leaves_no_server(
    run, tmp_path: Path, mode: str, timeout: int
) -> None:
    with pytest.raises(SystemExit) as failed:
        run(mode, timeout=timeout)
    assert failed.value.code
    assert _server_is_gone(tmp_path)
    assert list((tmp_path / "outputs").iterdir()) == []


def test_a_prompt_the_server_would_cut_is_refused_before_the_model_loads(
    run, tmp_path: Path
) -> None:
    with pytest.raises(SystemExit) as refused:
        run("draws", prompt="x" * 4001)
    assert refused.value.code
    assert not (tmp_path / "pid").exists()

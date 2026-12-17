"""``tensorfold-loopback`` serves a TensorFold engine on loopback behind socat, run here with a fake engine and socat.

The engine gets a free loopback port and the run's endpoint address as ``--allowed-host``; socat listens on the
recipe's ``--host`` and ``--port`` and forwards to it; either process ending ends the other with the first one's
status. A guard requires every TensorFold adapter on a release that refuses an unkeyed open bind to serve on loopback.
"""

import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest
from repo_root import ROOT

from recipe_tooling.refresh_upstream import catalog_view as refresh_catalog_view
from tests.documents import recipe

SUPERVISOR = ROOT / "adapters/_shared/tensorfold-loopback"
SERVE = [
    "serve",
    "/models/target",
    "--host",
    "0.0.0.0",
    "--port",
    "8000",
    "--name",
    "m",
]
# Logs its name and argv as one JSON line, then lives until TERM (logged, exit 0) or for $<NAME>_SECONDS, exiting
# with $<NAME>_EXIT.
FAKE = """import json, os, signal, sys, time
name = os.path.basename(sys.argv[0]).upper().replace("-", "_")
def log(entry):
    with open(os.environ["LOG"], "a") as out:
        out.write(json.dumps(entry) + "\\n")
def stop(*_):
    log({"term": name})
    sys.exit(0)
signal.signal(signal.SIGTERM, stop)
log({"name": name, "argv": sys.argv[1:]})
time.sleep(float(os.environ.get(name + "_SECONDS", "30")))
sys.exit(int(os.environ.get(name + "_EXIT", "0")))
"""


@pytest.fixture
def run(tmp_path: Path):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for name in ("socat", "engine"):
        (bin_dir / name).write_text(f"#!{sys.executable}\n{FAKE}")
        (bin_dir / name).chmod(0o755)
    spec = tmp_path / "runtime.json"
    spec.write_text(
        json.dumps({"runtime": {"placement": {"endpoint_address": "192.0.2.7"}}})
    )
    log = tmp_path / "log"

    def start(**environ: str) -> tuple[subprocess.Popen[str], Path]:
        log.write_text("")
        process = subprocess.Popen(
            [sys.executable, str(SUPERVISOR), str(bin_dir / "engine"), *SERVE],
            env={
                "PATH": f"{bin_dir}:{os.environ['PATH']}",
                "LOG": str(log),
                "VONK_RUNTIME_SPEC": str(spec),
                **environ,
            },
            text=True,
        )
        return process, log

    return start


def entries(log: Path) -> list[dict[str, object]]:
    return [json.loads(line) for line in log.read_text().splitlines()]


def started(log: Path) -> dict[str, list[str]]:
    for _ in range(200):
        argv = {
            entry["name"]: entry["argv"] for entry in entries(log) if "name" in entry
        }
        if len(argv) == 2:
            return argv  # pyright: ignore[reportReturnType]
        time.sleep(0.05)
    raise AssertionError(log.read_text())


def test_the_engine_serves_on_loopback_behind_socat_and_its_exit_ends_both(run) -> None:
    process, log = run(ENGINE_SECONDS="0.5", ENGINE_EXIT="7")
    argv = started(log)
    assert process.wait(timeout=30) == 7
    engine, socat = argv["ENGINE"], argv["SOCAT"]
    inner = engine[engine.index("--port") + 1]
    assert engine == [
        *SERVE[:2],
        "--name",
        "m",
        "--host",
        "127.0.0.1",
        "--port",
        inner,
        "--allowed-host",
        "192.0.2.7",
    ]
    assert inner != "8000"
    assert socat[0].startswith("TCP4-LISTEN:8000,bind=0.0.0.0,")
    assert socat[1].startswith(f"TCP4:127.0.0.1:{inner},")
    assert {"term": "SOCAT"} in entries(log)


def test_a_forwarder_exit_ends_the_engine(run) -> None:
    process, log = run(SOCAT_SECONDS="0.5", SOCAT_EXIT="3")
    started(log)
    assert process.wait(timeout=30) == 3
    assert {"term": "ENGINE"} in entries(log)


def test_a_stop_reaches_both(run) -> None:
    process, log = run()
    started(log)
    process.send_signal(signal.SIGTERM)
    process.wait(timeout=30)
    assert {"term": "ENGINE"} in entries(log)
    assert {"term": "SOCAT"} in entries(log)


def test_a_run_without_an_endpoint_address_is_refused(run, tmp_path: Path) -> None:
    process, log = run(VONK_RUNTIME_SPEC=str(tmp_path / "missing.json"))
    assert process.wait(timeout=30) != 0
    assert not entries(log)


def test_tensorfold_adapters_on_a_loopback_only_release_serve_behind_loopback() -> None:
    covered = set()
    for path in sorted((ROOT / "recipes").glob("*.json")):
        document = recipe(path.stem)
        if document.runtime.engine != "tensorfold":
            continue
        context = ROOT / document.execution.build.context.path
        dockerfile = context / "Dockerfile"
        pin = dockerfile.exists() and re.search(
            r"TF_VERSION=\"?(?:\$\{TF_VERSION:-)?(\d+\.\d+\.\d+)|/TensorFold/releases/download/v(\d+\.\d+\.\d+)/",
            dockerfile.read_text(),
        )
        if pin and refresh_catalog_view.refuses_open_bind(
            "ashhart/TensorFold", pin[1] or pin[2]
        ):
            covered.add(context.name)
            assert refresh_catalog_view.passes_loopback_bind(context), context
    assert {"ashhart-tensorfold-single", "bizuayeu-sage-tensorfold-dual"} <= covered

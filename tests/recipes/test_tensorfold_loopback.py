"""``tensorfold-loopback`` serves a TensorFold engine on a Unix socket behind socat, run here with fakes of both.

The engine gets a fresh socket in ``$TMPDIR/tensorfold-http`` and the run's endpoint address as ``--allowed-host``;
socat listens on the recipe's ``--host`` and ``--port`` and forwards to the socket, with its output discarded (the
fake, like real socat, writes a line for a refused connection, which the start-stall guard would take for progress);
either process ending ends the other with the first one's status. A guard requires every TensorFold adapter on a
release that refuses an unkeyed open bind to serve that way.
"""

import json
import os
import re
import signal
import stat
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
# Logs its name, argv and whether its --unix-socket path exists, then waits until the other fake has logged too (a
# barrier, no fixed sleeps). It then exits with $<NAME>_EXIT if set, else runs until TERM (logged, exit 0) or until its
# parent is gone. The fake socat writes what real socat writes for each probe refused during the load.
FAKE = """import json, os, signal, sys, time
name = os.path.basename(sys.argv[0]).upper()
argv = sys.argv[1:]
def log(entry):
    with open(os.environ["LOG"], "a") as out:
        out.write(json.dumps(entry) + "\\n")
def stop(*_):
    log({"term": name})
    sys.exit(0)
signal.signal(signal.SIGTERM, stop)
parent = os.getppid()
socket = argv[argv.index("--unix-socket") + 1] if "--unix-socket" in argv else None
log({"name": name, "argv": argv, "exists": socket is not None and os.path.lexists(socket)})
if name == "SOCAT":
    print("2026/12/17 12:00:00 socat[7] E connect(5, AF=1 \\"/x/engine.sock\\", 21): Connection refused",
          file=sys.stderr, flush=True)
while sum('"name"' in line for line in open(os.environ["LOG"])) < 2:
    time.sleep(0.01)
if name + "_EXIT" in os.environ:
    sys.exit(int(os.environ[name + "_EXIT"]))
while os.getppid() == parent:
    time.sleep(0.05)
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
                "TMPDIR": str(tmp_path / "tmp"),
                "VONK_RUNTIME_SPEC": str(spec),
                **environ,
            },
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        return process, log

    return start


def entries(log: Path) -> list[dict[str, object]]:
    return [json.loads(line) for line in log.read_text().splitlines()]


def started(log: Path) -> dict[str, dict[str, object]]:
    return {str(entry["name"]): entry for entry in entries(log) if "name" in entry}


def test_the_engine_serves_on_a_socket_behind_a_silent_socat_and_its_exit_ends_both(
    run, tmp_path: Path
) -> None:
    stale = tmp_path / "tmp/tensorfold-http/engine.sock"
    stale.parent.mkdir(parents=True)
    stale.write_text(
        ""
    )  # left by an earlier start: the engine refuses an existing path
    process, log = run(ENGINE_EXIT="7")
    output, _ = process.communicate(timeout=30)
    assert process.returncode == 7
    assert output == ""
    engine, socat = started(log)["ENGINE"], started(log)["SOCAT"]
    path = str(stale)
    assert engine["argv"] == [
        *SERVE[:2],
        "--name",
        "m",
        "--unix-socket",
        path,
        "--allowed-host",
        "192.0.2.7",
    ]
    assert engine["exists"] is False
    assert stat.S_IMODE(stale.parent.stat().st_mode) == 0o700
    assert socat["argv"][0].startswith("TCP4-LISTEN:8000,bind=0.0.0.0,")  # pyright: ignore[reportIndexIssue]
    assert socat["argv"][1] == f"UNIX-CONNECT:{path}"  # pyright: ignore[reportIndexIssue]
    assert {"term": "SOCAT"} in entries(log)


def test_a_forwarder_exit_ends_the_engine_with_one_line(run) -> None:
    process, log = run(SOCAT_EXIT="3")
    output, _ = process.communicate(timeout=30)
    assert process.returncode == 3
    assert len(output.splitlines()) == 1
    assert {"term": "ENGINE"} in entries(log)


def test_a_stop_reaches_both(run) -> None:
    process, log = run()
    deadline = time.monotonic() + 30
    while len(started(log)) < 2 and time.monotonic() < deadline:
        time.sleep(0.01)
    process.send_signal(signal.SIGTERM)
    process.communicate(timeout=30)
    assert {"term": "ENGINE"} in entries(log)
    assert {"term": "SOCAT"} in entries(log)


def test_a_run_without_an_endpoint_address_is_refused(run, tmp_path: Path) -> None:
    process, log = run(VONK_RUNTIME_SPEC=str(tmp_path / "missing.json"))
    process.communicate(timeout=30)
    assert process.returncode != 0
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

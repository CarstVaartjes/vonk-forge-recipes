"""``nosia-serve`` runs dilolabs' nosia-nano on loopback behind a silent socat, run here with fakes of both.

The engine gets the checkpoint mount, a loopback bind, no API key (its key variables unset, not emptied) and the recipe's
session count; socat listens on the recipe's ``--host`` and ``--port`` and forwards to the engine, with its output discarded
(the fake, like real socat, writes a line for a refused connection, which the start-stall guard would take for progress);
either process ending ends the other with the first one's status. The recipe's own arguments are the ones launched.
"""

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest
from repo_root import ROOT

from recipe_tooling.qualification.documents import recipe

LAUNCHER = ROOT / "adapters/mistral/dilolabs-nosia-nano/nosia-serve"
SLUG = "mistral-5-nano-95b-a7b-preview-dilolabs-nosia-single"
ARGS = ["--host", "0.0.0.0", "--port", "8888", "--sessions", "4"]
# Logs its name, argv and the engine's environment, then waits until the other fake has logged too (a barrier, no fixed
# sleeps). It then exits with $<NAME>_EXIT if set, else runs until TERM (logged, exit 0) or until its parent is gone.
FAKE = """import json, os, signal, sys, time
name = os.path.basename(sys.argv[0]).upper().replace("-", "_")
def log(entry):
    with open(os.environ["LOG"], "a") as out:
        out.write(json.dumps(entry) + "\\n")
def stop(*_):
    log({"term": name})
    sys.exit(0)
signal.signal(signal.SIGTERM, stop)
parent = os.getppid()
keys = ("NANO_BIND", "NANO_SESSIONS", "NANO_API_KEY_FILE", "NANO_CLIENT_KEYS_FILE")
log({"name": name, "argv": sys.argv[1:], "env": {k: os.environ.get(k) for k in keys}})
if name == "SOCAT":
    print("2026/12/19 12:00:00 socat[7] E connect(5, AF=2 127.0.0.1:18765, 16): Connection refused",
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
    for name in ("socat", "nosia-nano"):
        (bin_dir / name).write_text(f"#!{sys.executable}\n{FAKE}")
        (bin_dir / name).chmod(0o755)
    log = tmp_path / "log"

    def start(*arguments: str, **environ: str) -> tuple[subprocess.Popen[str], Path]:
        log.write_text("")
        process = subprocess.Popen(
            ["bash", str(LAUNCHER), *(arguments or ARGS)],
            env={
                "PATH": f"{bin_dir}:{os.environ['PATH']}",
                "LOG": str(log),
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


def test_the_engine_serves_on_loopback_without_a_key_behind_a_silent_socat(
    run,
) -> None:
    # A key file the platform or image might set must reach the engine as absent, not empty.
    process, log = run(
        NOSIA_NANO_EXIT="7",
        NANO_API_KEY_FILE="/run/secrets/api-key",
        NANO_CLIENT_KEYS_FILE="/run/secrets/clients",
    )
    output, _ = process.communicate(timeout=30)
    assert process.returncode == 7
    assert output == ""
    engine, socat = started(log)["NOSIA_NANO"], started(log)["SOCAT"]
    assert engine["argv"] == ["/model", "serve", "18765"]
    assert engine["env"] == {
        "NANO_BIND": "127.0.0.1",
        "NANO_SESSIONS": "4",
        "NANO_API_KEY_FILE": None,
        "NANO_CLIENT_KEYS_FILE": None,
    }
    assert socat["argv"] == [
        "TCP4-LISTEN:8888,bind=0.0.0.0,fork,reuseaddr,nodelay",
        "TCP4:127.0.0.1:18765",
    ]
    assert {"term": "SOCAT"} in entries(log)


def test_a_forwarder_exit_ends_the_engine_with_one_line(run) -> None:
    process, log = run(SOCAT_EXIT="3")
    output, _ = process.communicate(timeout=30)
    assert process.returncode == 3
    assert len(output.splitlines()) == 1
    assert {"term": "NOSIA_NANO"} in entries(log)


def test_a_stop_reaches_both(run) -> None:
    process, log = run()
    deadline = time.monotonic() + 30
    while len(started(log)) < 2 and time.monotonic() < deadline:
        time.sleep(0.01)
    process.send_signal(signal.SIGTERM)
    process.communicate(timeout=30)
    assert process.returncode == 0
    assert {"term": "NOSIA_NANO"} in entries(log)
    assert {"term": "SOCAT"} in entries(log)


def test_an_engine_that_lives_on_the_internal_port_moves_aside(run) -> None:
    process, log = run(
        "--host", "::", "--port", "18765", "--sessions", "2", NOSIA_NANO_EXIT="0"
    )
    process.communicate(timeout=30)
    engine, socat = started(log)["NOSIA_NANO"], started(log)["SOCAT"]
    assert engine["argv"] == ["/model", "serve", "18766"]
    assert socat["argv"][0].startswith("TCP6-LISTEN:18765,bind=[::],")  # pyright: ignore[reportIndexIssue]


@pytest.mark.parametrize(
    "arguments",
    [
        ["--host", "0.0.0.0", "--port", "0", "--sessions", "4"],
        ["--host", "0.0.0.0", "--port", "70000", "--sessions", "4"],
        ["--host", "localhost", "--port", "8888", "--sessions", "4"],
        ["--host", "0.0.0.0", "--port", "8888", "--sessions", "many"],
        ["--host", "0.0.0.0", "--port", "8888"],
        [*ARGS, "--sessions", "3"],
        [*ARGS, "--api-key", "x"],
    ],
)
def test_a_launch_the_launcher_cannot_place_is_refused_before_any_process(
    run, arguments: list[str]
) -> None:
    process, log = run(*arguments)
    process.communicate(timeout=30)
    assert process.returncode == 2
    assert not entries(log)


def test_the_recipe_launches_what_the_launcher_takes() -> None:
    document = recipe(SLUG)
    assert document.runtime.entrypoint == ["/opt/vonk/bin/nosia-serve"]
    names = {argument.name for argument in document.runtime.arguments}
    assert names <= {"port", "sessions"}
    sessions = next(a for a in document.runtime.arguments if a.name == "sessions")
    assert sessions.setting == "concurrency"

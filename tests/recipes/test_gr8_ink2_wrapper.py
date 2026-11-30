"""The gr8 Inkling-2 placement wrapper maps the recipe's arguments onto the creator's serve.sh."""

import os
import subprocess

import pytest
from repo_root import ROOT

ADAPTERS = sorted((ROOT / "adapters/inkling").glob("kindlingai-gr8-ink2-*"))
FAKE_SERVE = """#!/bin/bash
env > "$DUMP"
"""
FAKE_SERVE_FRONT = """#!/bin/bash
"$FRONT" --model-dir /m --host h --port 1 --max-model-len "$CAP" --dialect inkling --reasoning-fields both
"$FRONT" --port 2 --max-model-len="$CAP" --allow-thinking-off
"""
FAKE_FRONT = """#!/bin/bash
printf '%s\\n' "$@" >> "$DUMP"
printf -- '--call\\n' >> "$DUMP"
"""


@pytest.fixture(params=ADAPTERS, ids=lambda path: path.name)
def run(request, tmp_path):
    """Each adapter's wrapper with the container's absolute paths moved under tmp_path."""
    adapter = request.param
    script = (adapter / "gr8-serve").read_text()
    (tmp_path / "recipe").mkdir()
    (tmp_path / "recipe/serve.sh").write_text(FAKE_SERVE)
    for old in ("/recipe", "/outputs", "/models", "/opt/vonk", "/opt/gr8"):
        script = script.replace(old, f"{tmp_path}{old}")
    for name, text in (
        ("opt/vonk/bin/gr8-front", (adapter / "gr8-front").read_text()),
        ("opt/gr8/bin/g6front-rs", FAKE_FRONT),
    ):
        target = tmp_path / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text.replace("/opt/gr8", f"{tmp_path}/opt/gr8"))
        target.chmod(0o755)
    wrapper = tmp_path / "gr8-serve"
    wrapper.write_text(script)
    wrapper.chmod(0o755)

    def invoke(*args, env=None):
        full = {
            "PATH": os.environ["PATH"],
            "DUMP": str(tmp_path / "dump"),
            **(env or {}),
        }
        done = subprocess.run(
            [str(wrapper), *args], env=full, capture_output=True, text=True, check=False
        )
        dump = {}
        if (tmp_path / "dump").exists():
            for line in (tmp_path / "dump").read_text().splitlines():
                key, _, value = line.partition("=")
                dump[key] = value
        return done, dump

    return tmp_path, invoke


def test_arguments_become_the_variables_serve_sh_reads(run):
    _, invoke = run
    done, dump = invoke(
        "--host",
        "0.0.0.0",
        "--port=8100",
        "--max-model-len",
        "262144",
        "--sess=4",
    )
    assert done.returncode == 0, done.stderr
    assert (dump["HOST"], dump["PORT"], dump["CAP"], dump["SESSIONS"]) == (
        "0.0.0.0",
        "8100",
        "262144",
        "4",
    )


def test_model_in_place_and_state_under_outputs(run):
    root, invoke = run
    done, dump = invoke("--port", "8100")
    assert done.returncode == 0, done.stderr
    assert dump["MODEL_DIR"] == f"{root}/models/target"
    assert dump["WORK_DIR"] == f"{root}/outputs/cache/gr8/ink2"
    assert dump["TMPDIR"] == f"{root}/outputs/tmp"
    assert (root / "outputs/tmp").is_dir()


def test_unknown_argument_is_refused(run):
    _, invoke = run
    done, dump = invoke("--tp", "2")
    assert done.returncode == 2
    assert dump == {}


def test_the_front_end_gets_no_context_limit_of_its_own(run):
    root, invoke = run
    (root / "recipe/serve.sh").write_text(FAKE_SERVE_FRONT)
    done, _ = invoke("--max-model-len", "147456", "--sess", "8")
    assert done.returncode == 0, done.stderr
    calls = (root / "dump").read_text().split("--call\n")
    assert calls[:2] == [
        "--model-dir\n/m\n--host\nh\n--port\n1\n--dialect\ninkling\n--reasoning-fields\nboth\n",
        "--port\n2\n--allow-thinking-off\n",
    ]

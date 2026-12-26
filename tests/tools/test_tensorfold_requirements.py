"""What a TensorFold version requires of a launcher, however the engine is pinned."""

from __future__ import annotations

import base64
import copy
import hashlib
import json
import os
import stat
import subprocess
from email.message import Message
from pathlib import Path
from typing import Any
from urllib.error import HTTPError

import pytest
from repo_root import ROOT

from recipe_tooling import tensorfold
from recipe_tooling.kit_pins.upstream import GitHub
from recipe_tooling.qualification.documents import recipe_document

RECIPES = {
    1: "deepseek-v4-1-flash-1214-mia-tensorfold-single",
    2: "deepseek-v4-1-flash-1214-mia-tensorfold-dual",
}
ENGINE = "ashhart/TensorFold"
COMMIT = "7" * 40
LOCK = json.dumps(
    {
        "dependencies": {
            "base": {"datasource": "git-ref", "repo": ENGINE, "commit": COMMIT}
        }
    }
)
IN_KIT_LOCK = {"kit-lock.json": LOCK}
IN_DOCKERFILE = {
    "Dockerfile": f"RUN curl https://codeload.github.com/{ENGINE}/tar.gz/{COMMIT}\n"
}
IN_FETCH = {"Dockerfile": f"RUN fetch /engine {ENGINE} {COMMIT}\n"}
OPEN_LAN_PATCH = {"patches/a.patch": f'+ env("{tensorfold.OPEN_LAN}")\n'}


def problems(
    root: Path,
    files: dict[str, str],
    *,
    version: str | None = None,
    nodes: int = 1,
    open_lan: bool = False,
    outage: bool = False,
) -> tuple[list[str], list[str]]:
    """The check's problems and notices for one recipe whose commit pin is at ``version``."""

    def api(path: str) -> Any:
        if outage:
            raise RuntimeError("HTTP 503")
        if "/contents/" not in path:
            return {"sha": COMMIT, "commit": {"committer": {"date": "2026-12-01"}}}
        if version is None:
            raise RuntimeError("HTTP 404") from HTTPError(
                path, 404, "Not Found", Message(), None
            )
        text = f'.{{\n    .version = "{version}",\n}}\n'
        return {
            "encoding": "base64",
            "content": base64.b64encode(text.encode()).decode(),
        }

    context = root / "adapters/tf"
    for name, text in ({"Dockerfile": "FROM base\n"} | files).items():
        (context / name).parent.mkdir(parents=True, exist_ok=True)
        (context / name).write_text(text)
    recipe = copy.deepcopy(recipe_document(RECIPES[nodes]))
    recipe["execution"]["build"]["context"]["path"] = "adapters/tf"
    if open_lan:
        recipe["runtime"]["environment"] = [{"name": tensorfold.OPEN_LAN, "value": "1"}]
    notices: list[str] = []
    found = tensorfold.check(root, {"tf": recipe}, GitHub(api), notices.append)
    return list(found), notices


@pytest.mark.parametrize("pin", [IN_KIT_LOCK, IN_DOCKERFILE, IN_FETCH])
def test_a_commit_pinned_engine_needs_what_its_version_requires(
    tmp_path: Path, pin: dict[str, str]
) -> None:
    assert len(problems(tmp_path / "open", pin, version="1.4.7")[0]) == 1
    assert len(problems(tmp_path / "both", pin, version="1.4.7", nodes=2)[0]) == 2
    assert len(problems(tmp_path / "ranks", pin, version="1.3.8", nodes=2)[0]) == 1
    assert problems(tmp_path / "older", pin, version="1.3.7", nodes=2) == ([], [])
    assert problems(tmp_path / "before-zig", pin, nodes=2) == ([], [])


def test_a_launcher_that_does_what_the_version_requires_passes(tmp_path: Path) -> None:
    keyed = {"serve": 'exec tensorfold-rank-key "$a" "$p" tensorfold-loopback e "$@"\n'}
    assert problems(tmp_path, IN_KIT_LOCK | keyed, version="1.4.7", nodes=2)[0] == []


def test_the_open_lan_variable_counts_only_with_the_patch_that_adds_it(
    tmp_path: Path,
) -> None:
    pin = IN_KIT_LOCK
    assert problems(tmp_path / "stock", pin, version="1.4.7", open_lan=True)[0]
    patched = pin | OPEN_LAN_PATCH
    assert problems(tmp_path / "unset", patched, version="1.4.7")[0]
    assert problems(tmp_path / "set", patched, version="1.4.7", open_lan=True)[0] == []


def test_a_release_pin_is_read_from_the_dockerfile(tmp_path: Path) -> None:
    release = {"Dockerfile": "ARG TF_VERSION=1.4.5\n"}
    assert len(problems(tmp_path, release, nodes=2)[0]) == 2


def test_a_provider_that_does_not_answer_is_a_notice(tmp_path: Path) -> None:
    found, notices = problems(tmp_path, IN_KIT_LOCK, outage=True)
    assert found == []
    assert len(notices) == 1


def test_the_shared_helper_gives_every_rank_the_same_private_key(
    tmp_path: Path,
) -> None:
    key = tmp_path / "tensorfold-rank.key"
    key.write_text("left by an earlier start")
    key.chmod(0o644)
    result = subprocess.run(
        [
            ROOT / "adapters/_shared" / tensorfold.RANK_KEY_HELPER,
            "192.0.2.7",
            "29500",
            "sh",
            "-c",
            'printf "%s|%s" "$TF_RANK_SECRET_FILE" "$1"',
            "engine",
            "an argument",
        ],
        env={**os.environ, "TMPDIR": str(tmp_path)},
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout == f"{key}|an argument"
    assert stat.S_IMODE(key.stat().st_mode) == 0o600
    # The bytes the launchers with their own copy write, so ranks may take it up one by one.
    pairing = b"vonk-forge tensorfold rank key 192.0.2.7:29500"
    assert key.read_text() == hashlib.sha256(pairing).hexdigest()

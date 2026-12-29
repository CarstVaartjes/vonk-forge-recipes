"""An added NGC-image launcher that is not a shell script fails; shell and untouched ones pass."""

from __future__ import annotations

import json
from pathlib import Path

from added_diff import added_diff

from recipe_tooling.checks import ngc_shell_entrypoint as guard
from recipe_tooling.qualification.documents import recipe

CONTEXT = "adapters/x/y"
LAUNCHER = f"{CONTEXT}/launcher"
MODEL = "qwen3-6-35b-a3b-nvfp4-mtp-nvidia-vllm-single"
PYTHON = "#!/usr/bin/env python3\nprint()\n"
SHELL = "#!/bin/sh\nexec python3 -m x\n"


def _root(tmp_path: Path, base: str, launcher: str) -> Path:
    (tmp_path / CONTEXT).mkdir(parents=True)
    (tmp_path / "recipes").mkdir()
    (tmp_path / LAUNCHER).write_text(launcher)
    (tmp_path / CONTEXT / "Dockerfile").write_text(
        f"FROM {base}\nCOPY --chmod=0755 launcher /opt/vonk/bin/run\n"
    )
    payload = recipe(MODEL).model_dump(mode="json", exclude_none=True)
    payload["execution"]["build"].update(
        context={"path": CONTEXT}, dockerfile=f"{CONTEXT}/Dockerfile"
    )
    payload["runtime"]["entrypoint"][0] = "/opt/vonk/bin/run"
    (tmp_path / "recipes" / f"{MODEL}.json").write_text(json.dumps(payload))
    return tmp_path


def test_a_python_launcher_on_an_ngc_image_fails_and_a_shell_one_passes(
    tmp_path: Path,
) -> None:
    ngc = "nvcr.io/nvidia/tensorrt-llm/release@sha256:a"
    bad = _root(tmp_path / "bad", ngc, PYTHON)
    good = _root(tmp_path / "good", ngc, SHELL)
    assert len(guard.check(bad, added_diff({LAUNCHER: PYTHON}))) == 1
    assert guard.check(good, added_diff({LAUNCHER: SHELL})) == []


def test_a_base_image_switch_is_judged_and_untouched_adapters_are_not(
    tmp_path: Path,
) -> None:
    dockerfile = f"{CONTEXT}/Dockerfile"
    ngc = _root(tmp_path / "ngc", "nvcr.io/nvidia/vllm:26.10-py3", PYTHON)
    other = _root(tmp_path / "other", "ghcr.io/x/vllm@sha256:a", PYTHON)
    assert len(guard.check(ngc, added_diff({dockerfile: "FROM x\n"}))) == 1
    installs = added_diff({dockerfile: "\n\n"}, old_lines={dockerfile: 1})
    assert len(guard.check(ngc, installs)) == 1
    assert guard.check(ngc, added_diff({"adapters/z/Dockerfile": "FROM x\n"})) == []
    # An untouched recipe whose shared launcher is not materialized on disk must
    # not be opened when another adapter changes.
    (ngc / LAUNCHER).unlink()
    assert guard.check(ngc, added_diff({"adapters/z/Dockerfile": "FROM x\n"})) == []
    assert guard.check(other, added_diff({LAUNCHER: PYTHON, dockerfile: "x\n"})) == []


def test_an_edit_that_does_not_decide_the_start_is_not_judged(tmp_path: Path) -> None:
    dockerfile = f"{CONTEXT}/Dockerfile"
    root = _root(tmp_path, "nvcr.io/nvidia/vllm:26.10-py3", PYTHON)
    text = (root / dockerfile).read_text() + 'LABEL a="b"\n'
    (root / dockerfile).write_text(text)
    label = added_diff({dockerfile: text}, old_lines={dockerfile: 2})
    body = added_diff({LAUNCHER: PYTHON}, old_lines={LAUNCHER: 1})
    assert guard.check(root, label) == []
    assert guard.check(root, body) == []

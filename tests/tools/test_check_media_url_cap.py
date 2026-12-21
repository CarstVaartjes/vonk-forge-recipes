"""A changed vLLM or TensorRT-LLM image runs its shared cap step, a refresh adds it, and no
added line or changed image's recipe sets a media size knob above the cap."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

from added_diff import added_diff
from repo_root import ROOT

from recipe_tooling.checks import media_url_cap as guard
from recipe_tooling.qualification.documents import recipe
from recipe_tooling.refresh_upstream import apply as refresh_apply

CONTEXT = "adapters/x/y"
DOCKERFILE = f"{CONTEXT}/Dockerfile"
MODEL = "qwen3-6-35b-a3b-nvfp4-mtp-nvidia-vllm-single"  # engine vllm
UNCAPPED = "FROM b@sha256:b\nRUN true\nUSER 10001:10001\nENTRYPOINT []\n"
CAPPED = (
    "FROM a@sha256:a AS build\nRUN make\nFROM b@sha256:b\n"
    "COPY cap-vllm-media.py /tmp/\nRUN python3 /tmp/cap-vllm-media.py \\\n"
    "    && rm /tmp/cap-vllm-media.py\n"
)
(STEP_SOURCE,) = ROOT.glob("adapters/_shared/*-cap-vllm-media.py")
STEP = STEP_SOURCE.relative_to(ROOT).as_posix()


def _root(
    tmp_path: Path, dockerfile: str, *, placed: bool = True, arguments: Any = ()
) -> Path:
    (tmp_path / CONTEXT).mkdir(parents=True)
    (tmp_path / "recipes").mkdir()
    (tmp_path / "adapters/_shared").mkdir()
    shutil.copy2(STEP_SOURCE, tmp_path / STEP)
    (tmp_path / DOCKERFILE).write_text(dockerfile)
    payload = recipe(MODEL).model_dump(mode="json", exclude_none=True)
    payload["execution"]["build"].update(
        context={"path": CONTEXT}, dockerfile=DOCKERFILE
    )
    payload["runtime"]["arguments"] += list(arguments)
    (tmp_path / "recipes" / f"{MODEL}.json").write_text(json.dumps(payload))
    shared = {STEP: [f"{CONTEXT}/cap-vllm-media.py"]} if placed else {}
    (tmp_path / "adapter-sources.json").write_text(
        json.dumps({"mirror": "https://example.test/", "sources": {}, "shared": shared})
    )
    return tmp_path


def test_a_changed_engine_image_needs_its_shared_step_in_the_final_stage(
    tmp_path: Path,
) -> None:
    build_stage_only = (
        CAPPED.replace("FROM a@sha256:a AS build\nRUN make\n", "").replace(
            "FROM b@sha256:b\n", "FROM b@sha256:b AS build\n"
        )
        + "FROM c@sha256:c\n"
    )
    cases = {
        "capped": (CAPPED, True, True),
        "no-step": (UNCAPPED, True, False),
        "build-stage-only": (build_stage_only, True, False),
        "not-shared": (CAPPED, False, False),
    }
    for name, (text, placed, passes) in cases.items():
        root = _root(tmp_path / name, text, placed=placed)
        found = guard.check(root, added_diff({DOCKERFILE: text}))
        assert (found == []) is passes, (name, found)
    untouched = _root(tmp_path / "untouched", UNCAPPED)
    (untouched / CONTEXT / "launcher").write_text("exec x\n")
    assert guard.check(untouched, added_diff({f"{CONTEXT}/launcher": "exec x\n"})) == []


def test_a_refresh_edit_to_an_uncapped_image_comes_out_with_the_step(
    tmp_path: Path,
) -> None:
    root = _root(tmp_path, "FROM a@sha256:a\n", placed=False)
    edited = UNCAPPED.replace("RUN true", "RUN true && echo moved")
    refresh_apply.apply_edits(root, {DOCKERFILE: edited.encode()})
    dockerfile = (root / DOCKERFILE).read_text()
    assert guard.check(root, added_diff({DOCKERFILE: dockerfile})) == []
    assert dockerfile.index("cap-vllm-media.py") < dockerfile.index("USER 10001")
    assert (
        root / CONTEXT / "cap-vllm-media.py"
    ).read_bytes() == STEP_SOURCE.read_bytes()


def test_a_changed_image_fails_on_a_runtime_knob_above_the_cap(tmp_path: Path) -> None:
    for value, passes in ((1024, False), (64, True)):
        knob = [{"name": "media-url-max-file-size-mb", "value": value}]
        root = _root(tmp_path / str(value), CAPPED, arguments=knob)
        found = guard.check(root, added_diff({DOCKERFILE: CAPPED}))
        assert (found == []) is passes, found


def test_an_added_knob_above_the_cap_fails_except_in_the_shared_steps(
    tmp_path: Path,
) -> None:
    root = _root(tmp_path, CAPPED)
    knob = f"recipes/{MODEL}.json"
    launcher = f"{CONTEXT}/launcher"
    files = {
        knob: '{\n  "name": "media-url-max-file-size-mb",\n  "value": 1024\n}\n',
        launcher: "export VLLM_MAX_MEDIA_DOWNLOAD_SIZE_MB=1024\n",
        STEP: 'ENV = "VLLM_MAX_MEDIA_DOWNLOAD_SIZE_MB"\n',
    }
    for name, text in files.items():
        (root / name).write_text(text)
    found = guard.check(root, added_diff(files))
    assert [line.split(":")[0] for line in found] == [launcher, knob]
    allowed = {
        knob: '{\n  "name": "media-url-max-file-size-mb",\n  "value": 256\n}\n',
        launcher: "export VLLM_MAX_MEDIA_DOWNLOAD_SIZE_MB=64 VIDEO_MAX_BYTES=1048576\n",
    }
    for name, text in allowed.items():
        (root / name).write_text(text)
    assert guard.check(root, added_diff(allowed)) == []
    environment = (
        '{\n  "name": "VLLM_MAX_MEDIA_DOWNLOAD_SIZE_MB",\n  "value": "1024"\n}\n'
    )
    (root / knob).write_text(environment)  # the platform refuses it in a recipe
    assert guard.check(root, added_diff({knob: environment})) == []
    raised = '{\n  "name": "media-url-max-file-size-mb",\n  "value": 4096\n}\n'
    (root / knob).write_text(raised)
    assert guard.check(root, added_diff({knob: raised}, old_lines={knob: 2})) != []
    appended = (
        '{\n  "arguments": [\n    {\n      "name": "media-url-max-file-size-mb",\n'
        '      "value": 1024\n    },\n    {\n      "name": "port"\n    }\n  ]\n}\n'
    )
    (root / knob).write_text(appended)  # `}` became `},` after an existing knob
    assert guard.check(root, added_diff({knob: appended}, old_lines={knob: 5})) == []

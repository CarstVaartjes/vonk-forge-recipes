"""An added media-fetching engine image runs its shared cap step; no added line sets a size knob."""

from __future__ import annotations

import json
from pathlib import Path

from added_diff import added_diff

from recipe_tooling.checks import media_url_cap as guard
from recipe_tooling.qualification.documents import recipe

CONTEXT = "adapters/x/y"
DOCKERFILE = f"{CONTEXT}/Dockerfile"
MODEL = "qwen3-6-35b-a3b-nvfp4-mtp-nvidia-vllm-single"  # engine vllm
STEP = "adapters/_shared/0123abcd-cap-vllm-media.py"
CAPPED = (
    "FROM a@sha256:a AS build\nRUN make\nFROM b@sha256:b\n"
    "COPY cap-vllm-media.py /tmp/\nRUN python3 /tmp/cap-vllm-media.py \\\n"
    "    && rm /tmp/cap-vllm-media.py\n"
)


def _root(tmp_path: Path, dockerfile: str, *, placed: bool = True) -> Path:
    (tmp_path / CONTEXT).mkdir(parents=True)
    (tmp_path / "recipes").mkdir()
    (tmp_path / DOCKERFILE).write_text(dockerfile)
    payload = recipe(MODEL).model_dump(mode="json", exclude_none=True)
    payload["execution"]["build"].update(
        context={"path": CONTEXT}, dockerfile=DOCKERFILE
    )
    (tmp_path / "recipes" / f"{MODEL}.json").write_text(json.dumps(payload))
    shared = {STEP: [f"{CONTEXT}/cap-vllm-media.py"]} if placed else {}
    (tmp_path / "adapter-sources.json").write_text(
        json.dumps({"mirror": "https://example.test/", "sources": {}, "shared": shared})
    )
    return tmp_path


def test_an_added_engine_image_needs_its_shared_step_in_the_final_stage(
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
        "no-step": ("FROM b@sha256:b\nRUN true\n", True, False),
        "build-stage-only": (build_stage_only, True, False),
        "not-shared": (CAPPED, False, False),
    }
    for name, (text, placed, passes) in cases.items():
        root = _root(tmp_path / name, text, placed=placed)
        found = guard.check(root, added_diff({DOCKERFILE: text}))
        assert (found == []) is passes, (name, found)
    untouched = _root(tmp_path / "untouched", "FROM b@sha256:b\n")
    (untouched / CONTEXT / "launcher").write_text("exec x\n")
    assert guard.check(untouched, added_diff({f"{CONTEXT}/launcher": "exec x\n"})) == []


def test_an_added_size_knob_fails_except_in_the_shared_steps(tmp_path: Path) -> None:
    root = _root(tmp_path, CAPPED)
    knob = f"recipes/{MODEL}.json"
    launcher = f"{CONTEXT}/launcher"
    files = {
        knob: '{\n  "name": "media-url-max-file-size-mb"\n}\n',
        launcher: "export VLLM_MAX_MEDIA_DOWNLOAD_SIZE_MB=1024\n",
        STEP: 'ENV = "VLLM_MAX_MEDIA_DOWNLOAD_SIZE_MB"\n',
    }
    (root / STEP).parent.mkdir(parents=True)
    for name, text in files.items():
        (root / name).write_text(text)
    found = guard.check(root, added_diff(files))
    assert [line.split(":")[0] for line in found] == [launcher, knob]
    assert guard.check(root, added_diff({STEP: files[STEP]})) == []
    raised = '{\n  "name": "media-url-max-file-size-mb",\n  "value": 4096\n}\n'
    (root / knob).write_text(raised)
    assert guard.check(root, added_diff({knob: raised}, old_lines={knob: 2})) != []
    nested = (
        '{\n  "arguments": [\n    {\n      "name": "media-url-max-file-size-mb"\n'
        '    }\n  ],\n  "engine": "sglang"\n}\n'
    )
    (root / knob).write_text(nested)
    assert guard.check(root, added_diff({knob: nested}, old_lines={knob: 6})) == []
    appended = nested.replace(
        "    }\n  ],", '    },\n    {\n      "name": "port"\n    }\n  ],'
    )
    (root / knob).write_text(appended)
    assert guard.check(root, added_diff({knob: appended}, old_lines={knob: 4})) == []

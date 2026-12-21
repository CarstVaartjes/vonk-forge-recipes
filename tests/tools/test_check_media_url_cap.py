"""A changed vLLM or TensorRT-LLM image runs its shared cap step, and a refresh adds it to
that recipe's own context only."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from added_diff import added_diff
from repo_root import ROOT

from recipe_tooling.checks import media_url_cap as guard
from recipe_tooling.qualification.documents import recipe
from recipe_tooling.refresh_upstream import apply as refresh_apply

MODEL = "qwen3-6-35b-a3b-nvfp4-mtp-nvidia-vllm-single"  # engine vllm
UNCAPPED = "FROM b@sha256:b\nRUN true\nUSER 10001:10001\nENTRYPOINT []\n"
CAPPED = (
    "FROM a@sha256:a AS build\nRUN make\nFROM b@sha256:b\n"
    "COPY cap-vllm-media.py /tmp/\nRUN python3 /tmp/cap-vllm-media.py \\\n"
    "    && rm /tmp/cap-vllm-media.py\n"
)
# ``a`` vendors upstream files, ``b`` only says where its kit declares its pins.
MANIFESTS = {
    "a": {"ours": [], "source": {"repo": "o/r", "commit": "c"}},
    "b": {"kit": {"dependencies": {}}},
}
(STEP,) = ROOT.glob("adapters/_shared/*-cap-vllm-media.py")
SHARED = [*ROOT.glob("adapters/_shared/*-cap-*-media.py")]


def _root(tmp_path: Path, dockerfile: str, *, copy: bytes | None = None) -> Path:
    """A library with two vllm recipes, ``adapters/a`` and ``adapters/b``."""
    (tmp_path / "recipes").mkdir(parents=True)
    (tmp_path / "adapters/_shared").mkdir(parents=True)
    for step in SHARED:
        shutil.copy2(step, tmp_path / "adapters/_shared" / step.name)
    payload = recipe(MODEL).model_dump(mode="json", exclude_none=True)
    for name in ("a", "b"):
        context = f"adapters/{name}"
        (tmp_path / context).mkdir()
        (tmp_path / context / "Dockerfile").write_text(dockerfile)
        (tmp_path / context / "vendored-upstream.json").write_text(
            json.dumps(MANIFESTS[name]) + "\n"
        )
        if copy is not None:
            (tmp_path / context / "cap-vllm-media.py").write_bytes(copy)
        payload["execution"]["build"].update(
            context={"path": context}, dockerfile=f"{context}/Dockerfile"
        )
        (tmp_path / "recipes" / f"{name}.json").write_text(json.dumps(payload))
    return tmp_path


def _tree(root: Path) -> dict[str, bytes]:
    return {
        path.relative_to(root).as_posix(): path.read_bytes()
        for path in root.rglob("*")
        if path.is_file()
    }


def test_a_changed_engine_image_needs_its_shared_step_in_the_final_stage(
    tmp_path: Path,
) -> None:
    build_stage_only = (
        CAPPED.replace("FROM a@sha256:a AS build\nRUN make\n", "").replace(
            "FROM b@sha256:b\n", "FROM b@sha256:b AS build\n"
        )
        + "FROM c@sha256:c\n"
    )
    step = STEP.read_bytes()
    cases = {
        "capped": (CAPPED, step, True),
        "no-step": (UNCAPPED, step, False),
        "build-stage-only": (build_stage_only, step, False),
        "no-copy": (CAPPED, None, False),
        "edited-copy": (CAPPED, step + b"# edited\n", False),
    }
    for name, (text, copy, passes) in cases.items():
        root = _root(tmp_path / name, text, copy=copy)
        found = guard.check(root, added_diff({"adapters/a/Dockerfile": text}))
        assert (found == []) is passes, (name, found)
    untouched = _root(tmp_path / "untouched", UNCAPPED)
    (untouched / "adapters/a/launcher").write_text("exec x\n")
    assert guard.check(untouched, added_diff({"adapters/a/launcher": "exec x\n"})) == []


def test_refreshes_add_the_step_to_their_own_recipe_only(tmp_path: Path) -> None:
    edited = UNCAPPED.replace("RUN true", "RUN true && echo moved").encode()
    touched = []
    for name in ("a", "b"):
        root = _root(tmp_path / name, UNCAPPED)
        before = _tree(root)
        dockerfile = f"adapters/{name}/Dockerfile"
        refresh_apply.apply_edits(root, {dockerfile: edited})
        after = _tree(root)
        changed = {path for path in after if before.get(path) != after[path]}
        listed = name == "a"  # only a vendoring manifest lists the step under ours
        manifest = f"adapters/{name}/vendored-upstream.json"
        assert changed == {dockerfile, f"adapters/{name}/cap-vllm-media.py"} | (
            {manifest} if listed else set()
        )
        assert json.loads(after[manifest]).get("ours") == (
            ["cap-vllm-media.py"] if listed else None
        )
        text = after[dockerfile].decode()
        assert text.index("cap-vllm-media.py") < text.index("USER 10001")
        assert guard.check(root, added_diff({dockerfile: text})) == []
        touched.append(changed)
    assert not touched[0] & touched[1]


def test_a_stale_copy_is_replaced_by_the_one_shared_version(tmp_path: Path) -> None:
    old = STEP.read_bytes() + b"# old\n"
    root = _root(tmp_path, CAPPED, copy=old)
    edited = {"adapters/a/Dockerfile": CAPPED}
    assert guard.check(root, added_diff(edited)) != []
    guard.add_steps(root, set(edited))
    assert (root / "adapters/a/cap-vllm-media.py").read_bytes() == STEP.read_bytes()
    assert guard.check(root, added_diff(edited)) == []
    (root / "adapters/_shared/00000000-cap-vllm-media.py").write_bytes(old)
    assert guard.check(root, added_diff(edited)) != []  # two versions: one must go

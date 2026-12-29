"""The FastH3 QAD v2 job: seed bounds, config rewriting and the CLI contract."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
import types
from pathlib import Path

import pytest
from repo_root import ROOT

from recipe_tooling.qualification import documents
from vonk_forge_contracts.recipe import RecipeJobSettings

SLUG = "fasth3-qad-v2-atakann-pytorch-single"
CONTEXT = ROOT / "adapters/video/atakann-fasth3-fastvideo"


def _safe_dump(value, *, sort_keys=True, **_kwargs):
    return json.dumps(value, sort_keys=sort_keys)


def _load():
    # The producer test environment carries no YAML parser; the job only loads and dumps
    # the kit's config mapping, so JSON is a valid YAML stand-in for this test.
    yaml = types.ModuleType("yaml")
    yaml.__dict__.update(safe_load=json.loads, safe_dump=_safe_dump)
    sys.modules.setdefault("yaml", yaml)
    spec = importlib.util.spec_from_file_location("fasth3_job", CONTEXT / "job.py")
    assert spec
    assert spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


job = _load()


def test_recipe_binds_seed_knob_and_keeps_the_fixed_clip() -> None:
    recipe = documents.recipe(SLUG)
    assert isinstance(recipe.settings, RecipeJobSettings)
    knob = recipe.settings.knobs["seed"]
    assert (knob.minimum, knob.maximum, knob.value, knob.change_effect) == (
        job.MIN_SEED,
        job.MAX_SEED,
        job.DEFAULT_SEED,
        "none",
    )
    frames = recipe.settings.knobs["num-frames"]
    assert (frames.minimum, frames.maximum, frames.value, frames.step) == (
        124,
        243,
        243,
        17,
    )
    arguments = {item.name: item for item in recipe.runtime.arguments}
    assert arguments["seed"].setting == "seed"
    assert arguments["seed"].value is None
    assert (arguments["width"].setting, arguments["width"].value) == (None, 1344)
    assert (arguments["height"].setting, arguments["height"].value) == (None, 768)
    assert arguments["num-frames"].setting == "num-frames"


@pytest.mark.parametrize("seed", [0, 2147483647])
def test_recipe_seed_bounds_are_accepted(seed: int) -> None:
    assert job._seed(seed) == seed


@pytest.mark.parametrize("seed", [-1, 2147483648])
def test_out_of_range_seed_is_refused_before_any_work(
    seed: int, tmp_path, monkeypatch
) -> None:
    monkeypatch.setattr(
        job, "_load_prompt", lambda: pytest.fail("prompt must not be read")
    )
    monkeypatch.setattr(
        job.subprocess, "run", lambda *a, **k: pytest.fail("engine must not run")
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "job.py",
            "--output-mime",
            "video/mp4",
            "--seed",
            str(seed),
            "--output-dir",
            str(tmp_path / "outputs"),
        ],
    )
    with pytest.raises(SystemExit, match="seed"):
        job.main()


def _inputs(root):
    root.mkdir()
    payload = b"A red fox runs through fresh snow."
    (root / "prompt.txt").write_bytes(payload)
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
    (root / "manifest.json").write_text(json.dumps(manifest))
    return root


def test_main_writes_seed_and_frames_into_the_creator_config(
    tmp_path, monkeypatch
) -> None:
    inputs = _inputs(tmp_path / "inputs")
    config = tmp_path / "config.yaml"
    config.write_text(
        json.dumps(
            {
                "generator": {"model_path": "/old/model"},
                "request": {
                    "prompt": "old",
                    "sampling": {},
                    "output": {"output_path": ""},
                },
            }
        )
    )
    monkeypatch.setattr(job, "INPUT_ROOT", inputs)
    monkeypatch.setattr(job, "MODEL_DIR", tmp_path / "model")
    monkeypatch.setattr(job, "CONFIG", config)
    monkeypatch.setattr(job, "ENV", {"FASTVIDEO_STAGE_LOGGING": "1"})
    calls = []

    def run(command, *, check, env, cwd):
        assert check
        written = json.loads(Path(command[3]).read_text())
        out = Path(written["request"]["output"]["output_path"])
        out.mkdir(parents=True, exist_ok=True)
        (out / "clip.mp4").write_bytes(b"mp4")
        calls.append((command, env, cwd, written))

    monkeypatch.setattr(job.subprocess, "run", run)
    output_dir = tmp_path / "outputs"
    argv = [
        "job.py",
        "--output-mime",
        "video/mp4",
        "--seed",
        "42",
        "--num-frames",
        "124",
        "--output-dir",
        str(output_dir),
    ]
    monkeypatch.setattr(sys, "argv", argv)
    job.main()
    assert len(calls) == 1
    command, env, cwd, config_written = calls[0]
    assert command[0:3] == ["fastvideo", "generate", "--config"]
    assert Path(command[3]) == Path(cwd) / "config.yaml"
    assert config_written["generator"]["model_path"] == str(tmp_path / "model")
    assert config_written["request"]["prompt"] == "A red fox runs through fresh snow."
    assert config_written["request"]["sampling"] == {
        "seed": 42,
        "height": 768,
        "width": 1344,
        "num_frames": 124,
    }
    assert env["FASTVIDEO_H3_ADALN_TABLE"] == str(
        tmp_path / "model" / "transformer/adaln_tables.pt"
    )
    assert env["FASTVIDEO_STAGE_LOGGING"] == "1"
    assert (output_dir / "fasth3.mp4").read_bytes() == b"mp4"

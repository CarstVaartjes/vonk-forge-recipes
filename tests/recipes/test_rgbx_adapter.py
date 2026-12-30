"""The RGB-X adapter's job contract: channels, maps, working size, refusals and knobs."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import struct
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from repo_root import ROOT

from recipe_tooling.qualification.definitions_loader import load_definitions
from recipe_tooling.qualification.documents import recipe as read_recipe
from spark_sweep.job_assertions import Output, evaluate

np: Any = importlib.import_module("numpy")
Image: Any = importlib.import_module("PIL.Image")

RUNNER = ROOT / "adapters/image/rgbx-pytorch/run.py"
FIXTURE = ROOT / "qualification/fixtures/tiny.png"
SLUG = "rgbx-rgb-to-x-pytorch-single"
CHANNELS = ("albedo", "normal", "roughness", "metallic", "irradiance")
PROMPTS = {
    "albedo": "Albedo (diffuse basecolor)",
    "normal": "Camera-space Normal",
    "roughness": "Roughness",
    "metallic": "Metallicness",
    "irradiance": "Irradiance (diffuse lighting)",
}


class FakePipeline:
    def __init__(self, mount: Path, calls: list[Any]) -> None:
        self.mount = mount
        self.calls = calls

    def __call__(
        self,
        *,
        prompt: str,
        photo: Any,
        num_inference_steps: int,
        height: int,
        width: int,
        generator: Any,
        required_aovs: list[str],
    ) -> Any:
        self.calls.append(
            {
                "prompt": prompt,
                "channel": required_aovs[0],
                "steps": num_inference_steps,
                "generator": generator,
                "height": height,
                "width": width,
                "mount": self.mount,
            }
        )
        return SimpleNamespace(
            images=[[Image.new("RGB", (width, height), (10, 20, 30))]]
        )


def _load() -> Any:
    spec = importlib.util.spec_from_file_location("rgbx_run", RUNNER)
    assert spec
    assert spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def adapter(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    module = _load()
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    (tmp_path / "model").mkdir()
    module.calls = []
    module.prepared = []
    monkeypatch.setattr(module, "_INPUT_ROOT", inputs)
    monkeypatch.setattr(module, "_generator", lambda seed: seed)
    monkeypatch.setattr(
        module,
        "_prepare_photo",
        lambda image, size: _prepared(module, image, size),
    )
    monkeypatch.setenv("VONK_JOB_TIMEOUT_SECONDS", "600")
    return module


def _prepared(module: Any, image: Any, size: tuple[int, int]) -> Any:
    module.prepared.append((image.mode, image.size, size))
    return SimpleNamespace(shape=(3, size[0], size[1]))


def _use_fake(adapter: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        adapter,
        "_load_pipeline",
        lambda mount: FakePipeline(mount, adapter.calls),
    )


def _stage(root: Path, name: str, payload: bytes, slot: str = "image") -> None:
    (root / name).write_bytes(payload)
    media_type = "image/png" if name.endswith(".png") else "image/jpeg"
    manifest = {
        "schema_version": 1,
        "total_bytes": len(payload),
        "files": [
            {
                "slot": slot,
                "name": name,
                "media_type": media_type,
                "size_bytes": len(payload),
                "sha256": hashlib.sha256(payload).hexdigest(),
            }
        ],
    }
    (root / "manifest.json").write_text(json.dumps(manifest))


def _run(
    module: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    channel: str = "all",
    seed: int = 7,
    steps: int = 50,
) -> Path:
    outputs = tmp_path / "outputs"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run.py",
            "--output-mime",
            "image/png",
            "--model",
            str(tmp_path / "model"),
            "--channel",
            channel,
            "--seed",
            str(seed),
            "--steps",
            str(steps),
            "--output-dir",
            str(outputs),
        ],
    )
    module.main()
    return outputs


def _header(path: Path) -> tuple[int, int, int, int]:
    return struct.unpack(">IIBB", path.read_bytes()[16:26])


def test_all_channels_write_five_maps_and_satisfy_the_qualification(
    adapter: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _use_fake(adapter, monkeypatch)
    _stage(adapter._INPUT_ROOT, "tiny.png", FIXTURE.read_bytes())
    outputs = _run(adapter, tmp_path, monkeypatch)
    names = [f"{channel}.png" for channel in CHANNELS]
    assert sorted(path.name for path in outputs.iterdir()) == sorted([*names, "tmp"])
    assert list((outputs / "tmp").iterdir()) == []
    for name in names:
        assert _header(outputs / name) == (64, 64, 8, 2)
    assert [call["channel"] for call in adapter.calls] == list(CHANNELS)
    assert [call["prompt"] for call in adapter.calls] == [
        PROMPTS[channel] for channel in CHANNELS
    ]
    definition = load_definitions(ROOT / "qualification")["recipes"][
        f"vonk-forge/{SLUG}"
    ]
    written = [
        Output(name, "image/png", (outputs / name).read_bytes())
        for name in sorted(names)
    ]
    assert evaluate(definition["assertions"], written) == {}


def test_one_channel_writes_only_its_map(
    adapter: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _use_fake(adapter, monkeypatch)
    _stage(adapter._INPUT_ROOT, "tiny.png", FIXTURE.read_bytes())
    outputs = _run(adapter, tmp_path, monkeypatch, channel="roughness")
    assert sorted(path.name for path in outputs.iterdir()) == ["roughness.png", "tmp"]
    assert [call["channel"] for call in adapter.calls] == ["roughness"]
    assert adapter.calls[0]["prompt"] == "Roughness"


def test_the_seed_and_steps_reach_every_channel_pass(
    adapter: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _use_fake(adapter, monkeypatch)
    _stage(adapter._INPUT_ROOT, "tiny.png", FIXTURE.read_bytes())
    _run(adapter, tmp_path, monkeypatch, seed=1234, steps=7)
    assert [call["generator"] for call in adapter.calls] == [1234] * len(CHANNELS)
    assert [call["steps"] for call in adapter.calls] == [7] * len(CHANNELS)


def test_the_working_size_follows_the_creator_and_never_rounds_to_zero(
    adapter: Any,
) -> None:
    assert adapter._working_size(64, 64) == (1000, 1000)
    assert adapter._working_size(4000, 3000) == (744, 1000)
    assert adapter._working_size(3000, 4000) == (1000, 744)
    assert adapter._working_size(4096, 1) == (8, 1000)


def test_the_photo_is_prepared_at_the_working_size_and_alpha_is_dropped(
    adapter: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _use_fake(adapter, monkeypatch)
    source = Image.new("RGBA", (3000, 4000), (200, 100, 50, 0))
    path = tmp_path / "alpha.png"
    source.save(path)
    _stage(adapter._INPUT_ROOT, "alpha.png", path.read_bytes())
    outputs = _run(adapter, tmp_path, monkeypatch, channel="albedo")
    assert adapter.prepared == [("RGB", (3000, 4000), (1000, 744))]
    assert adapter.calls[0]["height"] == 1000
    assert adapter.calls[0]["width"] == 744
    assert _header(outputs / "albedo.png") == (3000, 4000, 8, 2)


def _refuse_pipeline(mount: Path) -> Any:
    raise AssertionError("no pipeline may load for a refused job")


def test_bad_knobs_and_a_missing_model_are_refused_before_any_work(
    adapter: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(adapter, "_load_pipeline", _refuse_pipeline)
    _stage(adapter._INPUT_ROOT, "tiny.png", FIXTURE.read_bytes())
    with pytest.raises(SystemExit):
        _run(adapter, tmp_path, monkeypatch, channel="everything")
    with pytest.raises(SystemExit, match="seed must be"):
        _run(adapter, tmp_path, monkeypatch, seed=2**31)
    with pytest.raises(SystemExit, match="steps must be"):
        _run(adapter, tmp_path, monkeypatch, steps=0)
    with pytest.raises(SystemExit, match="steps must be"):
        _run(adapter, tmp_path, monkeypatch, steps=101)
    assert not (tmp_path / "outputs").exists()
    (tmp_path / "model").rmdir()
    with pytest.raises(SystemExit, match="pinned Model is missing"):
        _run(adapter, tmp_path, monkeypatch)
    assert not (tmp_path / "outputs").exists()


def test_undeclared_input_and_oversize_image_are_refused_before_any_pipeline(
    adapter: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(adapter, "_load_pipeline", _refuse_pipeline)
    _stage(adapter._INPUT_ROOT, "tiny.png", FIXTURE.read_bytes())
    (adapter._INPUT_ROOT / "extra.txt").write_text("not declared")
    with pytest.raises(SystemExit, match="do not match the manifest"):
        _run(adapter, tmp_path, monkeypatch)
    (adapter._INPUT_ROOT / "extra.txt").unlink()
    wide = tmp_path / "wide.png"
    Image.new("RGB", (4097, 8)).save(wide)
    _stage(adapter._INPUT_ROOT, "wide.png", wide.read_bytes())
    (adapter._INPUT_ROOT / "tiny.png").unlink()
    with pytest.raises(SystemExit, match="limit is 4096x4096"):
        _run(adapter, tmp_path, monkeypatch)
    assert not (tmp_path / "outputs").exists()


def test_the_recipe_exposes_the_channels_seed_and_steps_its_adapter_reads(
    adapter: Any,
) -> None:
    definition = read_recipe(SLUG)
    settings = definition.settings
    assert settings.kind == "job"
    knobs = settings.knobs
    assert knobs["channel"].value == "all"
    assert knobs["channel"].allowed_values == ["all", *CHANNELS]
    assert knobs["steps"].value == 50
    assert (knobs["steps"].minimum, knobs["steps"].maximum) == (1, 100)
    arguments = {
        item.setting: item.name
        for item in definition.runtime.arguments
        if item.setting is not None
    }
    for name in ("channel", "seed", "steps"):
        assert arguments[name] == name
    qualification = load_definitions(ROOT / "qualification")["recipes"][
        f"vonk-forge/{SLUG}"
    ]
    assert set(qualification["parameters"]) <= set(knobs)
    assert qualification["parameters"]["channel"] in knobs["channel"].allowed_values

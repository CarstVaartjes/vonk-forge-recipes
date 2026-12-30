"""The MatFuse adapter's job contract: inputs, four maps, knobs, tiling and refusals."""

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

Image: Any = importlib.import_module("PIL.Image")

RUNNER = ROOT / "adapters/image/matfuse-pytorch/run.py"
PROMPT_FIXTURE = ROOT / "qualification/fixtures/prompt.txt"
IMAGE_FIXTURE = ROOT / "qualification/fixtures/tiny.png"
SLUG = "matfuse-pytorch-single"
MAPS = ("diffuse", "normal", "roughness", "specular")


class FakePipeline:
    def __init__(
        self, model_mount: Path, clip_mount: Path, seamless: str, calls: list[Any]
    ) -> None:
        self.model_mount = model_mount
        self.clip_mount = clip_mount
        self.seamless = seamless
        self.calls = calls

    def __call__(
        self,
        *,
        text: str | None,
        image: Any,
        sketch: Any,
        height: int,
        width: int,
        num_inference_steps: int,
        guidance_scale: float,
        generator: Any,
    ) -> dict[str, list[Any]]:
        self.calls.append(
            {
                "text": text,
                "image_size": image.size if image is not None else None,
                "image_mode": image.mode if image is not None else None,
                "sketch_size": sketch.size if sketch is not None else None,
                "sketch_mode": sketch.mode if sketch is not None else None,
                "height": height,
                "width": width,
                "steps": num_inference_steps,
                "guidance_scale": guidance_scale,
                "generator": generator,
                "seamless": self.seamless,
                "model_mount": self.model_mount,
                "clip_mount": self.clip_mount,
            }
        )
        return {
            name: [Image.new("RGB", (width, height), (20, 40, 60))] for name in MAPS
        }


def _load() -> Any:
    spec = importlib.util.spec_from_file_location("matfuse_run", RUNNER)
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
    (tmp_path / "clip").mkdir()
    module.calls = []
    monkeypatch.setattr(module, "_INPUT_ROOT", inputs)
    monkeypatch.setattr(module, "_generator", lambda seed: seed)
    monkeypatch.setenv("VONK_JOB_TIMEOUT_SECONDS", "600")
    return module


def _use_fake(adapter: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        adapter,
        "_load_pipeline",
        lambda model_mount, clip_mount, seamless: FakePipeline(
            model_mount, clip_mount, seamless, adapter.calls
        ),
    )


def _stage(root: Path, entries: list[tuple[str, str, bytes, str]]) -> None:
    files = []
    total = 0
    for slot, name, payload, media_type in entries:
        (root / name).write_bytes(payload)
        total += len(payload)
        files.append(
            {
                "slot": slot,
                "name": name,
                "media_type": media_type,
                "size_bytes": len(payload),
                "sha256": hashlib.sha256(payload).hexdigest(),
            }
        )
    manifest = {"schema_version": 1, "total_bytes": total, "files": files}
    (root / "manifest.json").write_text(json.dumps(manifest))


def _run(
    module: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    seed: int = 42,
    steps: int = 50,
    guidance_scale: float = 4.0,
    resolution: int = 256,
    seamless: str = "on",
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
            "--clip-model",
            str(tmp_path / "clip"),
            "--seed",
            str(seed),
            "--steps",
            str(steps),
            "--guidance-scale",
            str(guidance_scale),
            "--resolution",
            str(resolution),
            "--seamless",
            seamless,
            "--output-dir",
            str(outputs),
        ],
    )
    module.main()
    return outputs


def _header(path: Path) -> tuple[int, int, int, int]:
    return struct.unpack(">IIBB", path.read_bytes()[16:26])


def test_prompt_only_writes_four_maps_and_satisfies_qualification(
    adapter: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _use_fake(adapter, monkeypatch)
    prompt_bytes = PROMPT_FIXTURE.read_bytes()
    _stage(adapter._INPUT_ROOT, [("prompt", "prompt.txt", prompt_bytes, "text/plain")])
    outputs = _run(adapter, tmp_path, monkeypatch, steps=2)
    names = [f"{name}.png" for name in MAPS]
    assert sorted(path.name for path in outputs.iterdir()) == sorted([*names, "tmp"])
    assert list((outputs / "tmp").iterdir()) == []
    for name in names:
        assert _header(outputs / name) == (256, 256, 8, 2)
    assert adapter.calls[0]["text"] == prompt_bytes.decode("utf-8").strip()
    assert adapter.calls[0]["image_size"] is None
    assert adapter.calls[0]["sketch_size"] is None
    assert adapter.calls[0]["seamless"] == "on"
    definition = load_definitions(ROOT / "qualification")["recipes"][
        f"vonk-forge/{SLUG}"
    ]
    written = [
        Output(name, "image/png", (outputs / name).read_bytes())
        for name in sorted(names)
    ]
    assert evaluate(definition["assertions"], written) == {}


def test_reference_image_is_resized_to_resolution_and_sketch_is_grayscale(
    adapter: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _use_fake(adapter, monkeypatch)
    ref_path = tmp_path / "ref.png"
    Image.new("RGBA", (800, 600), (120, 80, 40, 255)).save(ref_path)
    sketch_bytes = IMAGE_FIXTURE.read_bytes()
    _stage(
        adapter._INPUT_ROOT,
        [
            ("image", "ref.png", ref_path.read_bytes(), "image/png"),
            ("sketch", "sketch.png", sketch_bytes, "image/png"),
        ],
    )
    outputs = _run(
        adapter,
        tmp_path,
        monkeypatch,
        seed=99,
        steps=12,
        guidance_scale=6.5,
        resolution=512,
        seamless="off",
    )
    call = adapter.calls[0]
    assert call["text"] is None
    assert call["image_size"] == (512, 512)
    assert call["image_mode"] == "RGB"
    assert call["sketch_size"] == (64, 64)
    assert call["sketch_mode"] == "L"
    assert call["width"] == 512
    assert call["height"] == 512
    assert call["generator"] == 99
    assert call["steps"] == 12
    assert call["guidance_scale"] == 6.5
    assert call["seamless"] == "off"
    assert _header(outputs / "diffuse.png") == (512, 512, 8, 2)


def test_enable_circular_padding_only_updates_nonzero_conv2d(
    adapter: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    class FakeConv2d:
        def __init__(self, padding: tuple[int, int]) -> None:
            self.padding = padding
            self.padding_mode = "zeros"

    class FakeNN:
        Conv2d = FakeConv2d

    class FakeTorch:
        nn = FakeNN

    monkeypatch.setitem(sys.modules, "torch", FakeTorch())
    monkeypatch.setitem(sys.modules, "torch.nn", FakeNN())

    padded = FakeConv2d((1, 1))
    unpadded = FakeConv2d((0, 0))
    model = SimpleNamespace(modules=lambda: [padded, unpadded])
    adapter._enable_circular_padding(model)
    assert padded.padding_mode == "circular"
    assert unpadded.padding_mode == "zeros"


def _refuse_pipeline(model_mount: Path, clip_mount: Path, seamless: str) -> Any:
    raise AssertionError("no pipeline may load for a refused job")


def test_bad_inputs_and_knobs_are_refused_before_loading_pipeline(
    adapter: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(adapter, "_load_pipeline", _refuse_pipeline)
    _stage(adapter._INPUT_ROOT, [])
    with pytest.raises(SystemExit, match="at least one input"):
        _run(adapter, tmp_path, monkeypatch)

    _stage(adapter._INPUT_ROOT, [("prompt", "prompt.txt", b"   \n", "text/plain")])
    with pytest.raises(SystemExit, match="must not be empty"):
        _run(adapter, tmp_path, monkeypatch)

    _stage(
        adapter._INPUT_ROOT,
        [("prompt", "prompt.txt", b"wet dark forest asphalt", "text/plain")],
    )
    with pytest.raises(SystemExit, match="seed must be"):
        _run(adapter, tmp_path, monkeypatch, seed=2**31)
    with pytest.raises(SystemExit, match="steps must be"):
        _run(adapter, tmp_path, monkeypatch, steps=0)
    with pytest.raises(SystemExit, match="guidance-scale must be"):
        _run(adapter, tmp_path, monkeypatch, guidance_scale=0.5)
    with pytest.raises(SystemExit):
        _run(adapter, tmp_path, monkeypatch, resolution=384)
    with pytest.raises(SystemExit):
        _run(adapter, tmp_path, monkeypatch, seamless="maybe")

    (adapter._INPUT_ROOT / "extra.txt").write_text("undeclared")
    with pytest.raises(SystemExit, match="do not match the manifest"):
        _run(adapter, tmp_path, monkeypatch)
    (adapter._INPUT_ROOT / "extra.txt").unlink()

    (tmp_path / "clip").rmdir()
    with pytest.raises(SystemExit, match="pinned CLIP Model is missing"):
        _run(adapter, tmp_path, monkeypatch)
    assert not (tmp_path / "outputs").exists()


def test_oversize_reference_image_is_refused(
    adapter: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(adapter, "_load_pipeline", _refuse_pipeline)
    wide = tmp_path / "wide.png"
    Image.new("RGB", (4097, 8)).save(wide)
    _stage(adapter._INPUT_ROOT, [("image", "wide.png", wide.read_bytes(), "image/png")])
    with pytest.raises(SystemExit, match="limit is 4096x4096"):
        _run(adapter, tmp_path, monkeypatch)
    assert not (tmp_path / "outputs").exists()


def test_the_recipe_exposes_the_knobs_and_models_its_adapter_reads() -> None:
    definition = read_recipe(SLUG)
    settings = definition.settings
    assert settings.kind == "job"
    knobs = settings.knobs
    assert knobs["resolution"].value == 256
    assert knobs["resolution"].allowed_values == [256, 512, 1024]
    assert knobs["seamless"].value == "on"
    assert knobs["seamless"].allowed_values == ["on", "off"]
    assert knobs["steps"].value == 50
    assert (knobs["steps"].minimum, knobs["steps"].maximum) == (1, 200)
    assert knobs["guidance-scale"].value == 4.0
    assert (knobs["guidance-scale"].minimum, knobs["guidance-scale"].maximum) == (
        1.0,
        20.0,
    )
    arguments = {
        item.setting: item.name
        for item in definition.runtime.arguments
        if item.setting is not None
    }
    for name in ("seed", "steps", "guidance-scale", "resolution", "seamless"):
        assert arguments[name] == name
    qualification = load_definitions(ROOT / "qualification")["recipes"][
        f"vonk-forge/{SLUG}"
    ]
    assert set(qualification["parameters"]) <= set(knobs)
    assert (
        qualification["parameters"]["resolution"] in knobs["resolution"].allowed_values
    )
    assert qualification["parameters"]["seamless"] in knobs["seamless"].allowed_values

"""The SuperMat adapter's job contract: RGBA compositing, PBR maps, refusals and knobs."""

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

RUNNER = ROOT / "adapters/image/supermat-pytorch/run.py"
FIXTURE = ROOT / "qualification/fixtures/tiny.png"
SLUG = "supermat-pytorch-single"
OUTPUTS = ("albedo.png", "roughness.png", "metallic.png")


class FakeTensor:
    """Minimal tensor stub supporting the methods ``run.py`` calls."""

    def __init__(self, array: Any) -> None:
        self._array = np.asarray(array, dtype=np.float32)

    @property
    def ndim(self) -> int:
        return int(self._array.ndim)

    def detach(self) -> FakeTensor:
        return self

    def float(self) -> FakeTensor:
        return self

    def cpu(self) -> FakeTensor:
        return self

    def clamp(self, lo: float, hi: float) -> FakeTensor:
        return FakeTensor(np.clip(self._array, lo, hi))

    def permute(self, *axes: int) -> FakeTensor:
        return FakeTensor(np.transpose(self._array, axes))

    def squeeze(self, axis: int) -> FakeTensor:
        return FakeTensor(np.squeeze(self._array, axis=axis))

    def unsqueeze(self, axis: int) -> FakeTensor:
        return FakeTensor(np.expand_dims(self._array, axis=axis))

    def repeat(self, *repeats: int) -> FakeTensor:
        return FakeTensor(np.tile(self._array, repeats))

    def __getitem__(self, index: Any) -> FakeTensor:
        return FakeTensor(self._array[index])

    def to(self, _device: str) -> FakeTensor:
        return self

    def numpy(self) -> Any:
        return self._array


class FakeNoGrad:
    def __enter__(self) -> None:
        return None

    def __exit__(self, *args: object) -> None:
        return None


class FakeGenerator:
    def __init__(self, device: str) -> None:
        self.device = device
        self.seed: int | None = None

    def manual_seed(self, seed: int) -> FakeGenerator:
        self.seed = seed
        return self


class FakePipeline:
    def __init__(self, calls: list[dict[str, Any]]) -> None:
        self.calls = calls

    def __call__(
        self,
        *,
        prompt: str,
        num_inference_steps: int,
        source_image: FakeTensor,
        output_type: str,
        generator: Any,
    ) -> list[FakeTensor]:
        self.calls.append(
            {
                "prompt": prompt,
                "steps": num_inference_steps,
                "source_shape": source_image._array.shape,
                "output_type": output_type,
                "generator": generator,
            }
        )
        size = source_image._array.shape[-1]
        albedo = np.full((1, 3, size, size), 0.25, dtype=np.float32)
        orm = np.zeros((1, 3, size, size), dtype=np.float32)
        orm[:, 1, :, :] = 0.6  # roughness -> G
        orm[:, 2, :, :] = 0.8  # metallic -> B
        return [FakeTensor(albedo), FakeTensor(orm)]


@pytest.fixture
def adapter(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    spec = importlib.util.spec_from_file_location("supermat_run_test", RUNNER)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    fake_protocol = SimpleNamespace(
        job_inputs=SimpleNamespace(RecipeJobInputManifest=_Manifest)
    )
    monkeypatch.setitem(sys.modules, "vonk_agent_protocol", fake_protocol)
    monkeypatch.setitem(
        sys.modules, "vonk_agent_protocol.job_inputs", fake_protocol.job_inputs
    )
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "_INPUT_ROOT", tmp_path / "inputs")
    return module


class _Manifest:
    def __init__(self, files: list[SimpleNamespace]) -> None:
        self.files = files

    @classmethod
    def model_validate_json(cls, data: bytes) -> _Manifest:
        parsed = json.loads(data)
        return cls([SimpleNamespace(**item) for item in parsed["files"]])


def _stage(inputs: Path, name: str, data: bytes, media_type: str = "image/png") -> None:
    inputs.mkdir(parents=True, exist_ok=True)
    (inputs / name).write_bytes(data)
    manifest = {
        "files": [
            {
                "slot": "image",
                "name": name,
                "media_type": media_type,
                "size_bytes": len(data),
                "sha256": hashlib.sha256(data).hexdigest(),
            }
        ]
    }
    (inputs / "manifest.json").write_text(json.dumps(manifest))


def _fake_torch() -> SimpleNamespace:
    return SimpleNamespace(
        manual_seed=lambda _s: None,
        from_numpy=FakeTensor,
        Generator=FakeGenerator,
        no_grad=FakeNoGrad,
    )


def _run(
    adapter: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    resolution: int = 512,
    seed: int = 0,
) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = []
    model_dir = tmp_path / "model"
    base_dir = tmp_path / "sd2-1"
    model_dir.mkdir(exist_ok=True)
    base_dir.mkdir(exist_ok=True)
    output_dir = tmp_path / "outputs"
    monkeypatch.setenv("VONK_JOB_TIMEOUT_SECONDS", "60")
    monkeypatch.setitem(sys.modules, "torch", _fake_torch())
    monkeypatch.setattr(adapter, "_load_pipeline", lambda _m, _b: FakePipeline(calls))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run.py",
            "--output-mime",
            "image/png",
            "--model",
            str(model_dir),
            "--base-model",
            str(base_dir),
            "--resolution",
            str(resolution),
            "--seed",
            str(seed),
            "--output-dir",
            str(output_dir),
        ],
    )
    adapter.main()
    return calls


def test_composite_rgba_blends_over_mid_gray(adapter: Any) -> None:
    rgba = np.zeros((4, 4, 4), dtype=np.uint8)
    rgba[:2, :, :] = [255, 0, 0, 255]  # opaque red top
    rgba[2:, :, :] = [0, 255, 0, 0]  # transparent bottom
    out = adapter._composite_rgba(Image.fromarray(rgba, mode="RGBA"), 4)
    assert out.shape == (4, 4, 3)
    assert np.allclose(out[0, 0], [1.0, 0.0, 0.0], atol=1e-3)
    assert np.allclose(out[3, 0], [0.5, 0.5, 0.5], atol=1e-3)


def test_single_step_emits_albedo_roughness_metallic_matching_contract(
    adapter: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _stage(adapter._INPUT_ROOT, "tiny.png", FIXTURE.read_bytes())
    calls = _run(adapter, tmp_path, monkeypatch, resolution=512, seed=7)
    assert len(calls) == 1
    assert calls[0]["prompt"] == ""
    assert calls[0]["steps"] == 1
    assert calls[0]["source_shape"] == (1, 3, 512, 512)
    assert calls[0]["generator"].seed == 7

    output_dir = tmp_path / "outputs"
    files = {p.name: p for p in output_dir.iterdir() if p.is_file()}
    assert set(files) == set(OUTPUTS)
    for name, path in files.items():
        data = path.read_bytes()
        width, height, bit_depth, color_type = struct.unpack(">IIBB", data[16:26])
        assert (width, height, bit_depth, color_type) == (64, 64, 8, 2), name

    albedo = np.asarray(Image.open(output_dir / "albedo.png"))
    roughness = np.asarray(Image.open(output_dir / "roughness.png"))
    metallic = np.asarray(Image.open(output_dir / "metallic.png"))
    assert int(albedo[0, 0, 0]) == round(0.25 * 255)
    assert int(roughness[0, 0, 0]) == round(0.6 * 255)
    assert int(metallic[0, 0, 0]) == round(0.8 * 255)

    qualification = load_definitions(ROOT / "qualification")["recipes"][
        f"vonk-forge/{SLUG}"
    ]
    outputs = [
        Output(name, "image/png", files[name].read_bytes()) for name in sorted(files)
    ]
    assert evaluate(qualification["assertions"], outputs) == {}


def test_refuses_bad_resolution_and_oversized_image(
    adapter: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _stage(adapter._INPUT_ROOT, "tiny.png", FIXTURE.read_bytes())
    with pytest.raises(SystemExit, match="multiple of 8"):
        _run(adapter, tmp_path, monkeypatch, resolution=510)
    with pytest.raises(SystemExit, match="multiple of 8"):
        _run(adapter, tmp_path, monkeypatch, resolution=128)

    wide = tmp_path / "wide.png"
    Image.new("RGB", (4097, 8)).save(wide, format="PNG")
    _stage(adapter._INPUT_ROOT, "wide.png", wide.read_bytes())
    (adapter._INPUT_ROOT / "tiny.png").unlink()
    with pytest.raises(SystemExit, match="limit is 4096x4096"):
        _run(adapter, tmp_path, monkeypatch)
    assert not (tmp_path / "outputs").exists()


def test_load_pipeline_uses_weights_only_safe_load() -> None:
    source = RUNNER.read_text()
    assert "weights_only=True" in source


def test_the_recipe_exposes_resolution_and_seed_knobs() -> None:
    definition = read_recipe(SLUG)
    settings = definition.settings
    assert settings.kind == "job"
    knobs = settings.knobs
    assert knobs["resolution"].value == 512
    assert (knobs["resolution"].minimum, knobs["resolution"].maximum) == (256, 1024)
    assert knobs["seed"].value == 0
    arguments = {
        item.setting: item.name
        for item in definition.runtime.arguments
        if item.setting is not None
    }
    for name in ("resolution", "seed"):
        assert arguments[name] == name
    qualification = load_definitions(ROOT / "qualification")["recipes"][
        f"vonk-forge/{SLUG}"
    ]
    assert set(qualification["parameters"]) <= set(knobs)

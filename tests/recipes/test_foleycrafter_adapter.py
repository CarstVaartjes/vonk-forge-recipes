"""FoleyCrafter adapter behaviour that needs no GPU, weights or the creator's code."""

from __future__ import annotations

import codecs
import hashlib
import importlib.util
import io
import json
import sys
import types
import wave
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Self

import numpy as np
import pytest
from repo_root import ROOT

from recipe_tooling.qualification import documents
from spark_sweep.definitions import Definitions
from spark_sweep.job_assertions import Output, evaluate
from vonk_forge_contracts.recipe import RecipeJobInterface, RecipeJobSettings

ADAPTER = ROOT / "adapters/audio/foleycrafter-pytorch"
SLUG = "foleycrafter-pytorch-single"


def _load(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec
    assert spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


run = _load("foleycrafter_run", ADAPTER / "run.py")
prepare = _load("foleycrafter_prepare", ADAPTER / "prepare_upstream.py")


def _write_manifest(root: Path, files: list[dict[str, Any]]) -> None:
    (root / "manifest.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "total_bytes": sum(item["size_bytes"] for item in files),
                "files": sorted(files, key=lambda item: item["name"]),
            }
        ),
        encoding="utf-8",
    )


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _wav_bytes(channels: int = 1, rate: int = 16000, frames: int = 16000) -> bytes:
    stream = io.BytesIO()
    with wave.open(stream, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(np.zeros((frames, channels), dtype="<i2").tobytes())
    return stream.getvalue()


def test_recipe_matches_adapter_arguments_and_mounts() -> None:
    recipe = documents.recipe(SLUG)
    assert isinstance(recipe.settings, RecipeJobSettings)
    assert set(recipe.settings.knobs) == {
        "seed",
        "steps",
        "guidance-scale",
        "temporal-scale",
        "semantic-scale",
    }
    interface = recipe.interfaces[0]
    assert isinstance(interface, RecipeJobInterface)
    assert interface.input is not None
    assert interface.input.slots is not None
    assert {slot.id for slot in interface.input.slots} == {
        "video",
        "prompt",
        "negative-prompt",
    }
    argv = []
    for arg in recipe.runtime.arguments:
        value = (
            recipe.settings.knobs[arg.setting].value
            if arg.setting is not None
            else arg.value
        )
        argv.extend([f"--{arg.name}", str(value)])
    argv.extend(["--output-dir", "/outputs"])
    parsed = run._arguments(argv)
    assert parsed.entrypoint == run.ENTRYPOINT
    assert parsed.output_mime == "audio/wav"
    assert parsed.seed == 42
    assert parsed.steps == 25
    assert parsed.guidance_scale == 7.5
    assert parsed.temporal_scale == 0.2
    assert parsed.semantic_scale == 1.0

    targets = {Path(sel.files[0].mount.target) for sel in recipe.models}
    assert targets == set(run.MODEL_FILES)
    for sel in recipe.models:
        model = documents.model(sel.model.slug)
        paths = {f.path for f in model.files}
        target = Path(sel.files[0].mount.target)
        assert set(run.MODEL_FILES[target]).issubset(paths)


def test_load_inputs_accepts_video_only_and_optional_prompts(tmp_path: Path) -> None:
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"\x00\x00\x00\x18ftypmp42")
    _write_manifest(
        tmp_path,
        [
            {
                "slot": "video",
                "name": "clip.mp4",
                "media_type": "video/mp4",
                "size_bytes": video.stat().st_size,
                "sha256": _sha256(video),
            }
        ],
    )
    inputs = run.load_inputs(tmp_path)
    assert inputs.video == video
    assert inputs.prompt is None
    assert inputs.negative_prompt is None

    prompt = tmp_path / "prompt.txt"
    prompt.write_text("paw strikes on gravel", encoding="utf-8")
    neg = tmp_path / "neg.txt"
    neg.write_text("music", encoding="utf-8")
    _write_manifest(
        tmp_path,
        [
            {
                "slot": "video",
                "name": "clip.mp4",
                "media_type": "video/mp4",
                "size_bytes": video.stat().st_size,
                "sha256": _sha256(video),
            },
            {
                "slot": "prompt",
                "name": "prompt.txt",
                "media_type": "text/plain",
                "size_bytes": prompt.stat().st_size,
                "sha256": _sha256(prompt),
            },
            {
                "slot": "negative-prompt",
                "name": "neg.txt",
                "media_type": "text/plain",
                "size_bytes": neg.stat().st_size,
                "sha256": _sha256(neg),
            },
        ],
    )
    inputs = run.load_inputs(tmp_path)
    assert inputs.prompt == prompt
    assert inputs.negative_prompt == neg


def test_load_inputs_requires_video(tmp_path: Path) -> None:
    prompt = tmp_path / "prompt.txt"
    prompt.write_text("snap", encoding="utf-8")
    _write_manifest(
        tmp_path,
        [
            {
                "slot": "prompt",
                "name": "prompt.txt",
                "media_type": "text/plain",
                "size_bytes": prompt.stat().st_size,
                "sha256": _sha256(prompt),
            }
        ],
    )
    with pytest.raises(SystemExit, match="video input is required"):
        run.load_inputs(tmp_path)


def test_publish_validates_mono_16k_wav(tmp_path: Path) -> None:
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    good = tmp_path / "good.wav"
    good.write_bytes(_wav_bytes(channels=1, rate=16000, frames=16000))
    published = run.publish(good, out_dir)
    assert published == out_dir / "audio.wav"
    assert published.is_file()

    wrong_rate = tmp_path / "44k.wav"
    wrong_rate.write_bytes(_wav_bytes(channels=1, rate=44100, frames=16000))
    with pytest.raises(SystemExit, match="expected mono 16-bit 16000 Hz"):
        run.publish(wrong_rate, out_dir)


def _contents(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def test_prepare_upstream_patches_weights_only_and_fails_closed(tmp_path: Path) -> None:
    pipeline = tmp_path / "foleycrafter/pipelines/auffusion_pipeline.py"
    pipeline.parent.mkdir(parents=True)
    pipeline.write_text("state_dict_g = torch.load(ckpt_path)\n", encoding="utf-8")
    ip_loader = tmp_path / "foleycrafter/models/auffusion/loaders/ip_adapter.py"
    ip_loader.parent.mkdir(parents=True)
    ip_loader.write_text(
        'state_dict = torch.load(model_file, map_location="cpu")\n'
        'state_dict = torch.load(model_file, map_location="cpu")\n',
        encoding="utf-8",
    )
    prepare.prepare(tmp_path)
    assert 'torch.load(ckpt_path, map_location="cpu", weights_only=True)' in _contents(
        pipeline
    )
    assert _contents(ip_loader).count("weights_only=True") == 2

    with pytest.raises(SystemExit, match="unexpected FoleyCrafter source layout"):
        prepare.prepare(tmp_path)


def test_qualification_job_assertions_pass_for_mono_16k_wav() -> None:
    definition = Definitions.load().artifact(f"vonk-forge/{SLUG}")
    assert definition is not None
    output = Output(
        "audio.wav",
        "audio/wav",
        _wav_bytes(channels=1, rate=16000, frames=16000),
    )
    assert evaluate(definition["assertions"], [output]) == {}


def _load_worker_with_fakes(
    fake_av: Any,
    *,
    fake_torch: Any | None = None,
    video_onset_net: Any = object,
) -> Any:
    """Import FoleyCrafter worker.py with lightweight stubs for GPU/ML dependencies."""

    def _module(name: str, **attrs: Any) -> types.ModuleType:
        mod = types.ModuleType(name)
        for key, value in attrs.items():
            setattr(mod, key, value)
        return mod

    class _NoopCompose:
        def __init__(self, transforms: Any) -> None:
            self.transforms = transforms

    class _NoopTransform:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

    stubs: dict[str, types.ModuleType] = {
        "av": fake_av,
        "torch": _module("torch") if fake_torch is None else fake_torch,
        "torchvision": _module(
            "torchvision",
            transforms=_module(
                "torchvision.transforms",
                Compose=_NoopCompose,
                Resize=_NoopTransform,
                CenterCrop=_NoopTransform,
                Normalize=_NoopTransform,
            ),
        ),
        "diffusers": _module("diffusers", ControlNetModel=object, PNDMScheduler=object),
        "diffusers.models": _module("diffusers.models", AutoencoderKL=object),
        "foleycrafter": _module("foleycrafter"),
        "foleycrafter.models": _module("foleycrafter.models"),
        "foleycrafter.models.auffusion_unet": _module(
            "foleycrafter.models.auffusion_unet", UNet2DConditionModel=object
        ),
        "foleycrafter.models.time_detector": _module(
            "foleycrafter.models.time_detector"
        ),
        "foleycrafter.models.time_detector.model": _module(
            "foleycrafter.models.time_detector.model", VideoOnsetNet=video_onset_net
        ),
        "foleycrafter.pipelines": _module("foleycrafter.pipelines"),
        "foleycrafter.pipelines.auffusion_pipeline": _module(
            "foleycrafter.pipelines.auffusion_pipeline",
            Generator=object,
            denormalize_spectrogram=object,
        ),
        "foleycrafter.pipelines.pipeline_controlnet": _module(
            "foleycrafter.pipelines.pipeline_controlnet",
            StableDiffusionControlNetPipeline=object,
        ),
        "transformers": _module(
            "transformers",
            CLIPImageProcessor=object,
            CLIPTextModel=object,
            CLIPTokenizer=object,
            CLIPVisionModelWithProjection=object,
        ),
    }
    saved = {name: sys.modules.get(name) for name in stubs}
    try:
        sys.modules.update(stubs)
        spec = importlib.util.spec_from_file_location(
            "foleycrafter_worker_test", ADAPTER / "worker.py"
        )
        assert spec
        assert spec.loader
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        for name, previous in saved.items():
            if previous is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = previous


def test_read_video_frames_stops_decoding_at_max_duration(tmp_path: Path) -> None:
    converted: list[float] = []

    class FakeFrame:
        def __init__(self, timestamp: float, value: int) -> None:
            self.time = timestamp
            self._value = value

        def to_ndarray(self, format: str) -> np.ndarray:
            assert format == "rgb24"
            converted.append(self.time)
            return np.full((2, 2, 3), self._value, dtype=np.uint8)

    # 30s video: frames at 0, 5, 10, 10.5, 20, 30s. Decoding must stop after 10.0s.
    frame_times = [0.0, 5.0, 10.0, 10.5, 20.0, 30.0]

    class FakeContainer:
        duration = 30 * 1_000_000
        streams = types.SimpleNamespace(video=[types.SimpleNamespace()])

        def __enter__(self) -> Self:
            return self

        def __exit__(self, *args: object) -> None:
            pass

        def decode(self, video: int) -> Any:
            assert video == 0
            for idx, t in enumerate(frame_times):
                yield FakeFrame(t, idx)

    fake_av = types.ModuleType("av")
    fake_av.time_base = 1_000_000  # type: ignore[attr-defined]
    fake_av.open = lambda _path: FakeContainer()  # type: ignore[attr-defined]

    worker = _load_worker_with_fakes(fake_av)
    frames, duration = worker.read_video_frames(tmp_path / "long.mp4", max_frames=6)

    assert converted == [0.0, 5.0, 10.0]
    assert duration == worker.MAX_DURATION_SECONDS
    assert frames.shape == (6, 2, 2, 3)
    # Only frames within the first 10s (values 0, 1, 2) may be sampled.
    assert int(frames.max()) <= 2


def test_load_time_detector_scopes_minimal_safe_globals_without_warnings(
    tmp_path: Path,
) -> None:
    active: list[Any] = []
    events: list[tuple[str, Any, list[Any]]] = []
    loaded_state: dict[str, Any] = {}

    @contextmanager
    def _fake_safe_globals(safe_list: list[Any]) -> Generator[None]:
        active.extend(safe_list)
        try:
            yield
        finally:
            active.clear()

    def _fake_load(path: Path, *, map_location: str, weights_only: bool) -> Any:
        assert map_location == "cpu"
        assert weights_only is True
        events.append(("load", path, list(active)))
        return {"state_dict": {"module.layer.weight": 1}}

    class _FakeDetector:
        def __init__(self, pretrained: bool) -> None:
            assert pretrained is False
            self.device: str | None = None
            self.eval_called = False

        def load_state_dict(self, state_dict: dict[str, Any], *, strict: bool) -> None:
            assert strict is True
            loaded_state.update(state_dict)

        def to(self, device: str) -> Self:
            self.device = device
            return self

        def eval(self) -> Self:
            self.eval_called = True
            return self

    fake_torch = types.ModuleType("torch")
    fake_torch.serialization = types.SimpleNamespace(  # type: ignore[attr-defined]
        safe_globals=_fake_safe_globals
    )
    fake_torch.load = _fake_load  # type: ignore[attr-defined]

    worker = _load_worker_with_fakes(
        types.ModuleType("av"),
        fake_torch=fake_torch,
        video_onset_net=_FakeDetector,
    )
    checkpoint_path = tmp_path / "timestamp_detector.pth.tar"
    expected_globals = [
        (np.float64(0).__reduce__()[0], "numpy.core.multiarray.scalar"),
        np.dtype,
        type(np.dtype("float64")),
        codecs.encode,
    ]
    assert worker._time_detector_checkpoint_globals() == expected_globals

    detector = worker.load_time_detector(checkpoint_path)
    assert events == [("load", checkpoint_path, expected_globals)]
    assert active == []
    assert loaded_state == {"layer.weight": 1}
    assert detector.device == worker.DEVICE
    assert detector.eval_called is True


def test_build_smoke_round_trips_time_detector_globals_with_weights_only() -> None:
    active: list[Any] = []
    recorded: list[tuple[str, Any]] = []
    saved_payloads: dict[int, Any] = {}

    @contextmanager
    def _fake_safe_globals(safe_list: list[Any]) -> Generator[None]:
        active.extend(safe_list)
        try:
            yield
        finally:
            active.clear()

    def _fake_save(obj: Any, buf: io.BytesIO, *, pickle_protocol: int) -> None:
        recorded.append(("save", pickle_protocol))
        token = len(saved_payloads)
        saved_payloads[token] = obj
        buf.write(str(token).encode("ascii"))

    def _fake_load(buf: io.BytesIO, *, map_location: str, weights_only: bool) -> Any:
        recorded.append(("load", (map_location, weights_only, list(active))))
        return saved_payloads[int(buf.read().decode("ascii"))]

    fake_torch = types.ModuleType("torch")
    fake_torch.zeros = lambda n: [0.0] * n  # type: ignore[attr-defined]
    fake_torch.serialization = types.SimpleNamespace(  # type: ignore[attr-defined]
        safe_globals=_fake_safe_globals
    )
    fake_torch.save = _fake_save  # type: ignore[attr-defined]
    fake_torch.load = _fake_load  # type: ignore[attr-defined]

    worker = _load_worker_with_fakes(types.ModuleType("av"), fake_torch=fake_torch)
    stubs: dict[str, Any] = {
        "av": types.ModuleType("av"),
        "run": run,
        "worker": worker,
        "torch": fake_torch,
        "diffusers": types.SimpleNamespace(
            ControlNetModel=object, DDIMScheduler=object, PNDMScheduler=object
        ),
        "diffusers.models": types.SimpleNamespace(AutoencoderKL=object),
        "foleycrafter": types.ModuleType("foleycrafter"),
        "foleycrafter.models": types.ModuleType("foleycrafter.models"),
        "foleycrafter.models.auffusion_unet": types.SimpleNamespace(
            UNet2DConditionModel=object
        ),
        "foleycrafter.models.time_detector": types.ModuleType(
            "foleycrafter.models.time_detector"
        ),
        "foleycrafter.models.time_detector.model": types.SimpleNamespace(
            VideoOnsetNet=object
        ),
        "foleycrafter.pipelines": types.ModuleType("foleycrafter.pipelines"),
        "foleycrafter.pipelines.auffusion_pipeline": types.SimpleNamespace(
            Generator=object, denormalize_spectrogram=object
        ),
        "foleycrafter.pipelines.pipeline_controlnet": types.SimpleNamespace(
            StableDiffusionControlNetPipeline=object
        ),
        "transformers": types.SimpleNamespace(
            CLIPImageProcessor=object,
            CLIPTextModel=object,
            CLIPTokenizer=object,
            CLIPVisionModelWithProjection=object,
        ),
    }
    saved = {name: sys.modules.get(name) for name in stubs}
    try:
        sys.modules.update(stubs)
        spec = importlib.util.spec_from_file_location(
            "foleycrafter_build_smoke_test", ADAPTER / "build_smoke.py"
        )
        assert spec
        assert spec.loader
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        for name, previous in saved.items():
            if previous is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = previous

    assert recorded == [
        ("save", 2),
        ("load", ("cpu", True, worker._time_detector_checkpoint_globals())),
    ]
    assert saved_payloads[0]["dtype"] == np.dtype("float64")
    assert saved_payloads[0]["lr"] == np.float64(1.5)
    assert active == []

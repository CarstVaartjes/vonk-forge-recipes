"""The Stable Audio 3 small-sfx job: length/seed bounds and creator request wiring."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from repo_root import ROOT

from recipe_tooling.qualification import documents
from vonk_forge_contracts.recipe import RecipeJobSettings

SLUG = "stable-audio-3-small-sfx-pytorch-single"
CONTEXT = ROOT / "adapters/audio/stable-audio-3-small-sfx"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec
    assert spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


RUN = _load("stable_audio_run", CONTEXT / "pipelines/run.py")


def _parse(monkeypatch, tmp_path, duration="7", seed="42"):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run.py",
            "--output-mime",
            "audio/wav",
            "--duration-seconds",
            duration,
            "--seed",
            seed,
            "--output-dir",
            str(tmp_path / "outputs"),
        ],
    )
    return RUN._arguments()


def test_recipe_binds_length_and_seed_knobs() -> None:
    recipe = documents.recipe(SLUG)
    assert isinstance(recipe.settings, RecipeJobSettings)
    duration = recipe.settings.knobs["duration-seconds"]
    assert (duration.minimum, duration.maximum, duration.value) == (1, 120, 7)
    seed = recipe.settings.knobs["seed"]
    assert (seed.minimum, seed.maximum, seed.value, seed.change_effect) == (
        -1,
        2147483647,
        -1,
        "none",
    )
    arguments = {item.name: item for item in recipe.runtime.arguments}
    assert arguments["duration-seconds"].setting == "duration-seconds"
    assert arguments["duration-seconds"].value is None
    assert arguments["seed"].setting == "seed"
    assert arguments["seed"].value is None


@pytest.mark.parametrize(
    ("duration", "seed"),
    [("1", "-1"), ("7", "42"), ("120", "2147483647")],
)
def test_bounds_and_creator_defaults_are_accepted(
    monkeypatch, tmp_path, duration, seed
):
    args = _parse(monkeypatch, tmp_path, duration, seed)
    assert args.duration_seconds == float(duration)
    assert args.seed == int(seed)


@pytest.mark.parametrize(
    ("duration", "seed", "message"),
    [
        ("0.9", "42", "duration"),
        ("120.1", "42", "duration"),
        ("nan", "42", "duration"),
        ("inf", "42", "duration"),
        ("7", "-2", "seed"),
        ("7", "2147483648", "seed"),
    ],
)
def test_out_of_range_controls_are_refused(
    monkeypatch, tmp_path, duration, seed, message
):
    with pytest.raises(SystemExit, match=message):
        _parse(monkeypatch, tmp_path, duration, seed)


def test_invalid_seed_is_refused_before_the_worker_starts(monkeypatch, tmp_path):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run.py",
            "--output-mime",
            "audio/wav",
            "--duration-seconds",
            "7",
            "--seed",
            "2147483648",
            "--output-dir",
            str(tmp_path / "outputs"),
        ],
    )
    monkeypatch.delenv("VONK_JOB_TIMEOUT_SECONDS", raising=False)
    monkeypatch.setattr(
        RUN, "_generate", lambda *a, **k: pytest.fail("worker must not start")
    )
    with pytest.raises(SystemExit, match="seed"):
        RUN.main()


def test_command_passes_length_and_seed_to_the_worker(monkeypatch, tmp_path):
    args = _parse(monkeypatch, tmp_path, "7.5", "42")
    prompt = tmp_path / "inputs/prompt.txt"
    staged = tmp_path / "scratch/sound.wav"
    assert RUN._command(prompt, staged, args) == [
        sys.executable,
        "/opt/vonk/source/pipelines/generate.py",
        "--prompt-file",
        str(prompt),
        "--duration-seconds",
        "7.5",
        "--seed",
        "42",
        "--output",
        str(staged),
    ]


def test_generate_passes_prompt_length_seed_and_config_sample_size(
    monkeypatch, tmp_path
):
    calls = []

    class FakeAudio:
        def __init__(self):
            self.T = self

        def __getitem__(self, index):
            return self

        def cpu(self):
            return self

        def numpy(self):
            return [[0.0]]

    class FakeModel:
        def __init__(self):
            self.model_config = {"sample_size": 5292032}
            self.model = SimpleNamespace(sample_rate=44100)

        @classmethod
        def from_pretrained(cls, name):
            assert name == "small-sfx"
            return cls()

        def generate(self, **kwargs):
            calls.append(("generate", kwargs))
            return FakeAudio()

    soundfile = SimpleNamespace(
        write=lambda *args, **kwargs: calls.append(("write", args, kwargs))
    )
    stable_audio_3 = SimpleNamespace(StableAudioModel=FakeModel)
    monkeypatch.setitem(sys.modules, "soundfile", soundfile)
    monkeypatch.setitem(sys.modules, "stable_audio_3", stable_audio_3)
    generate = _load("stable_audio_generate", CONTEXT / "pipelines/generate.py")
    prompt = tmp_path / "prompt.txt"
    prompt.write_text("rain on a tin roof\n")
    output = tmp_path / "out.wav"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "generate.py",
            "--prompt-file",
            str(prompt),
            "--duration-seconds",
            "7",
            "--seed",
            "42",
            "--output",
            str(output),
        ],
    )
    generate.main()
    assert calls[0] == (
        "generate",
        {
            "prompt": "rain on a tin roof",
            "duration": 7.0,
            "seed": 42,
            "sample_size": 5292032,
        },
    )
    assert calls[1][0] == "write"
    assert calls[1][1][0] == str(output)
    assert calls[1][2] == {"subtype": "PCM_16", "format": "WAV"}


@pytest.mark.parametrize("seed", [-1, 2147483647])
def test_generate_forwards_random_and_upper_bound_seeds(monkeypatch, tmp_path, seed):
    seen = []

    class FakeAudio:
        def __init__(self):
            self.T = self

        def __getitem__(self, index):
            return self

        def cpu(self):
            return self

        def numpy(self):
            return [[0.0]]

    class FakeModel:
        def __init__(self):
            self.model_config = {"sample_size": 5292032}
            self.model = SimpleNamespace(sample_rate=44100)

        @classmethod
        def from_pretrained(cls, name):
            assert name == "small-sfx"
            return cls()

        def generate(self, **kwargs):
            seen.append(kwargs)
            return FakeAudio()

    monkeypatch.setitem(
        sys.modules, "soundfile", SimpleNamespace(write=lambda *a, **k: None)
    )
    monkeypatch.setitem(
        sys.modules, "stable_audio_3", SimpleNamespace(StableAudioModel=FakeModel)
    )
    generate = _load("stable_audio_generate", CONTEXT / "pipelines/generate.py")
    prompt = tmp_path / "prompt.txt"
    prompt.write_text("thunder")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "generate.py",
            "--prompt-file",
            str(prompt),
            "--duration-seconds",
            "120",
            "--seed",
            str(seed),
            "--output",
            str(tmp_path / "out.wav"),
        ],
    )
    generate.main()
    assert seen[0]["seed"] == seed
    assert seen[0]["duration"] == 120.0

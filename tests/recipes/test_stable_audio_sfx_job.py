"""The Stable Audio 3 small-sfx job: length/seed bounds and creator request wiring."""

from __future__ import annotations

import importlib.util
import json
import sys
import wave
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


def _inputs(tmp_path: Path) -> Path:
    root = tmp_path / "inputs"
    root.mkdir()
    (root / "prompt.txt").write_text("rain on a tin roof\n", encoding="utf-8")
    (root / "manifest.json").write_text(
        json.dumps({"files": [{"slot": "prompt", "name": "prompt.txt"}]}),
        encoding="utf-8",
    )
    return root


def _fake_popen(commands: list[list[str]], duration_seconds: float):
    class FakeProcess:
        pid = 12345

        def __init__(self, command, **_kwargs):
            commands.append(list(command))
            out_path = Path(command[command.index("--output") + 1])
            frames = max(1, round(duration_seconds * 44100))
            with wave.open(str(out_path), "wb") as audio:
                audio.setparams((2, 2, 44100, 0, "NONE", "not compressed"))
                audio.writeframes(b"\0" * min(frames, 4410) * 4)

        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            return False

        def wait(self, timeout=None):
            return 0

    return FakeProcess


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
    [("1", "-1"), ("7.5", "42"), ("120", "2147483647")],
)
def test_main_passes_valid_length_and_seed_to_the_worker(
    monkeypatch, tmp_path, duration, seed
):
    commands: list[list[str]] = []
    inputs = _inputs(tmp_path)
    outputs = tmp_path / "outputs"
    monkeypatch.setattr(RUN, "_INPUT_ROOT", inputs)
    monkeypatch.setenv("VONK_JOB_TIMEOUT_SECONDS", "60")
    monkeypatch.setattr(RUN.subprocess, "Popen", _fake_popen(commands, float(duration)))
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
            str(outputs),
        ],
    )
    RUN.main()
    assert len(commands) == 1
    cmd = commands[0]
    assert cmd[:4] == [
        sys.executable,
        "/opt/vonk/source/pipelines/generate.py",
        "--prompt-file",
        str(inputs / "prompt.txt"),
    ]
    assert cmd[cmd.index("--duration-seconds") + 1] == str(float(duration))
    assert cmd[cmd.index("--seed") + 1] == seed
    assert (outputs / "sound.wav").is_file()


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
def test_out_of_range_controls_are_refused_before_the_worker_starts(
    monkeypatch, tmp_path, duration, seed, message
):
    monkeypatch.setattr(RUN, "_INPUT_ROOT", tmp_path / "missing")
    monkeypatch.delenv("VONK_JOB_TIMEOUT_SECONDS", raising=False)
    monkeypatch.setattr(
        RUN.subprocess, "Popen", lambda *a, **k: pytest.fail("worker must not start")
    )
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
    with pytest.raises(SystemExit, match=message):
        RUN.main()


@pytest.mark.parametrize(
    ("duration", "seed"),
    [("7", 42), ("120", -1), ("120", 2147483647)],
)
def test_generate_passes_prompt_length_seed_and_config_sample_size(
    monkeypatch, tmp_path, duration, seed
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
            duration,
            "--seed",
            str(seed),
            "--output",
            str(output),
        ],
    )
    generate.main()
    assert calls[0] == (
        "generate",
        {
            "prompt": "rain on a tin roof",
            "duration": float(duration),
            "seed": seed,
            "sample_size": 5292032,
        },
    )
    assert calls[1][0] == "write"
    assert calls[1][1][0] == str(output)
    assert calls[1][2] == {"subtype": "PCM_16", "format": "WAV"}

"""Declared audio inputs reach the native engine; corrupt or extra inputs never do."""

import hashlib
import importlib
import importlib.util
import json
import sys
import wave

import pytest
from repo_root import ROOT

from recipe_tooling.qualification import documents
from vonk_forge_contracts.recipe import RecipeJobSettings

SLUG = "minimax-music3-drowzeys-tensorfold-single"

CONTEXT = ROOT / "adapters/audio/drowzeys-music3-tensorfold"
Manifest = importlib.import_module(
    "vonk_agent_protocol.job_inputs"
).RecipeJobInputManifest
SPEC = importlib.util.spec_from_file_location("music3_job", CONTEXT / "job.py")
assert SPEC
assert SPEC.loader
JOB = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(JOB)


@pytest.fixture
def inputs(tmp_path):
    root = tmp_path / "inputs"
    root.mkdir()
    data = b"Warm acoustic folk, gentle guitar."
    (root / "CAPTION.TXT").write_bytes(data)
    manifest = Manifest.model_validate_json(
        json.dumps(
            {
                "schema_version": 1,
                "total_bytes": len(data),
                "files": [
                    {
                        "slot": "caption",
                        "name": "CAPTION.TXT",
                        "media_type": "text/plain",
                        "size_bytes": len(data),
                        "sha256": hashlib.sha256(data).hexdigest(),
                    }
                ],
            }
        )
    )
    (root / "manifest.json").write_text(manifest.model_dump_json())
    return root


def test_manifest_drives_engine_and_wav_is_checked(inputs, tmp_path, monkeypatch):
    calls = []

    def engine(command, check):
        assert check
        calls.append(command)
        with wave.open(command[command.index("--out") + 1], "wb") as audio:
            audio.setparams((2, 2, 44100, 0, "NONE", "not compressed"))
            audio.writeframes(b"\0" * 44100 * 4)

    monkeypatch.setattr(JOB.subprocess, "run", engine)
    JOB.run(inputs, tmp_path / "outputs", 60, 0)
    assert calls[0][calls[0].index("--caption-file") + 1] == str(inputs / "CAPTION.TXT")
    assert "--lyrics-file" not in calls[0]
    assert calls[0][calls[0].index("--model") + 1] == "/models/music3"
    assert calls[0][calls[0].index("--seconds") + 1] == "60"
    assert calls[0][calls[0].index("--seed") + 1] == "0"
    (inputs / "extra.txt").write_text("unreviewed")
    with pytest.raises(ValueError, match="undeclared"):
        JOB.run(inputs, tmp_path / "outputs", 60, 0)
    assert len(calls) == 1


def test_changed_input_and_unbounded_duration_rejected(inputs, tmp_path):
    with pytest.raises(ValueError, match="duration"):
        JOB.run(inputs, tmp_path / "outputs", float("nan"), 0)
    path = inputs / "CAPTION.TXT"
    path.write_bytes(b"X" * path.stat().st_size)
    with pytest.raises(ValueError, match="digest"):
        JOB.inputs(inputs)


def test_recipe_binds_length_and_seed_knobs() -> None:
    recipe = documents.recipe(SLUG)
    assert isinstance(recipe.settings, RecipeJobSettings)
    seconds = recipe.settings.knobs["seconds"]
    assert (seconds.minimum, seconds.maximum, seconds.value, seconds.change_effect) == (
        JOB.MIN_SECONDS,
        JOB.MAX_SECONDS,
        JOB.DEFAULT_SECONDS,
        "none",
    )
    seed = recipe.settings.knobs["seed"]
    assert (seed.minimum, seed.maximum, seed.value, seed.change_effect) == (
        0,
        JOB.MAX_SEED,
        JOB.DEFAULT_SEED,
        "none",
    )
    arguments = {item.name: item for item in recipe.runtime.arguments}
    assert arguments["seconds"].setting == "seconds"
    assert arguments["seconds"].value is None
    assert arguments["seed"].setting == "seed"
    assert arguments["seed"].value is None


@pytest.mark.parametrize(
    ("seconds", "seed"),
    [(10, 0), (61, 42), (300, 2147483647)],
)
def test_engine_receives_length_and_seed_at_the_bounds(
    inputs, tmp_path, monkeypatch, seconds, seed
):
    calls = []

    def engine(command, check):
        assert check
        calls.append(command)
        with wave.open(command[command.index("--out") + 1], "wb") as audio:
            audio.setparams((2, 2, 44100, 0, "NONE", "not compressed"))
            audio.writeframes(b"\0" * 44100 * 4)

    monkeypatch.setattr(JOB.subprocess, "run", engine)
    JOB.run(inputs, tmp_path / "outputs", seconds, seed)
    assert calls[0][calls[0].index("--seconds") + 1] == str(seconds)
    assert calls[0][calls[0].index("--seed") + 1] == str(seed)


@pytest.mark.parametrize(
    ("seconds", "seed"),
    [
        (9.99, 0),
        (300.01, 0),
        (float("nan"), 0),
        (float("inf"), 0),
        (-1, 0),
        (60, -1),
        (60, 2147483648),
        (60, 2**64),
    ],
)
def test_out_of_range_sampling_is_refused_before_inputs_or_engine(
    tmp_path, monkeypatch, seconds, seed
):
    monkeypatch.setattr(
        JOB.subprocess, "run", lambda *a, **k: pytest.fail("engine must not run")
    )
    with pytest.raises(ValueError, match="duration"):
        JOB.run(tmp_path / "missing", tmp_path / "outputs", seconds, seed)


def test_cli_defaults_match_recipe_and_explicit_arguments_reach_engine(
    inputs, tmp_path, monkeypatch
):
    calls: list[list[str]] = []

    def engine(command, check):
        assert check
        calls.append(list(command))
        with wave.open(command[command.index("--out") + 1], "wb") as audio:
            audio.setparams((2, 2, 44100, 0, "NONE", "not compressed"))
            audio.writeframes(b"\0" * 44100 * 4)

    monkeypatch.setattr(JOB, "INPUTS", inputs)
    monkeypatch.setattr(JOB.subprocess, "run", engine)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "job.py",
            "--pipeline",
            "text-to-audio",
            "--output-mime",
            "audio/wav",
            "--output-dir",
            str(tmp_path / "outputs-default"),
        ],
    )
    JOB.main()
    assert calls[-1][calls[-1].index("--seconds") + 1] == str(JOB.DEFAULT_SECONDS)
    assert calls[-1][calls[-1].index("--seed") + 1] == str(JOB.DEFAULT_SEED)

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "job.py",
            "--pipeline",
            "text-to-audio",
            "--output-mime",
            "audio/wav",
            "--output-dir",
            str(tmp_path / "outputs-explicit"),
            "--seconds",
            "300",
            "--seed",
            "2147483647",
        ],
    )
    JOB.main()
    assert calls[-1][calls[-1].index("--seconds") + 1] == "300.0"
    assert calls[-1][calls[-1].index("--seed") + 1] == "2147483647"

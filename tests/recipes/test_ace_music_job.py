"""ACE Music v1 Flash job behaviour that needs no GPU, weights or the creator's code.

The job's ingress (caption, optional lyrics, the knob and the creator's memory values), the command
it gives the creator's CLI, and the check and publication of the WAV the CLI writes. The creator's
generation itself is proven by the sweep.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
import tempfile
import wave
from pathlib import Path
from typing import Any

import pytest
from repo_root import ROOT

from recipe_tooling.qualification import documents
from spark_sweep.definitions import Definitions
from spark_sweep.job_assertions import Output, evaluate
from vonk_forge_contracts.recipe import RecipeJobSettings

ADAPTER = ROOT / "adapters/audio/ace-music-v1-flash-vllm"
SLUG = "ace-music-v1-flash-vllm-single"
CAPTION = (ROOT / "qualification/fixtures/prompt.txt").read_bytes()


def _load(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec
    assert spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    previous = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        spec.loader.exec_module(module)
    finally:
        sys.dont_write_bytecode = previous
    return module


job = _load("ace_music_job", ADAPTER / "job.py")


def _stage(root: Path, files: dict[str, tuple[str, bytes]]) -> None:
    """The job inputs, name -> (slot, bytes), with the manifest the platform writes."""
    root.mkdir(parents=True, exist_ok=True)
    entries = []
    for name, (slot, payload) in files.items():
        (root / name).write_bytes(payload)
        entries.append(
            {
                "slot": slot,
                "name": name,
                "media_type": "text/plain",
                "size_bytes": len(payload),
                "sha256": hashlib.sha256(payload).hexdigest(),
            }
        )
    total = sum(item["size_bytes"] for item in entries)
    manifest = {"schema_version": 1, "total_bytes": total, "files": entries}
    (root / "manifest.json").write_text(json.dumps(manifest))


def _argv(outputs: Path, duration: int = 30) -> list[str]:
    return [
        "--output-mime=audio/wav",
        f"--duration-seconds={duration}",
        "--kv-cache-memory-bytes=4294967296",
        "--gpu-memory-utilization=0.6",
        f"--output-dir={outputs}",
    ]


def test_the_recipe_passes_the_knob_and_creator_memory_values_the_adapter_parses() -> (
    None
):
    recipe = documents.recipe(SLUG)
    assert isinstance(recipe.settings, RecipeJobSettings)
    arguments = {item.name: item for item in recipe.runtime.arguments}
    knob = recipe.settings.knobs["duration-seconds"]
    assert arguments["duration-seconds"].setting == "duration-seconds"
    assert (knob.minimum, knob.maximum) == (0, job.MAX_SECONDS)
    # The creator's plan.rs row for 24 GB and more: a 4096 MiB KV cache and a 0.6 vLLM share.
    assert arguments["kv-cache-memory-bytes"].value == 4096 * 2**20
    assert arguments["gpu-memory-utilization"].value == 0.6
    args = job.arguments(
        [
            f"--{name}={item.value}"
            for name, item in arguments.items()
            if item.value is not None
        ]
        + [f"--duration-seconds={knob.value}", "--output-dir=/outputs"]
    )
    assert args.duration_seconds == 0


def test_every_file_the_adapter_reads_is_a_mounted_model_file() -> None:
    mounted: set[Path] = set()
    for selection in documents.recipe(SLUG).models:
        paths = {
            item.id: item.path for item in documents.model(selection.model.slug).files
        }
        for item in selection.files:
            mounted.add(Path(item.mount.target) / paths[item.file_id])
    assert {job.MODELS / name for name in job.MODEL_FILES} <= mounted


def _write_wav(path: Path, frames: int, *, channels: int = 2, width: int = 3) -> None:
    path.parent.mkdir(parents=True)
    with wave.open(str(path), "wb") as song:
        song.setnchannels(channels)
        song.setsampwidth(width)
        song.setframerate(48000)
        song.writeframes(b"\0" * channels * width * frames)


def _job(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    channels: int = 2,
    width: int = 3,
    files: dict[str, tuple[str, bytes]] | None = None,
) -> tuple[Path, list[list[str]]]:
    _stage(tmp_path / "inputs", files or {"caption.txt": ("caption", CAPTION)})
    outputs = tmp_path / "outputs"
    for name in ("tmp", "cache"):
        (outputs / name).mkdir(parents=True)
    monkeypatch.setenv("TMPDIR", str(outputs / "tmp"))
    monkeypatch.setenv("VONK_JOB_TIMEOUT_SECONDS", "120")
    monkeypatch.setattr(tempfile, "tempdir", None)
    monkeypatch.setattr(job, "INPUT_ROOT", tmp_path / "inputs")
    monkeypatch.setattr(job, "check_model_files", lambda *_: None)
    commands: list[list[str]] = []

    def generate(command: list[str], *_: object) -> None:
        commands.append(command)
        out = Path(command[command.index("--out") + 1])
        _write_wav(
            out / "session-id" / "music.wav", 48000, channels=channels, width=width
        )

    monkeypatch.setattr(job, "run_generation", generate)
    return outputs, commands


def test_the_job_publishes_one_song_the_sweep_accepts_and_no_scratch(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    lyrics = b"-- [Verse]\nNeon on the water\n"
    outputs, commands = _job(
        monkeypatch,
        tmp_path,
        files={"caption.txt": ("caption", CAPTION), "lyrics.txt": ("lyrics", lyrics)},
    )
    job.main(_argv(outputs))
    assert sorted(path.name for path in outputs.iterdir()) == [
        "cache",
        "song.wav",
        "tmp",
    ]
    assert list((outputs / "tmp").iterdir()) == []
    [command] = commands
    assert command[1:3] == ["-m", "acemusic.generate"]
    assert f"--caption={CAPTION.decode().strip()}" in command
    assert f"--lyrics={lyrics.decode().strip()}" in command
    assert command[command.index("--duration") + 1] == "30"
    definition = Definitions.load().artifact(f"vonk-forge/{SLUG}")
    assert definition is not None
    song = Output("song.wav", "audio/wav", (outputs / "song.wav").read_bytes())
    assert evaluate(definition["assertions"], [song]) == {}


def test_duration_zero_leaves_the_length_to_the_model(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    outputs, commands = _job(monkeypatch, tmp_path)
    job.main(_argv(outputs, duration=0))
    assert "--duration" not in commands[0]
    assert "--lyrics=" in commands[0]


@pytest.mark.parametrize(("channels", "width"), [(1, 3), (2, 2)])
def test_a_song_off_the_contract_publishes_nothing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, channels: int, width: int
) -> None:
    outputs, _ = _job(monkeypatch, tmp_path, channels=channels, width=width)
    with pytest.raises(SystemExit, match="channels, rate and sample width"):
        job.main(_argv(outputs))
    assert sorted(path.name for path in outputs.iterdir()) == ["cache", "tmp"]


@pytest.mark.parametrize(
    ("files", "message"),
    [
        ({"lyrics.txt": ("lyrics", b"la la")}, "caption slot"),
        ({"caption.txt": ("caption", b"x" * 4097)}, "4096 characters"),
        (
            {"caption.txt": ("caption", CAPTION), "notes.txt": ("notes", b"x")},
            "unknown input slot",
        ),
    ],
)
def test_inputs_outside_the_contract_are_refused(
    tmp_path: Path, files: dict[str, tuple[str, bytes]], message: str
) -> None:
    _stage(tmp_path, files)
    with pytest.raises(SystemExit, match=message):
        job.read_inputs(tmp_path)

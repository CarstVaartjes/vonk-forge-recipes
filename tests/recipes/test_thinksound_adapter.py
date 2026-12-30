"""ThinkSound adapter behaviour that needs no GPU, weights or the creator's code."""

from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import sys
import wave
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from repo_root import ROOT

from recipe_tooling.qualification import documents
from spark_sweep.definitions import Definitions
from spark_sweep.job_assertions import Output, evaluate
from vonk_forge_contracts.recipe import RecipeJobInterface, RecipeJobSettings

ADAPTER = ROOT / "adapters/audio/thinksound-pytorch"
SLUG = "thinksound-pytorch-single"
FIXTURES = ROOT / "qualification/fixtures"


def _load(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec
    assert spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


run = _load("thinksound_run", ADAPTER / "run.py")
prepare = _load("thinksound_prepare", ADAPTER / "prepare_upstream.py")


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


def _wav_bytes(channels: int = 2, rate: int = 44100, frames: int = 4096) -> bytes:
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
        "duration-seconds",
        "steps",
        "cfg-scale",
        "seed",
    }
    interface = recipe.interfaces[0]
    assert isinstance(interface, RecipeJobInterface)
    assert interface.input is not None
    assert interface.input.slots is not None
    assert {slot.id for slot in interface.input.slots} == {
        "prompt",
        "cot-prompt",
        "video",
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
    assert parsed.duration_seconds == 9.0
    assert parsed.steps == 24
    assert parsed.cfg_scale == 5.0
    assert parsed.seed == 42

    targets = {Path(sel.files[0].mount.target) for sel in recipe.models}
    assert targets == set(run.MODEL_FILES)
    for sel in recipe.models:
        model = documents.model(sel.model.slug)
        paths = {f.path for f in model.files}
        target = Path(sel.files[0].mount.target)
        assert set(run.MODEL_FILES[target]).issubset(paths)


def test_load_inputs_accepts_text_only_and_video_with_cot(tmp_path: Path) -> None:
    prompt = tmp_path / "prompt.txt"
    prompt.write_text("heavy footsteps on wet gravel", encoding="utf-8")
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
    inputs = run.load_inputs(tmp_path)
    assert inputs.prompt == prompt
    assert inputs.cot_prompt is None
    assert inputs.video is None

    cot = tmp_path / "cot.txt"
    cot.write_text(
        "First gravel crunches under boots, then wind rises.", encoding="utf-8"
    )
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"\x00\x00\x00\x18ftypmp42")
    _write_manifest(
        tmp_path,
        [
            {
                "slot": "prompt",
                "name": "prompt.txt",
                "media_type": "text/plain",
                "size_bytes": prompt.stat().st_size,
                "sha256": _sha256(prompt),
            },
            {
                "slot": "cot-prompt",
                "name": "cot.txt",
                "media_type": "text/plain",
                "size_bytes": cot.stat().st_size,
                "sha256": _sha256(cot),
            },
            {
                "slot": "video",
                "name": "clip.mp4",
                "media_type": "video/mp4",
                "size_bytes": video.stat().st_size,
                "sha256": _sha256(video),
            },
        ],
    )
    inputs = run.load_inputs(tmp_path)
    assert inputs.cot_prompt == cot
    assert inputs.video == video


def test_load_inputs_rejects_missing_prompt_and_extra_file(tmp_path: Path) -> None:
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"mp4")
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
    with pytest.raises(SystemExit, match="prompt input is required"):
        run.load_inputs(tmp_path)

    prompt = tmp_path / "prompt.txt"
    prompt.write_text("wind", encoding="utf-8")
    extra = tmp_path / "sneaky.txt"
    extra.write_text("x", encoding="utf-8")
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
    with pytest.raises(SystemExit, match="do not match the manifest"):
        run.load_inputs(tmp_path)


def test_publish_validates_stereo_44k_wav(tmp_path: Path) -> None:
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    good = tmp_path / "good.wav"
    good.write_bytes(_wav_bytes(channels=2, rate=44100, frames=4096))
    published = run.publish(good, out_dir)
    assert published == out_dir / "audio.wav"
    assert published.is_file()

    mono = tmp_path / "mono.wav"
    mono.write_bytes(_wav_bytes(channels=1, rate=44100, frames=4096))
    with pytest.raises(SystemExit, match="expected stereo 16-bit 44100 Hz"):
        run.publish(mono, out_dir)


def test_prepare_upstream_patches_local_mounts_and_optional_synchformer(
    tmp_path: Path,
) -> None:
    features = tmp_path / "data_utils/v2a_utils/feature_utils_224.py"
    features.parent.mkdir(parents=True)
    features.write_text(
        '            self.clip_model = AutoModel.from_pretrained("facebook/metaclip-h14-fullcc2.5b")\n'
        '            self.t5_tokenizer = AutoTokenizer.from_pretrained("google/t5-v1_1-xl")\n'
        '            self.t5_model = T5EncoderModel.from_pretrained("google/t5-v1_1-xl")\n'
        '            self.clip_processor = AutoProcessor.from_pretrained("facebook/metaclip-h14-fullcc2.5b")\n'
        "            self.synchformer = Synchformer()\n"
        "            self.synchformer.load_state_dict(\n"
        "                torch.load(synchformer_ckpt, weights_only=True, map_location='cpu'))\n",
        encoding="utf-8",
    )
    prepare.prepare(tmp_path)
    patched = features.read_text(encoding="utf-8")
    assert '"/models/metaclip", local_files_only=True' in patched
    assert '"/models/t5-xl", local_files_only=True' in patched
    assert "if synchformer_ckpt is not None:" in patched

    with pytest.raises(SystemExit, match="unexpected ThinkSound source layout"):
        prepare.prepare(tmp_path)


def test_qualification_job_assertions_pass_for_stereo_wav() -> None:
    definition = Definitions.load().artifact(f"vonk-forge/{SLUG}")
    assert definition is not None
    output = Output(
        "audio.wav",
        "audio/wav",
        _wav_bytes(channels=2, rate=44100, frames=44100),
    )
    assert evaluate(definition["assertions"], [output]) == {}

"""The kit author's ACE Music v1 Flash job: the recipe feeds the adapter and the adapter passes the kit's arguments only."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

from repo_root import ROOT

from recipe_tooling.qualification import documents

SLUG = "ace-music-v1-flash-atakann-vllm-single"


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


job = _load(
    "ace_music_atakann_job",
    ROOT / "adapters/audio/atakann-ace-music-v1-flash-vllm/job.py",
)


def test_the_recipe_passes_the_knobs_the_adapter_parses() -> None:
    recipe = documents.recipe(SLUG)
    knobs = recipe.settings.knobs
    values = [
        f"--{item.name}={item.value}"
        for item in recipe.runtime.arguments
        if item.value is not None
    ]
    args = job.arguments(
        [
            *values,
            f"--duration-seconds={knobs['duration-seconds'].value}",
            f"--seed={knobs['seed'].value}",
            "--output-dir=/o",
        ]
    )
    assert (args.duration_seconds, args.seed) == (60, 11)


def test_the_command_is_the_kits_and_nothing_more() -> None:
    args = job.arguments(
        [
            "--output-mime=audio/wav",
            "--duration-seconds=60",
            "--seed=11",
            "--output-dir=/o",
        ]
    )
    assert job.generation_command("warm jazz", "", args, Path("/out")) == [
        sys.executable,
        "-m",
        "acemusic.generate",
        "--models",
        "/models",
        "--caption=warm jazz",
        "--lyrics=",
        "--out",
        "/out",
        "--duration",
        "60",
        "--seed",
        "11",
    ]

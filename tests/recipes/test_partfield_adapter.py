"""PartField adapter behaviour without GPU, weights or upstream source."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import trimesh
from repo_root import ROOT

from recipe_tooling.qualification import documents
from spark_sweep.definitions import Definitions
from spark_sweep.job_assertions import Output, evaluate
from vonk_forge_contracts.recipe import RecipeJobSettings

ADAPTER = ROOT / "adapters/three-d/partfield"
SLUG = "partfield-pytorch-single"
FIXTURE = (ROOT / "qualification/fixtures/tiny.glb").read_bytes()
EXPECTED_BOUNDS = [0.0, -8.0, -3.0, 10.0, 2.0, 7.0]
MEDIA_TYPES = {
    ".glb": "model/gltf-binary",
    ".obj": "model/obj",
    ".ply": "model/ply",
}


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


sys.path.insert(0, str(ADAPTER))
run = _load("partfield_run", ADAPTER / "run.py")


def _stage(root: Path, name: str, payload: bytes, slot: str = "mesh") -> None:
    root.mkdir(parents=True, exist_ok=True)
    (root / name).write_bytes(payload)
    entry = {
        "slot": slot,
        "name": name,
        "media_type": MEDIA_TYPES[Path(name).suffix],
        "size_bytes": len(payload),
        "sha256": hashlib.sha256(payload).hexdigest(),
    }
    manifest = {"schema_version": 1, "total_bytes": len(payload), "files": [entry]}
    (root / "manifest.json").write_text(json.dumps(manifest))


def _argv(outputs: Path, **overrides: str) -> list[str]:
    values = {
        "entrypoint": run.ENTRYPOINT,
        "num-clusters": "4",
        "clustering": "agglomerative",
        "seed": "2",
        "output-dir": str(outputs),
        **overrides,
    }
    return [f"--{name}={value}" for name, value in values.items()]


def _moved_cube(suffix: str) -> bytes:
    box = trimesh.creation.box(extents=(10.0, 10.0, 10.0))
    box.apply_translation((5.0, -3.0, 2.0))
    exported: Any = box.export(file_type=suffix.lstrip("."))
    return exported if isinstance(exported, bytes) else exported.encode()


def test_the_recipe_knobs_are_the_arguments_the_adapter_parses() -> None:
    recipe = documents.recipe(SLUG)
    assert isinstance(recipe.settings, RecipeJobSettings)
    arguments = {item.name: item for item in recipe.runtime.arguments}
    knobs = recipe.settings.knobs
    assert set(arguments) == {"entrypoint", *knobs}
    assert arguments["entrypoint"].value == run.ENTRYPOINT
    assert all(arguments[name].setting == name for name in knobs)
    assert (knobs["num-clusters"].minimum, knobs["num-clusters"].maximum) == (
        run.MIN_CLUSTERS,
        run.MAX_CLUSTERS,
    )
    assert tuple(knobs["clustering"].allowed_values or ()) == run.CLUSTERING_METHODS
    assert knobs["seed"].maximum == run.MAX_SEED
    argv = [f"--{name}={knob.value}" for name, knob in knobs.items()]
    args = run._arguments(
        [
            f"--entrypoint={run.ENTRYPOINT}",
            *argv,
            "--output-dir=/outputs",
        ]
    )
    assert args.num_clusters == 8
    assert args.clustering == "agglomerative"
    assert args.seed == 0


def test_the_checkpoint_the_adapter_reads_is_a_mounted_model_file() -> None:
    mounted: set[Path] = set()
    for selection in documents.recipe(SLUG).models:
        paths = {
            item.id: item.path for item in documents.model(selection.model.slug).files
        }
        for item in selection.files:
            mounted.add(Path(item.mount.target) / paths[item.file_id])
    assert run.CHECKPOINT in mounted


def test_the_qualification_fixture_is_a_valid_input(tmp_path: Path) -> None:
    _stage(tmp_path, "tiny.glb", FIXTURE)
    source = run.load_mesh(tmp_path)
    assert source.faces == 12


@pytest.mark.parametrize("suffix", [".glb", ".obj", ".ply"])
def test_each_declared_mesh_format_loads(tmp_path: Path, suffix: str) -> None:
    _stage(tmp_path, f"cube{suffix}", _moved_cube(suffix))
    source = run.load_mesh(tmp_path)
    assert source.faces == 12


def test_a_mesh_without_faces_or_an_undeclared_file_is_refused(tmp_path: Path) -> None:
    cloud = trimesh.PointCloud(np.random.default_rng(0).random((50, 3)))
    payload: Any = cloud.export(file_type="ply")
    _stage(tmp_path / "cloud", "cloud.ply", payload)
    with pytest.raises(SystemExit, match="not a triangle mesh|could not be loaded"):
        run.load_mesh(tmp_path / "cloud")
    _stage(tmp_path / "extra", "tiny.glb", FIXTURE)
    (tmp_path / "extra" / "other.glb").write_bytes(FIXTURE)
    with pytest.raises(SystemExit, match="do not match"):
        run.load_mesh(tmp_path / "extra")


@pytest.mark.parametrize(
    "override",
    [
        {"entrypoint": "/other.py"},
        {"num-clusters": "1"},
        {"num-clusters": "65"},
        {"clustering": "dbscan"},
        {"seed": "-1"},
        {"seed": str(2**31)},
    ],
)
def test_arguments_outside_the_contract_are_refused(
    tmp_path: Path, override: dict[str, str]
) -> None:
    with pytest.raises(SystemExit):
        run._arguments(_argv(tmp_path, **override))


def test_command_carries_arguments_and_pythonpath(tmp_path: Path) -> None:
    _stage(tmp_path / "in", "tiny.glb", FIXTURE)
    mesh = run.load_mesh(tmp_path / "in")
    args = run._arguments(
        _argv(tmp_path, **{"clustering": "kmeans", "num-clusters": "6"})
    )
    command = run.generation_command(mesh, args, output=tmp_path / "o.npz")
    assert command[command.index("--num-clusters") + 1] == "6"
    assert command[command.index("--clustering") + 1] == "kmeans"
    assert command[command.index("--seed") + 1] == "2"
    assert command[command.index("--checkpoint") + 1] == str(run.CHECKPOINT)
    assert run.generation_environment({"HOME": "/h"})["PYTHONPATH"] == str(
        run.SOURCE_ROOT
    )


def _job(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, *, written: bool = True
) -> Path:
    _stage(tmp_path / "inputs", "cube.glb", _moved_cube(".glb"))
    outputs = tmp_path / "outputs"
    for name in ("tmp", "cache"):
        (outputs / name).mkdir(parents=True)
    monkeypatch.setenv("TMPDIR", str(outputs / "tmp"))
    monkeypatch.setenv("VONK_JOB_TIMEOUT_SECONDS", "120")
    monkeypatch.setattr(tempfile, "tempdir", None)
    monkeypatch.setattr(run, "INPUT_ROOT", tmp_path / "inputs")
    monkeypatch.setattr(run, "check_model_files", lambda *_: None)

    def generate(command: list[str], *_: object) -> None:
        if not written:
            return
        box = trimesh.creation.box(extents=(10.0, 10.0, 10.0))
        box.apply_translation((5.0, -3.0, 2.0))
        # Assign 4 repeating cluster labels (with non-contiguous ids to verify relabelling).
        labels = np.array([10, 20, 30, 40] * 3, dtype=np.int32)
        np.savez(
            Path(command[command.index("--output") + 1]),
            vertices=box.vertices,
            faces=box.faces,
            labels=labels,
        )

    monkeypatch.setattr(run, "run_generation", generate)
    return outputs


def test_the_job_publishes_segmented_glb_and_labels_json_and_sweep_accepts_it(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    outputs = _job(monkeypatch, tmp_path)
    run.main(_argv(outputs))
    assert sorted(path.name for path in outputs.iterdir()) == [
        "cache",
        "labels.json",
        "segmented.glb",
        "tmp",
    ]
    assert list((outputs / "tmp").iterdir()) == []
    produced = trimesh.load(outputs / "segmented.glb", force="mesh")
    assert isinstance(produced, trimesh.Trimesh)
    assert produced.bounds.ravel().tolist() == pytest.approx(EXPECTED_BOUNDS, abs=1e-5)
    assert len(produced.faces) == 12
    labels_doc = json.loads((outputs / "labels.json").read_text(encoding="utf-8"))
    assert labels_doc["schema_version"] == 1
    assert labels_doc["method"] == "agglomerative"
    assert labels_doc["requested_clusters"] == 4
    assert labels_doc["cluster_count"] == 4
    assert labels_doc["face_count"] == 12
    assert labels_doc["face_labels"] == [0, 1, 2, 3] * 3
    assert len(labels_doc["palette"]) == 4

    definition = Definitions.load().artifact(f"vonk-forge/{SLUG}")
    assert definition is not None
    verdict = evaluate(
        definition["assertions"],
        [
            Output(
                "labels.json",
                "application/json",
                (outputs / "labels.json").read_bytes(),
            ),
            Output(
                "segmented.glb",
                "model/gltf-binary",
                (outputs / "segmented.glb").read_bytes(),
            ),
        ],
    )
    assert verdict == {}


def test_mismatched_labels_or_missing_output_publishes_nothing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    outputs_missing = _job(monkeypatch, tmp_path / "missing", written=False)
    with pytest.raises(SystemExit, match="did not write"):
        run.main(_argv(outputs_missing))
    assert sorted(path.name for path in outputs_missing.iterdir()) == ["cache", "tmp"]

    outputs_bad = _job(monkeypatch, tmp_path / "bad")

    def generate_bad(command: list[str], *_: object) -> None:
        box = trimesh.creation.box(extents=(1.0, 1.0, 1.0))
        np.savez(
            Path(command[command.index("--output") + 1]),
            vertices=box.vertices,
            faces=box.faces,
            labels=np.zeros(3, dtype=np.int32),
        )

    monkeypatch.setattr(run, "run_generation", generate_bad)
    with pytest.raises(SystemExit, match="label count"):
        run.main(_argv(outputs_bad))
    assert sorted(path.name for path in outputs_bad.iterdir()) == ["cache", "tmp"]

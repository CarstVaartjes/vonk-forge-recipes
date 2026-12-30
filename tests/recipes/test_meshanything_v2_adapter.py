"""MeshAnything V2 adapter behaviour without GPU, weights or upstream source."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
import tempfile
import types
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

ADAPTER = ROOT / "adapters/three-d/meshanything-v2"
SLUG = "meshanything-v2-pytorch-single"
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
run = _load("meshanything_v2_run", ADAPTER / "run.py")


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
        "output-mime": "model/gltf-binary",
        "sampling": "greedy",
        "seed": "3",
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
    assert set(arguments) == {"entrypoint", "output-mime", *knobs}
    assert arguments["entrypoint"].value == run.ENTRYPOINT
    assert all(arguments[name].setting == name for name in knobs)
    assert tuple(knobs["sampling"].allowed_values or ()) == run.SAMPLING_MODES
    assert knobs["seed"].maximum == run.MAX_SEED
    argv = [f"--{name}={knob.value}" for name, knob in knobs.items()]
    args = run._arguments(
        [
            f"--entrypoint={run.ENTRYPOINT}",
            f"--output-mime={run.OUTPUT_MIME}",
            *argv,
            "--output-dir=/outputs",
        ]
    )
    assert args.sampling == "greedy"
    assert args.seed == 0


def test_the_checkpoint_and_config_are_mounted_model_files() -> None:
    mounted: set[Path] = set()
    for selection in documents.recipe(SLUG).models:
        paths = {
            item.id: item.path for item in documents.model(selection.model.slug).files
        }
        for item in selection.files:
            mounted.add(Path(item.mount.target) / paths[item.file_id])
    assert mounted == {run.CONFIG, run.CHECKPOINT}


def test_the_qualification_fixture_is_a_valid_input(tmp_path: Path) -> None:
    _stage(tmp_path, "tiny.glb", FIXTURE)
    source = run.load_mesh(tmp_path)
    assert source.faces == 12
    assert source.longest_side == pytest.approx(1.0)


@pytest.mark.parametrize("suffix", [".glb", ".obj", ".ply"])
def test_each_declared_mesh_format_loads_with_its_own_bounds(
    tmp_path: Path, suffix: str
) -> None:
    _stage(tmp_path, f"cube{suffix}", _moved_cube(suffix))
    source = run.load_mesh(tmp_path)
    assert source.bounds.ravel().tolist() == pytest.approx(EXPECTED_BOUNDS)
    assert source.center.tolist() == pytest.approx([5.0, -3.0, 2.0])
    assert source.longest_side == pytest.approx(10.0)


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
        {"output-mime": "model/obj"},
        {"sampling": "beam"},
        {"seed": "-1"},
        {"seed": str(2**31)},
    ],
)
def test_arguments_outside_the_contract_are_refused(
    tmp_path: Path, override: dict[str, str]
) -> None:
    with pytest.raises(SystemExit):
        run._arguments(_argv(tmp_path, **override))


def test_workspace_links_meshanything_and_command_carries_arguments(
    tmp_path: Path,
) -> None:
    source = tmp_path / "meshanything-v2"
    (source / "MeshAnything" / "miche").mkdir(parents=True)
    root = tmp_path / "root"
    root.mkdir()
    workspace = run.build_workspace(root, source=source)
    assert (workspace / "MeshAnything" / "miche").resolve() == (
        source / "MeshAnything" / "miche"
    )
    _stage(tmp_path / "in", "tiny.glb", FIXTURE)
    mesh = run.load_mesh(tmp_path / "in")
    args = run._arguments(_argv(tmp_path, sampling="sample"))
    command = run.generation_command(mesh, args, output=tmp_path / "o.npz")
    assert command[command.index("--seed") + 1] == "3"
    assert command[command.index("--sampling") + 1] == "sample"
    assert command[command.index("--config") + 1] == str(run.CONFIG)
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
        # Model outputs in [-0.5, 0.5] (unit cube of extent 1.0).
        box = trimesh.creation.box(extents=(1.0, 1.0, 1.0))
        np.savez(
            Path(command[command.index("--output") + 1]),
            vertices=box.vertices,
            faces=box.faces,
        )

    monkeypatch.setattr(run, "run_generation", generate)
    return outputs


def test_the_job_restores_the_sources_bounding_box_and_the_sweep_accepts_it(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    outputs = _job(monkeypatch, tmp_path)
    run.main(_argv(outputs))
    assert sorted(path.name for path in outputs.iterdir()) == [
        "cache",
        "retopo.glb",
        "tmp",
    ]
    assert list((outputs / "tmp").iterdir()) == []
    produced = trimesh.load(outputs / "retopo.glb", force="mesh")
    assert produced.bounds.ravel().tolist() == pytest.approx(EXPECTED_BOUNDS, abs=1e-5)
    definition = Definitions.load().artifact(f"vonk-forge/{SLUG}")
    assert definition is not None
    verdict = evaluate(
        definition["assertions"],
        [
            Output(
                "retopo.glb", "model/gltf-binary", (outputs / "retopo.glb").read_bytes()
            )
        ],
    )
    assert verdict == {}


def test_missing_or_empty_generation_publishes_nothing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    outputs_missing = _job(monkeypatch, tmp_path / "missing", written=False)
    with pytest.raises(SystemExit, match="did not write"):
        run.main(_argv(outputs_missing))
    assert sorted(path.name for path in outputs_missing.iterdir()) == ["cache", "tmp"]

    outputs_empty = _job(monkeypatch, tmp_path / "empty")

    def generate_empty(command: list[str], *_: object) -> None:
        np.savez(
            Path(command[command.index("--output") + 1]),
            vertices=np.zeros((0, 3)),
            faces=np.zeros((0, 3), dtype=np.int64),
        )

    monkeypatch.setattr(run, "run_generation", generate_empty)
    with pytest.raises(SystemExit, match="empty mesh"):
        run.main(_argv(outputs_empty))
    assert sorted(path.name for path in outputs_empty.iterdir()) == ["cache", "tmp"]


def _load_worker(monkeypatch: pytest.MonkeyPatch) -> Any:
    torch_mod = types.ModuleType("torch")
    safetensors_mod = types.ModuleType("safetensors")
    safetensors_torch_mod: Any = types.ModuleType("safetensors.torch")
    safetensors_torch_mod.load_file = lambda *_args, **_kwargs: {}
    meshanything_mod = types.ModuleType("MeshAnything")
    models_mod = types.ModuleType("MeshAnything.models")
    v2_mod: Any = types.ModuleType("MeshAnything.models.meshanything_v2")
    v2_mod.MeshAnythingV2 = object
    for name, module in (
        ("torch", torch_mod),
        ("safetensors", safetensors_mod),
        ("safetensors.torch", safetensors_torch_mod),
        ("MeshAnything", meshanything_mod),
        ("MeshAnything.models", models_mod),
        ("MeshAnything.models.meshanything_v2", v2_mod),
    ):
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.delitem(sys.modules, "meshanything_v2_worker", raising=False)
    return _load("meshanything_v2_worker", ADAPTER / "worker.py")


class _FakeTensor:
    def __init__(self, values: list[float]) -> None:
        self.values = values

    def data_ptr(self) -> int:
        return id(self.values)

    def copy_(self, other: _FakeTensor) -> None:
        self.values[:] = other.values


class _FakeWeightHolder:
    def __init__(self, weight: _FakeTensor) -> None:
        self.weight = weight


class _FakeModel:
    def __init__(self, *, initially_tied: bool, break_on_tie: bool = False) -> None:
        embed = _FakeTensor([0.0, 0.0])
        lm_head = embed if initially_tied else _FakeTensor([0.0, 0.0])
        other = _FakeTensor([0.0, 0.0])
        self._break_on_tie = break_on_tie
        self.other = _FakeWeightHolder(other)
        embed_module = _FakeWeightHolder(embed)
        decoder = types.SimpleNamespace(embed_tokens=embed_module)
        lm_head_module = _FakeWeightHolder(lm_head)
        self.transformer = types.SimpleNamespace(
            model=types.SimpleNamespace(decoder=decoder),
            lm_head=lm_head_module,
            tie_weights=self._tie_weights,
        )
        self.tie_calls = 0

    def _tie_weights(self) -> None:
        self.tie_calls += 1
        if self._break_on_tie:
            self.transformer.lm_head.weight = _FakeTensor(
                list(self.transformer.model.decoder.embed_tokens.weight.values)
            )
            return
        # Mirrors transformers OPTForCausalLM.tie_weights(): output <- input.
        self.transformer.lm_head.weight = (
            self.transformer.model.decoder.embed_tokens.weight
        )

    def _params(self) -> dict[str, _FakeTensor]:
        return {
            "transformer.model.decoder.embed_tokens.weight": (
                self.transformer.model.decoder.embed_tokens.weight
            ),
            "transformer.lm_head.weight": self.transformer.lm_head.weight,
            "other.weight": self.other.weight,
        }

    def load_state_dict(
        self, state_dict: dict[str, _FakeTensor], *, strict: bool = True
    ) -> tuple[list[str], list[str]]:
        assert not strict
        params = self._params()
        missing = [key for key in params if key not in state_dict]
        unexpected = [key for key in state_dict if key not in params]
        for key, tensor in state_dict.items():
            if key in params:
                params[key].copy_(tensor)
        return missing, unexpected


@pytest.mark.parametrize("initially_tied", [True, False])
def test_tied_embed_tokens_missing_key_loads_and_aliases_lm_head(
    monkeypatch: pytest.MonkeyPatch, initially_tied: bool
) -> None:
    worker = _load_worker(monkeypatch)
    model = _FakeModel(initially_tied=initially_tied)
    expected_lm_head = [1.5, -2.5]
    expected_other = [3.0, 4.0]
    state_dict = {
        worker.TIED_LM_HEAD_WEIGHT: _FakeTensor(expected_lm_head),
        "other.weight": _FakeTensor(expected_other),
    }

    worker._load_checkpoint(model, state_dict)

    embed_weight = model.transformer.model.decoder.embed_tokens.weight
    lm_head_weight = model.transformer.lm_head.weight
    assert model.tie_calls == 1
    assert embed_weight.data_ptr() == lm_head_weight.data_ptr()
    assert embed_weight.values == expected_lm_head
    assert lm_head_weight.values == expected_lm_head
    assert model.other.weight.values == expected_other


def test_other_missing_or_unpaired_or_unexpected_keys_fail_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    worker = _load_worker(monkeypatch)

    # Missing another key alongside the tied embedding key.
    model = _FakeModel(initially_tied=True)
    with pytest.raises(SystemExit, match="missing checkpoint keys"):
        worker._load_checkpoint(
            model,
            {worker.TIED_LM_HEAD_WEIGHT: _FakeTensor([1.0, 2.0])},
        )

    # Missing only an unrelated key.
    model = _FakeModel(initially_tied=True)
    with pytest.raises(SystemExit, match="missing checkpoint keys"):
        worker._load_checkpoint(
            model,
            {
                worker.TIED_EMBED_WEIGHT: _FakeTensor([1.0, 2.0]),
                worker.TIED_LM_HEAD_WEIGHT: _FakeTensor([1.0, 2.0]),
            },
        )

    # Missing both tied keys (lm_head was not loaded).
    model = _FakeModel(initially_tied=True)
    with pytest.raises(SystemExit, match="missing checkpoint keys"):
        worker._load_checkpoint(model, {"other.weight": _FakeTensor([3.0, 4.0])})

    # Unexpected key still fails even when only the tied embedding key is missing.
    model = _FakeModel(initially_tied=True)
    with pytest.raises(SystemExit, match="unexpected checkpoint keys"):
        worker._load_checkpoint(
            model,
            {
                worker.TIED_LM_HEAD_WEIGHT: _FakeTensor([1.0, 2.0]),
                "other.weight": _FakeTensor([3.0, 4.0]),
                "extra.weight": _FakeTensor([5.0, 6.0]),
            },
        )

    # Broken aliasing after tie_weights() fails closed.
    model = _FakeModel(initially_tied=True, break_on_tie=True)
    with pytest.raises(SystemExit, match="not aliased"):
        worker._load_checkpoint(
            model,
            {
                worker.TIED_LM_HEAD_WEIGHT: _FakeTensor([1.0, 2.0]),
                "other.weight": _FakeTensor([3.0, 4.0]),
            },
        )

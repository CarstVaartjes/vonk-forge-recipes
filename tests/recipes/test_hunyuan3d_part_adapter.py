"""Hunyuan3D-Part adapter behaviour without GPU, weights or upstream source."""

from __future__ import annotations

import hashlib
import importlib.machinery
import importlib.util
import json
import sys
import types
import weakref
from pathlib import Path
from typing import Any

import ltx_protocol  # noqa: F401  # puts the protocol wheel on sys.path for run.py
import numpy as np
import pytest
import trimesh
from repo_root import ROOT
from trimesh.visual import TextureVisuals
from trimesh.visual.material import PBRMaterial

from recipe_tooling.qualification import documents
from spark_sweep.definitions import Definitions
from spark_sweep.job_assertions import Output, evaluate
from vonk_forge_contracts.recipe import RecipeJobSettings

ADAPTER = ROOT / "adapters/three-d/hunyuan3d-part"
SLUG = "hunyuan3d-part-pytorch-single"
FIXTURE = (ROOT / "qualification/fixtures/tiny.glb").read_bytes()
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
run = _load("hunyuan3d_part_run", ADAPTER / "run.py")
prepare = _load("hunyuan3d_part_prepare", ADAPTER / "prepare_upstream.py")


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
        "mode": "generate",
        "num-inference-steps": "50",
        "guidance-scale": "-1.0",
        "octree-resolution": "512",
        "prompt-num": "400",
        "threshold": "0.95",
        "seed": "42",
        "output-dir": str(outputs),
        **overrides,
    }
    return [f"--{name}={value}" for name, value in values.items()]


def _cube_bytes(suffix: str) -> bytes:
    box = trimesh.creation.box(extents=(2.0, 2.0, 2.0))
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
    assert tuple(knobs["mode"].allowed_values or ()) == run.MODES
    assert (
        knobs["num-inference-steps"].minimum,
        knobs["num-inference-steps"].maximum,
    ) == (run.MIN_STEPS, run.MAX_STEPS)
    assert (knobs["guidance-scale"].minimum, knobs["guidance-scale"].maximum) == (
        run.MIN_GUIDANCE,
        run.MAX_GUIDANCE,
    )
    assert (
        knobs["octree-resolution"].minimum,
        knobs["octree-resolution"].maximum,
    ) == (run.MIN_OCTREE, run.MAX_OCTREE)
    assert (knobs["prompt-num"].minimum, knobs["prompt-num"].maximum) == (
        run.MIN_PROMPTS,
        run.MAX_PROMPTS,
    )
    assert (knobs["threshold"].minimum, knobs["threshold"].maximum) == (
        run.MIN_THRESHOLD,
        run.MAX_THRESHOLD,
    )
    assert knobs["seed"].maximum == run.MAX_SEED

    argv = [f"--{name}={knob.value}" for name, knob in knobs.items()]
    args = run._arguments(
        [f"--entrypoint={run.ENTRYPOINT}", *argv, "--output-dir=/outputs"]
    )
    assert args.mode == "generate"
    assert args.num_inference_steps == 50
    assert args.guidance_scale == -1.0
    assert args.octree_resolution == 512
    assert args.prompt_num == 400
    assert args.threshold == 0.95
    assert args.seed == 42


def test_every_required_model_file_is_mounted_at_models_target() -> None:
    mounted: set[Path] = set()
    for selection in documents.recipe(SLUG).models:
        paths = {
            item.id: item.path for item in documents.model(selection.model.slug).files
        }
        for mounted_file in selection.files:
            mounted.add(Path(mounted_file.mount.target) / paths[mounted_file.file_id])
    for rel in run.REQUIRED_MODEL_FILES:
        assert run.MODEL_DIR / rel in mounted


def test_prepare_upstream_patches_expected_layout_and_fails_on_drift(
    tmp_path: Path,
) -> None:
    p3sam = tmp_path / "P3-SAM" / "model.py"
    p3sam.parent.mkdir(parents=True)
    p3sam.write_text(
        "def build_P3SAM(self):\n"
        '    self.sonata = sonata.load("sonata", repo_id="facebook/sonata", download_root=\'/root/sonata\')\n',
        encoding="utf-8",
    )
    sonata_cfg = tmp_path / "XPart" / "partgen" / "config" / "sonata.json"
    sonata_cfg.parent.mkdir(parents=True)
    sonata_cfg.write_text(json.dumps({"enable_flash": True}), encoding="utf-8")
    auto_mask = tmp_path / "XPart" / "partgen" / "bbox_estimator" / "auto_mask_api.py"
    auto_mask.parent.mkdir(parents=True)
    auto_mask.write_text(
        'sys.path.append("../P3-SAM")\n'
        "def mesh_sam():\n"
        "    point_num = 100000\n"
        "    prompt_num = 400\n"
        "        bs = 64\n"
        "        step_num = prompt_num // bs + 1\n",
        encoding="utf-8",
    )

    pipeline_py = tmp_path / "XPart" / "partgen" / "partformer_pipeline.py"
    pipeline_py.parent.mkdir(parents=True, exist_ok=True)
    pipeline_py.write_text(
        "        else:\n"
        "            aabb = aabb.float()\n"
        "            aabb = (aabb - torch.from_numpy(center).float()) / scale\n",
        encoding="utf-8",
    )

    prepare.main(["prepare_upstream.py", str(tmp_path)])
    assert "sonata.load_by_config(" in p3sam.read_text(encoding="utf-8")
    assert "facebook/sonata" not in p3sam.read_text(encoding="utf-8")
    assert json.loads(sonata_cfg.read_text(encoding="utf-8"))["enable_flash"] is False
    patched_api = auto_mask.read_text(encoding="utf-8")
    assert 'Path(__file__).resolve().parents[3] / "P3-SAM"' in patched_api
    assert "point_num = 100000" not in patched_api
    assert "        bs = 8\n" in patched_api
    assert "(prompt_num + bs - 1) // bs" in patched_api
    patched_pipeline = pipeline_py.read_text(encoding="utf-8")
    assert "aabb = aabb.double()\n" in patched_pipeline
    assert (
        "aabb = (aabb - torch.from_numpy(center).double()) / scale\n"
        in patched_pipeline
    )
    assert ".float()" not in patched_pipeline

    with pytest.raises(SystemExit):
        prepare.patch_p3sam_model(tmp_path)
    with pytest.raises(SystemExit):
        prepare.patch_partformer_pipeline(tmp_path)


@pytest.mark.parametrize("suffix", [".glb", ".obj", ".ply"])
def test_load_mesh_accepts_supported_mesh_formats(tmp_path: Path, suffix: str) -> None:
    payload = FIXTURE if suffix == ".glb" else _cube_bytes(suffix)
    inputs = tmp_path / "inputs"
    _stage(inputs, f"input{suffix}", payload)
    loaded = run.load_mesh(inputs)
    assert loaded == inputs / f"input{suffix}"


def test_load_mesh_rejects_invalid_inputs(tmp_path: Path) -> None:
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(SystemExit, match="manifest"):
        run.load_mesh(empty)

    extra = tmp_path / "extra"
    _stage(extra, "mesh.glb", FIXTURE)
    (extra / "stray.bin").write_bytes(b"x")
    with pytest.raises(SystemExit, match="match the manifest"):
        run.load_mesh(extra)

    wrong_slot = tmp_path / "wrong-slot"
    _stage(wrong_slot, "mesh.glb", FIXTURE, slot="image")
    with pytest.raises(SystemExit, match="mesh slot"):
        run.load_mesh(wrong_slot)

    bad_mesh = tmp_path / "bad-mesh"
    _stage(bad_mesh, "mesh.glb", b"not a glb")
    with pytest.raises(SystemExit, match="readable triangle mesh"):
        run.load_mesh(bad_mesh)


def test_run_publishes_validated_glb_and_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    inputs = tmp_path / "inputs"
    outputs = tmp_path / "outputs"
    model_dir = tmp_path / "models"
    for rel in run.REQUIRED_MODEL_FILES:
        target = model_dir / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"ok")
    _stage(inputs, "mesh.glb", FIXTURE)

    def fake_worker(command: list[str], timeout_seconds: float | None) -> None:
        del timeout_seconds
        glb_path = Path(command[command.index("--output-glb") + 1])
        meta_path = Path(command[command.index("--output-meta") + 1])
        scene = trimesh.Scene()
        box = trimesh.creation.box(extents=(1.0, 1.0, 1.0))
        box.visual = TextureVisuals(
            material=PBRMaterial(
                baseColorFactor=[31, 119, 180, 255],
                metallicFactor=0.0,
                roughnessFactor=0.7,
            )
        )
        scene.add_geometry(box, node_name="part_00", geom_name="part_00")
        exported = scene.export(file_type="glb")
        assert isinstance(exported, bytes)
        glb_path.write_bytes(exported)
        meta_path.write_text(
            json.dumps(
                {
                    "mode": "generate",
                    "part_count": 1,
                    "seed": 42,
                    "bboxes": [[-0.5, -0.5, -0.5, 0.5, 0.5, 0.5]],
                }
            ),
            encoding="utf-8",
        )

    monkeypatch.setenv("VONK_JOB_TIMEOUT_SECONDS", "600")
    monkeypatch.setattr(run, "INPUT_ROOT", inputs)
    monkeypatch.setattr(run, "MODEL_DIR", model_dir)
    monkeypatch.setattr(run, "_run_worker", fake_worker)
    run.main(_argv(outputs))

    glb = outputs / run.OUTPUT_GLB_NAME
    meta = outputs / run.OUTPUT_META_NAME
    assert glb.is_file()
    assert meta.is_file()
    payload = json.loads(meta.read_text(encoding="utf-8"))
    assert payload["part_count"] == 1
    assert payload["mode"] == "generate"
    loaded_scene = trimesh.load(str(glb), force="scene")
    assert isinstance(loaded_scene, trimesh.Scene)
    assert np.isfinite(loaded_scene.bounds).all()

    definition = Definitions.load().artifact(f"vonk-forge/{SLUG}")
    assert definition is not None
    verdict = evaluate(
        definition["assertions"],
        [
            Output(glb.name, "model/gltf-binary", glb.read_bytes()),
            Output(meta.name, "application/json", meta.read_bytes()),
        ],
    )
    assert verdict == {}


def test_run_propagates_worker_failure_without_publishing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    inputs = tmp_path / "inputs"
    outputs = tmp_path / "outputs"
    model_dir = tmp_path / "models"
    for rel in run.REQUIRED_MODEL_FILES:
        target = model_dir / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"ok")
    _stage(inputs, "mesh.glb", FIXTURE)

    def failing_worker(command: list[str], timeout_seconds: float | None) -> None:
        del command, timeout_seconds
        raise SystemExit("worker failed")

    monkeypatch.setenv("VONK_JOB_TIMEOUT_SECONDS", "600")
    monkeypatch.setattr(run, "INPUT_ROOT", inputs)
    monkeypatch.setattr(run, "MODEL_DIR", model_dir)
    monkeypatch.setattr(run, "_run_worker", failing_worker)
    with pytest.raises(SystemExit, match="worker failed"):
        run.main(_argv(outputs))
    assert not (outputs / run.OUTPUT_GLB_NAME).exists()


@pytest.mark.parametrize(
    "raw",
    [None, "", "0", "-5", "nan", "inf", "-inf", "3601", "not-a-number"],
)
def test_deadline_seconds_rejects_missing_or_invalid_timeout(
    monkeypatch: pytest.MonkeyPatch, raw: str | None
) -> None:
    if raw is None:
        monkeypatch.delenv("VONK_JOB_TIMEOUT_SECONDS", raising=False)
    else:
        monkeypatch.setenv("VONK_JOB_TIMEOUT_SECONDS", raw)
    with pytest.raises(SystemExit, match="VONK_JOB_TIMEOUT_SECONDS"):
        run._deadline_seconds()


def test_deadline_seconds_reserves_publish_window(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VONK_JOB_TIMEOUT_SECONDS", "600")
    assert run._deadline_seconds() == 600.0 - run.PUBLISH_RESERVE_SECONDS
    monkeypatch.setenv("VONK_JOB_TIMEOUT_SECONDS", "10")
    assert run._deadline_seconds() == 1.0


def _stub_torch_modules(monkeypatch: pytest.MonkeyPatch) -> None:
    if "torch" in sys.modules:
        return

    def _mod(name: str, *, is_package: bool = False) -> Any:
        mod = types.ModuleType(name)
        mod.__spec__ = importlib.machinery.ModuleSpec(name, loader=None)
        if is_package:
            mod.__path__ = []
        return mod

    torch_mod = _mod("torch", is_package=True)
    nn_mod = _mod("torch.nn", is_package=True)
    functional_mod = _mod("torch.nn.functional")
    nn_mod.Module = type("Module", (), {})
    nn_mod.functional = functional_mod
    torch_mod.nn = nn_mod
    torch_mod.Tensor = object
    monkeypatch.setitem(sys.modules, "torch", torch_mod)
    monkeypatch.setitem(sys.modules, "torch.nn", nn_mod)
    monkeypatch.setitem(sys.modules, "torch.nn.functional", functional_mod)


def test_sonata_compat_install_registers_modules_with_specs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _stub_torch_modules(monkeypatch)
    names = (
        "spconv",
        "spconv.pytorch",
        "spconv.pytorch.modules",
        "torch_scatter",
        "torch_cluster",
    )
    for name in names:
        monkeypatch.delitem(sys.modules, name, raising=False)

    compat = _load("hunyuan3d_part_sonata_compat", ADAPTER / "sonata_compat.py")
    compat.install()

    for name in names:
        mod = sys.modules[name]
        assert mod.__spec__ is not None
        assert mod.__spec__.name == name
    assert callable(sys.modules["torch_cluster"].fps)


class _FakeTensor:
    """Minimal NumPy-backed tensor surface sufficient to exercise ``sonata_compat.fps``."""

    __hash__ = None  # type: ignore[assignment]

    def __init__(self, data: Any, dtype: Any = None, device: str = "cpu") -> None:
        arr = np.asarray(data, dtype=dtype if dtype is not None else None)
        self._arr = arr
        self.dtype = arr.dtype
        self.device = device

    @property
    def ndim(self) -> int:
        return self._arr.ndim

    @property
    def shape(self) -> tuple[int, ...]:
        return self._arr.shape

    def numel(self) -> int:
        return int(self._arr.size)

    def item(self) -> Any:
        return self._arr.item()

    def tolist(self) -> Any:
        return self._arr.tolist()

    def detach(self) -> _FakeTensor:
        return self

    def cpu(self) -> _FakeTensor:
        return self

    def to(self, dtype: Any = None, device: str | None = None) -> _FakeTensor:
        return _FakeTensor(
            self._arr.astype(dtype) if dtype is not None else self._arr.copy(),
            device=self.device if device is None else device,
        )

    def unsqueeze(self, dim: int) -> _FakeTensor:
        return _FakeTensor(np.expand_dims(self._arr, axis=dim), device=self.device)

    def squeeze(self, dim: int) -> _FakeTensor:
        return _FakeTensor(np.squeeze(self._arr, axis=dim), device=self.device)

    def index_select(self, dim: int, idx: _FakeTensor) -> _FakeTensor:
        return _FakeTensor(np.take(self._arr, idx._arr, axis=dim), device=self.device)

    def new_empty(self, size: int, dtype: Any = None) -> _FakeTensor:
        return _FakeTensor(
            np.empty(size, dtype=dtype or self.dtype), device=self.device
        )

    def sum(self, dim: int = -1) -> _FakeTensor:
        return _FakeTensor(self._arr.sum(axis=dim), device=self.device)

    def __getitem__(self, key: Any) -> _FakeTensor:
        idx = key._arr if isinstance(key, _FakeTensor) else key
        return _FakeTensor(self._arr[idx], device=self.device)

    def __setitem__(self, key: Any, value: Any) -> None:
        idx = key._arr if isinstance(key, _FakeTensor) else key
        val = value._arr if isinstance(value, _FakeTensor) else value
        self._arr[idx] = val

    def __sub__(self, other: Any) -> _FakeTensor:
        rhs = other._arr if isinstance(other, _FakeTensor) else other
        return _FakeTensor(self._arr - rhs, device=self.device)

    def __add__(self, other: Any) -> _FakeTensor:
        rhs = other._arr if isinstance(other, _FakeTensor) else other
        return _FakeTensor(self._arr + rhs, device=self.device)

    def __mul__(self, other: Any) -> _FakeTensor:
        rhs = other._arr if isinstance(other, _FakeTensor) else other
        return _FakeTensor(self._arr * rhs, device=self.device)

    def __eq__(self, other: object) -> Any:
        rhs = other._arr if isinstance(other, _FakeTensor) else other
        return _FakeTensor(self._arr == rhs, dtype=np.bool_, device=self.device)


def _install_fake_torch_for_fps(monkeypatch: pytest.MonkeyPatch) -> Any:
    torch_mod = types.ModuleType("torch")
    torch_mod.__spec__ = importlib.machinery.ModuleSpec("torch", loader=None)
    torch_mod.__path__ = []
    nn_mod = types.ModuleType("torch.nn")
    nn_mod.__spec__ = importlib.machinery.ModuleSpec("torch.nn", loader=None)
    nn_mod.__path__ = []
    functional_mod = types.ModuleType("torch.nn.functional")
    functional_mod.__spec__ = importlib.machinery.ModuleSpec(
        "torch.nn.functional", loader=None
    )
    nn_mod.Module = type("Module", (), {})  # type: ignore[attr-defined]
    nn_mod.functional = functional_mod  # type: ignore[attr-defined]
    torch_mod.nn = nn_mod  # type: ignore[attr-defined]
    torch_mod.Tensor = _FakeTensor  # type: ignore[attr-defined]
    torch_mod.long = np.int64  # type: ignore[attr-defined]
    torch_mod.float32 = np.float32  # type: ignore[attr-defined]
    torch_mod.empty = lambda size, dtype=None, device="cpu": _FakeTensor(  # type: ignore[attr-defined]
        np.empty(size, dtype=dtype or np.float32), device=device
    )
    torch_mod.zeros = lambda shape, dtype=None, device="cpu": _FakeTensor(  # type: ignore[attr-defined]
        np.zeros(shape, dtype=dtype or np.float32), device=device
    )
    torch_mod.full = lambda shape, fill, dtype=None, device="cpu": _FakeTensor(  # type: ignore[attr-defined]
        np.full(shape, fill, dtype=dtype or np.float32), device=device
    )
    torch_mod.randint = lambda low, high, size, device="cpu": _FakeTensor(  # type: ignore[attr-defined]
        np.array([low], dtype=np.int64), device=device
    )
    torch_mod.minimum = lambda a, b: _FakeTensor(  # type: ignore[attr-defined]
        np.minimum(a._arr, b._arr), device=a.device
    )
    torch_mod.argmax = lambda a: _FakeTensor(  # type: ignore[attr-defined]
        np.int64(np.argmax(a._arr)), device=a.device
    )

    def _unique(a: _FakeTensor, **kwargs: Any) -> _FakeTensor:
        del kwargs
        return _FakeTensor(np.unique(a._arr), device=a.device)

    torch_mod.unique = _unique  # type: ignore[attr-defined]
    torch_mod.nonzero = lambda a, as_tuple=False: _FakeTensor(  # type: ignore[attr-defined]
        np.argwhere(a._arr), dtype=np.int64, device=a.device
    )
    torch_mod.cat = lambda items, dim=0: _FakeTensor(  # type: ignore[attr-defined]
        np.concatenate([item._arr for item in items], axis=dim),
        device=items[0].device,
    )
    monkeypatch.setitem(sys.modules, "torch", torch_mod)
    monkeypatch.setitem(sys.modules, "torch.nn", nn_mod)
    monkeypatch.setitem(sys.modules, "torch.nn.functional", functional_mod)
    monkeypatch.delitem(sys.modules, "torch_cluster", raising=False)
    return _load("hunyuan3d_part_sonata_compat_fps", ADAPTER / "sonata_compat.py")


def test_sonata_compat_fps_single_multi_batch_and_signature(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    compat = _install_fake_torch_for_fps(monkeypatch)
    compat.install()
    fps_fn = sys.modules["torch_cluster"].fps

    pts = _FakeTensor(
        [
            [0.0, 0.0, 0.0],
            [10.0, 0.0, 0.0],
            [5.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 10.0, 0.0],
            [0.0, 5.0, 0.0],
        ],
        dtype=np.float32,
        device="fake:0",
    )

    single = fps_fn(pts[:3], ratio=0.5, random_start=False)
    assert single.dtype == np.int64
    assert single.device == "fake:0"
    assert single.tolist() == [0, 1]

    # Exact 6-positional-argument call shape from XPart's attention_blocks.py:525.
    batch = _FakeTensor([0, 0, 0, 1, 1, 1], dtype=np.int64, device="fake:0")
    multi = fps_fn(pts, batch, 0.5, False, 2, None)
    assert multi.dtype == np.int64
    assert multi.device == "fake:0"
    assert multi.tolist() == [0, 1, 3, 4]

    # Tensor ratio (1D per-batch and 0D scalar) plus explicit ptr list.
    per_batch = fps_fn(
        pts, None, _FakeTensor([0.5, 1.0], dtype=np.float32), False, None, [0, 3, 6]
    )
    assert per_batch.tolist() == [0, 1, 3, 4, 5]

    scalar_ratio = fps_fn(
        pts, batch, _FakeTensor(0.5, dtype=np.float32), False, None, None
    )
    assert scalar_ratio.tolist() == [0, 1, 3, 4]

    # Empty input returns empty LongTensor on the input device.
    empty = fps_fn(
        _FakeTensor(np.empty((0, 3), dtype=np.float32), device="fake:0"),
        ratio=0.5,
        random_start=False,
    )
    assert empty.dtype == np.int64
    assert empty.device == "fake:0"
    assert empty.tolist() == []

    # random_start=True path stays within each batch's index range.
    rand_idx = fps_fn(pts, batch, None, True, None, None)
    assert len(rand_idx.tolist()) == 4
    assert all(0 <= i < 3 for i in rand_idx.tolist()[:2])
    assert all(3 <= i < 6 for i in rand_idx.tolist()[2:])


def test_negative_face_labels_stay_unassigned_and_neutral_gray(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _stub_torch_modules(monkeypatch)
    worker = _load("hunyuan3d_part_worker", ADAPTER / "worker.py")

    remapped, unique_ids = worker._remap_face_labels(
        np.array([-2, 10, -1, 25, 10], dtype=np.int64)
    )
    assert unique_ids == [10, 25]
    assert remapped.tolist() == [-1, 0, -1, 1, 0]

    box = trimesh.creation.box(extents=(1.0, 1.0, 1.0))
    labels = np.array([-1] * 4 + [0] * 4 + [1] * 4, dtype=np.int64)
    palette = worker._palette(2)
    segmented = worker._build_segmented_glb(box, labels, palette)
    colors = np.asarray(segmented.visual.vertex_colors, dtype=np.uint8)
    assert colors[0, :3].tolist() == list(worker.UNASSIGNED_RGB)
    assert colors[4 * 3, :3].tolist() == palette[0]
    assert colors[8 * 3, :3].tolist() == palette[1]
    assert np.all(colors[:, 3] == 255)


def test_run_generate_frees_p3sam_before_loading_xpart_without_bbox_predictor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _stub_torch_modules(monkeypatch)
    worker = _load("hunyuan3d_part_worker_oom", ADAPTER / "worker.py")
    events: list[str] = []
    auto_mask_refs: list[weakref.ReferenceType[Any]] = []
    pipeline_refs: list[weakref.ReferenceType[Any]] = []

    class _NoopCtx:
        def __enter__(self) -> None:
            return None

        def __exit__(self, *args: object) -> None:
            del args

    class _FakeGenerator:
        def __init__(self, device: str) -> None:
            assert device == "cuda"

        def manual_seed(self, seed: int) -> _FakeGenerator:
            events.append(f"seed:{seed}")
            return self

    class _FakeCuda:
        @staticmethod
        def is_available() -> bool:
            return True

        @staticmethod
        def empty_cache() -> None:
            events.append("empty_cache")

    torch_mod = sys.modules["torch"]
    monkeypatch.setattr(torch_mod, "cuda", _FakeCuda, raising=False)
    monkeypatch.setattr(torch_mod, "float32", "float32", raising=False)
    monkeypatch.setattr(torch_mod, "bfloat16", "bfloat16", raising=False)
    monkeypatch.setattr(torch_mod, "inference_mode", _NoopCtx, raising=False)
    monkeypatch.setattr(
        torch_mod, "autocast", lambda *a, **kw: _NoopCtx(), raising=False
    )
    monkeypatch.setattr(torch_mod, "Generator", _FakeGenerator, raising=False)

    class _FakeAutoMask:
        def __init__(self, **kwargs: Any) -> None:
            del kwargs
            auto_mask_refs.append(weakref.ref(self))
            events.append("automask_init")

        def predict_aabb(self, mesh: trimesh.Trimesh, **kwargs: Any) -> Any:
            del mesh, kwargs
            events.append("automask_predict")
            aabb = np.array([[[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]]], dtype=np.float64)
            return aabb, np.zeros(12, dtype=np.int64), trimesh.creation.box()

    class _FakeModule:
        def __init__(self, name: str) -> None:
            self.name = name

        def load_state_dict(
            self, state: dict[str, Any], *, assign: bool = False
        ) -> None:
            assert assign is True
            if self.name == "model":
                assert len(auto_mask_refs) == 1
                assert auto_mask_refs[0]() is None
            events.append(f"load_state:{self.name}:{len(state)}")

        def to(self, device: str | None = None, dtype: Any = None) -> _FakeModule:
            events.append(f"to:{self.name}:{device}:{dtype}")
            return self

    class _FakePipeline:
        def __init__(self, **kwargs: Any) -> None:
            assert kwargs["bbox_predictor"] is None
            pipeline_refs.append(weakref.ref(self))
            events.append("pipeline_init")

        def to(self, device: str | None = None, dtype: Any = None) -> None:
            events.append(f"pipeline_to:{device}:{dtype}")

        def __call__(self, **kwargs: Any) -> tuple[trimesh.Scene, None]:
            assert "aabb" in kwargs
            aabb = kwargs["aabb"]
            assert isinstance(aabb, np.ndarray)
            assert aabb.dtype == np.float64
            assert aabb.shape == (1, 2, 3)
            events.append("pipeline_call")
            scene = trimesh.Scene()
            scene.add_geometry(trimesh.creation.box(extents=(1.0, 1.0, 1.0)))
            return scene, None

    auto_mask_mod = types.ModuleType("partgen.bbox_estimator.auto_mask_api")
    auto_mask_mod.AutoMask = _FakeAutoMask  # type: ignore[attr-defined]
    pipeline_mod = types.ModuleType("partgen.partformer_pipeline")
    pipeline_mod.PartFormerPipeline = _FakePipeline  # type: ignore[attr-defined]
    misc_mod = types.ModuleType("partgen.utils.misc")
    misc_mod.instantiate_from_config = lambda cfg: _FakeModule(cfg["name"])  # type: ignore[attr-defined]
    easydict_mod = types.ModuleType("easydict")
    easydict_mod.EasyDict = dict  # type: ignore[attr-defined]
    safetensors_torch_mod = types.ModuleType("safetensors.torch")
    safetensors_torch_mod.load_file = lambda path, device="cpu": {  # type: ignore[attr-defined]
        "k": f"{Path(path).name}:{device}"
    }
    monkeypatch.setitem(
        sys.modules, "partgen.bbox_estimator.auto_mask_api", auto_mask_mod
    )
    monkeypatch.setitem(sys.modules, "partgen.partformer_pipeline", pipeline_mod)
    monkeypatch.setitem(sys.modules, "partgen.utils.misc", misc_mod)
    monkeypatch.setitem(sys.modules, "easydict", easydict_mod)
    monkeypatch.setitem(sys.modules, "safetensors.torch", safetensors_torch_mod)

    model_dir = tmp_path / "models"
    for name in ("model", "conditioner", "shapevae", "scheduler"):
        subdir = model_dir / name
        subdir.mkdir(parents=True)
        (subdir / "config.json").write_text(json.dumps({"name": name}))
        if name != "scheduler":
            (subdir / f"{name}.safetensors").write_bytes(b"ok")

    mesh_path = tmp_path / "input.glb"
    mesh_path.write_bytes(FIXTURE)
    out_glb = tmp_path / "parts.glb"
    out_meta = tmp_path / "parts.json"

    worker._run_generate(
        mesh_path=mesh_path,
        model_dir=model_dir,
        num_inference_steps=20,
        guidance_scale=-1.0,
        octree_resolution=256,
        prompt_num=400,
        threshold=0.95,
        seed=42,
        output_glb=out_glb,
        output_meta=out_meta,
    )

    assert events.index("automask_predict") < events.index("empty_cache")
    assert events.index("empty_cache") < events.index("load_state:model:1")
    assert events.index("to:model:cuda:float32") < events.index(
        "load_state:conditioner:1"
    )
    assert events.index("to:conditioner:cuda:float32") < events.index(
        "load_state:shapevae:1"
    )
    assert events.index("pipeline_init") < events.index("pipeline_call")
    assert events[-1] == "empty_cache"
    assert len(auto_mask_refs) == 1
    assert auto_mask_refs[0]() is None
    assert len(pipeline_refs) == 1
    assert pipeline_refs[0]() is None
    assert out_glb.is_file()
    assert json.loads(out_meta.read_text(encoding="utf-8"))["part_count"] == 1


def test_predict_bboxes_fails_on_empty_prediction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _stub_torch_modules(monkeypatch)
    worker = _load("hunyuan3d_part_worker_empty", ADAPTER / "worker.py")

    class _NoopCtx:
        def __enter__(self) -> None:
            return None

        def __exit__(self, *args: object) -> None:
            del args

    class _FakeCuda:
        @staticmethod
        def is_available() -> bool:
            return False

    torch_mod = sys.modules["torch"]
    monkeypatch.setattr(torch_mod, "cuda", _FakeCuda, raising=False)
    monkeypatch.setattr(torch_mod, "bfloat16", "bfloat16", raising=False)
    monkeypatch.setattr(torch_mod, "inference_mode", _NoopCtx, raising=False)
    monkeypatch.setattr(
        torch_mod, "autocast", lambda *a, **kw: _NoopCtx(), raising=False
    )

    class _EmptyAutoMask:
        def __init__(self, **kwargs: Any) -> None:
            del kwargs

        def predict_aabb(self, mesh: trimesh.Trimesh, **kwargs: Any) -> Any:
            del kwargs
            return np.zeros((0, 2, 3), dtype=np.float32), np.zeros(0), mesh

    auto_mask_mod = types.ModuleType("partgen.bbox_estimator.auto_mask_api")
    auto_mask_mod.AutoMask = _EmptyAutoMask  # type: ignore[attr-defined]
    monkeypatch.setitem(
        sys.modules, "partgen.bbox_estimator.auto_mask_api", auto_mask_mod
    )

    mesh_path = tmp_path / "input.glb"
    mesh_path.write_bytes(FIXTURE)
    with pytest.raises(RuntimeError, match="zero part bounding boxes"):
        worker._predict_bboxes(
            mesh_path=mesh_path,
            model_dir=tmp_path,
            prompt_num=400,
            threshold=0.95,
            seed=42,
        )

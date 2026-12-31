"""The UniRig adapter's job contract, shims, manifest checks, and GLB export."""

from __future__ import annotations

import hashlib
import importlib
import importlib.util
import json
import sys
import types
from collections import OrderedDict
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from repo_root import ROOT

from recipe_tooling.qualification.documents import model as read_model
from recipe_tooling.qualification.documents import recipe as read_recipe
from recipe_tooling.qualification.documents import recipe_display as read_recipe_display

RUNNER = ROOT / "adapters/three-d/unirig/run.py"
GLB_VALIDATION = ROOT / "adapters/_shared/glb_validation.py"
FIXTURE = ROOT / "qualification/fixtures/tiny.glb"
QUALIFICATION = ROOT / "qualification/recipes/unirig-pytorch-single.json"
SLUG = "unirig-pytorch-single"


def _load_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _install_stub_modules(monkeypatch: pytest.MonkeyPatch) -> None:
    if "glb_validation" not in sys.modules:
        monkeypatch.setitem(
            sys.modules,
            "glb_validation",
            _load_module("glb_validation", GLB_VALIDATION),
        )
    if "vonk_agent_protocol.job_inputs" not in sys.modules:
        pkg = types.ModuleType("vonk_agent_protocol")
        mod: Any = types.ModuleType("vonk_agent_protocol.job_inputs")

        class _FakeManifest:
            def __init__(self, files: list[Any]) -> None:
                self.files = files

            @classmethod
            def model_validate_json(cls, data: bytes) -> _FakeManifest:
                raw = json.loads(data)
                return cls([SimpleNamespace(**item) for item in raw["files"]])

        mod.RecipeJobInputManifest = _FakeManifest
        monkeypatch.setitem(sys.modules, "vonk_agent_protocol", pkg)
        monkeypatch.setitem(sys.modules, "vonk_agent_protocol.job_inputs", mod)
    if "box" not in sys.modules:
        box_mod: Any = types.ModuleType("box")
        box_mod.Box = type("Box", (dict,), {})
        monkeypatch.setitem(sys.modules, "box", box_mod)
    if "torch" not in sys.modules:
        torch_mod: Any = types.ModuleType("torch")
        torch_mod.Tensor = object
        torch_nn: Any = types.ModuleType("torch.nn")
        torch_nn.Module = object
        torch_f: Any = types.ModuleType("torch.nn.functional")
        torch_mod.nn = torch_nn
        torch_nn.functional = torch_f
        monkeypatch.setitem(sys.modules, "torch", torch_mod)
        monkeypatch.setitem(sys.modules, "torch.nn", torch_nn)
        monkeypatch.setitem(sys.modules, "torch.nn.functional", torch_f)
    for optional in ("yaml", "scipy", "scipy.spatial", "pygltflib"):
        if optional not in sys.modules:
            stub: Any = types.ModuleType(optional)
            if optional == "scipy.spatial":
                stub.cKDTree = object
            elif optional == "pygltflib":
                for attr in (
                    "ARRAY_BUFFER",
                    "ELEMENT_ARRAY_BUFFER",
                    "FLOAT",
                    "GLTF2",
                    "MAT4",
                    "SCALAR",
                    "UNSIGNED_INT",
                    "UNSIGNED_SHORT",
                    "VEC3",
                    "VEC4",
                    "Accessor",
                    "Asset",
                    "Attributes",
                    "Buffer",
                    "BufferView",
                    "Mesh",
                    "Node",
                    "Primitive",
                    "Scene",
                    "Skin",
                ):
                    setattr(stub, attr, object)
            monkeypatch.setitem(sys.modules, optional, stub)


@pytest.fixture
def adapter(monkeypatch: pytest.MonkeyPatch) -> Any:
    _install_stub_modules(monkeypatch)
    sys.modules.pop("unirig_runner", None)
    return _load_module("unirig_runner", RUNNER)


def _write_manifest(
    root: Path, filename: str, media_type: str, content: bytes, slot: str = "mesh"
) -> None:
    root.mkdir(parents=True, exist_ok=True)
    (root / filename).write_bytes(content)
    manifest = {
        "schema_version": 1,
        "total_bytes": len(content),
        "files": [
            {
                "slot": slot,
                "name": filename,
                "media_type": media_type,
                "size_bytes": len(content),
                "sha256": hashlib.sha256(content).hexdigest(),
            }
        ],
    }
    (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


def test_recipe_model_display_and_qualification_contract() -> None:
    recipe = read_recipe(SLUG)
    model = read_model("unirig")
    display = read_recipe_display(SLUG)
    qual = json.loads(QUALIFICATION.read_text(encoding="utf-8"))
    assert recipe.identity.slug == SLUG
    assert recipe.settings.kind == "job"
    assert recipe.interfaces[0].adapter == "mesh-job"
    assert set(recipe.settings.knobs) == {"seed", "voxel_grid", "num_beams"}
    assert model.identity.publisher == "vast-ai"
    assert model.identity.slug == "unirig"
    assert display.component_bindings == []
    assert qual["id"] == f"vonk-forge/{SLUG}"
    assert qual["recipes"]["interface"] == "mesh-job"
    assert any(
        item["kind"] == "glb-structure" and item["profile"] == "skinned"
        for item in qual["recipes"]["assertions"]
    )


def test_arguments_validation(adapter: Any, tmp_path: Path) -> None:
    args = adapter._arguments(
        [
            "--output-mime",
            "model/gltf-binary",
            "--seed",
            "42",
            "--voxel-grid",
            "96",
            "--num-beams",
            "15",
            "--output-dir",
            str(tmp_path),
        ]
    )
    assert args.stage == "orchestrate"
    assert args.seed == 42
    assert args.voxel_grid == 96
    assert args.num_beams == 15
    with pytest.raises(SystemExit):
        adapter._arguments(
            ["--output-mime", "model/obj", "--output-dir", str(tmp_path)]
        )
    with pytest.raises(SystemExit):
        adapter._arguments(["--seed", "-1", "--output-dir", str(tmp_path)])
    with pytest.raises(SystemExit):
        adapter._arguments(["--voxel-grid", "16", "--output-dir", str(tmp_path)])
    with pytest.raises(SystemExit):
        adapter._arguments(["--num-beams", "0", "--output-dir", str(tmp_path)])
    with pytest.raises(SystemExit):
        adapter._arguments(["--num-beams", "16", "--output-dir", str(tmp_path)])
    with pytest.raises(SystemExit):
        adapter._arguments(["--output-mime", "model/gltf-binary"])


def test_load_input_path_accepts_glb_and_obj_and_rejects_bad(
    adapter: Any, tmp_path: Path
) -> None:
    glb_dir = tmp_path / "glb"
    _write_manifest(glb_dir, "in.glb", "model/gltf-binary", FIXTURE.read_bytes())
    assert adapter.load_input_path(glb_dir) == glb_dir / "in.glb"

    obj_dir = tmp_path / "obj"
    _write_manifest(
        obj_dir, "in.obj", "model/obj", b"v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n"
    )
    assert adapter.load_input_path(obj_dir) == obj_dir / "in.obj"

    extra_dir = tmp_path / "extra"
    _write_manifest(extra_dir, "in.obj", "model/obj", b"v 0 0 0\n")
    (extra_dir / "unexpected.bin").write_bytes(b"x")
    with pytest.raises(SystemExit):
        adapter.load_input_path(extra_dir)


def test_all_shims_register_modules_with_spec(
    adapter: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    shim_names = (
        "lightning",
        "lightning.pytorch",
        "torch_scatter",
        "torch_cluster",
        "flash_attn",
        "flash_attn.modules",
        "flash_attn.modules.mha",
        "spconv",
        "spconv.pytorch",
        "spconv.pytorch.modules",
    )
    for mod_name in shim_names:
        monkeypatch.delitem(sys.modules, mod_name, raising=False)
    adapter.install_all_shims()
    for mod_name in shim_names:
        mod = sys.modules[mod_name]
        assert mod.__spec__ is not None
        assert mod.__spec__.name == mod_name
    assert hasattr(sys.modules["lightning.pytorch"], "LightningModule")
    assert hasattr(sys.modules["torch_scatter"], "segment_csr")
    assert hasattr(sys.modules["torch_cluster"], "fps")
    assert hasattr(sys.modules["flash_attn"], "flash_attn_varlen_qkvpacked_func")
    assert hasattr(sys.modules["flash_attn.modules.mha"], "MHA")
    assert hasattr(sys.modules["spconv.pytorch"], "SparseConvTensor")
    assert hasattr(sys.modules["spconv.pytorch"], "SubMConv3d")
    assert hasattr(sys.modules["spconv.pytorch.modules"], "is_spconv_module")


def test_checkpoint_safe_globals_contracts(adapter: Any) -> None:
    assert adapter._skeleton_checkpoint_globals() == [OrderedDict]
    assert adapter._skin_checkpoint_globals() == [
        OrderedDict,
        (OrderedDict, "box.box.Box"),
    ]


def test_sanitize_skeleton_enforces_root_and_topological_order(adapter: Any) -> None:
    np: Any = importlib.import_module("numpy")
    joints = np.array([[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 1.0, 0.0]])
    tails = np.zeros((3, 3), dtype=np.float32)
    j, t, parents, names = adapter._sanitize_skeleton(
        joints, tails, [5, 2, 1], ["root", "spine"]
    )
    assert j.shape == (3, 3)
    assert t.shape == (3, 3)
    assert parents.tolist() == [-1, 0, 1]
    assert names == ["root", "spine", "bone_2"]

    with pytest.raises(SystemExit):
        adapter._sanitize_skeleton(np.zeros((0, 3)), np.zeros((0, 3)), [], [])


def test_voxelize_mesh_numpy_fills_interior(adapter: Any) -> None:
    np: Any = importlib.import_module("numpy")
    trimesh: Any = importlib.import_module("trimesh")
    box = trimesh.creation.box(extents=(1.0, 1.0, 1.0))
    coords = adapter.voxelize_mesh_numpy(box.vertices, box.faces, grid=16)
    assert coords.ndim == 2
    assert coords.shape[1] == 3
    assert coords.dtype == np.float32
    # Must contain both surface and interior origin voxel near (0, 0, 0).
    assert np.min(np.linalg.norm(coords, axis=1)) < 0.25


def test_reskin_and_transfer_produces_normalized_weights(
    adapter: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    np: Any = importlib.import_module("numpy")

    class _FakeTree:
        def __init__(self, pts: Any) -> None:
            self._pts = pts

        def query(self, query_pts: Any, k: int = 1, p: int = 2) -> tuple[Any, Any]:
            del p
            dists = np.linalg.norm(
                query_pts[:, None, :] - self._pts[None, :, :], axis=-1
            )
            order = np.argsort(dists, axis=1)[:, :k]
            return np.take_along_axis(dists, order, axis=1), order

    monkeypatch.setattr(adapter, "cKDTree", _FakeTree)
    verts = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32
    )
    faces = np.array([[0, 1, 2]], dtype=np.int64)
    parents = np.array([-1, 0], dtype=np.int64)
    sampled_skin = np.array([[0.8, 0.2], [0.3, 0.7], [0.0, 0.0]], dtype=np.float32)

    out = adapter._reskin_and_transfer(
        verts, verts, parents, faces, sampled_skin, nearest_samples=1
    )
    assert out.shape == (3, 2)
    assert np.isfinite(out).all()
    assert np.allclose(out.sum(axis=1), 1.0, atol=1e-5)


def test_export_rigged_glb_skeleton_root_and_top4(
    adapter: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    np: Any = importlib.import_module("numpy")
    trimesh: Any = importlib.import_module("trimesh")
    captured_skins: list[Any] = []
    captured_attributes: list[Any] = []

    class _Record:
        def __init__(self, **kwargs: Any) -> None:
            self.__dict__.update(kwargs)

    class _FakeGLTF2:
        def __init__(self, **kwargs: Any) -> None:
            captured_skins.extend(kwargs["skins"])
            for mesh in kwargs["meshes"]:
                captured_attributes.extend(
                    prim.attributes.__dict__ for prim in mesh.primitives
                )

        def set_binary_blob(self, _blob: bytes) -> None:
            pass

        def save_binary(self, _path: Path) -> None:
            pass

    for name in (
        "Accessor",
        "GltfAsset",
        "Attributes",
        "Buffer",
        "BufferView",
        "Mesh",
        "Node",
        "Primitive",
        "Scene",
        "Skin",
    ):
        monkeypatch.setattr(adapter, name, _Record)
    monkeypatch.setattr(adapter, "GLTF2", _FakeGLTF2)

    mesh = trimesh.creation.box(extents=(1.0, 1.0, 1.0))
    verts = np.asarray(mesh.vertices, dtype=np.float32)
    norms = np.asarray(mesh.vertex_normals, dtype=np.float32)
    faces = np.asarray(mesh.faces, dtype=np.uint32)
    names = ["j0", "j1", "j2", "j3", "j4"]
    joints = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.0, 0.25, 0.0],
            [0.0, 0.5, 0.0],
            [0.2, 0.7, 0.0],
            [0.4, 0.9, 0.0],
        ],
        dtype=np.float32,
    )
    weights = np.array([[0.1, 0.2, 0.3, 0.25, 0.15]] * len(verts), dtype=np.float32)

    j_u16, w_f32 = adapter._top_k_skin_influences(weights, len(names), joints, verts)
    assert j_u16.shape == (len(verts), 4)
    assert w_f32.shape == (len(verts), 4)
    assert np.allclose(w_f32.sum(axis=1), 1.0, atol=1e-5)

    adapter.export_rigged_glb(
        verts,
        norms,
        faces,
        names,
        joints,
        np.array([-1, 0, 1, 2, 3]),
        weights,
        tmp_path / "one.glb",
    )
    adapter.export_rigged_glb(
        verts,
        norms,
        faces,
        names,
        joints,
        np.array([-1, -1, 0, 1, 2]),
        weights,
        tmp_path / "two.glb",
    )
    assert captured_skins[0].skeleton == 1
    assert captured_skins[1].skeleton is None
    for attrs in captured_attributes:
        assert {"POSITION", "NORMAL", "JOINTS_0", "WEIGHTS_0"} <= set(attrs)

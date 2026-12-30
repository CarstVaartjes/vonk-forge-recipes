"""The Puppeteer adapter's job contract, RigNet parser, manifest checks, and CLI validation."""

from __future__ import annotations

import hashlib
import importlib
import importlib.util
import json
import sys
import types
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from repo_root import ROOT

from recipe_tooling.qualification.documents import recipe as read_recipe
from recipe_tooling.qualification.documents import recipe_display as read_recipe_display

RUNNER = ROOT / "adapters/three-d/puppeteer/run.py"
GLB_VALIDATION = ROOT / "adapters/_shared/glb_validation.py"
FIXTURE = ROOT / "qualification/fixtures/tiny.glb"
QUALIFICATION = ROOT / "qualification/recipes/puppeteer-pytorch-single.json"
SLUG = "puppeteer-pytorch-single"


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
    for optional in ("torch", "scipy", "scipy.spatial", "pygltflib"):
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
    sys.modules.pop("puppeteer_runner", None)
    return _load_module("puppeteer_runner", RUNNER)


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


def test_recipe_display_and_qualification_contract() -> None:
    recipe = read_recipe(SLUG)
    display = read_recipe_display(SLUG)
    qual = json.loads(QUALIFICATION.read_text(encoding="utf-8"))
    assert recipe.identity.slug == SLUG
    assert recipe.settings.kind == "job"
    assert recipe.interfaces[0].adapter == "mesh-job"
    assert set(recipe.settings.knobs) == {"seed", "marching_cubes"}
    assert display.component_bindings == ["michelangelo", "partfield"]
    assert not display.is_endpoint("michelangelo")
    assert not display.is_endpoint("partfield")
    assert display.is_endpoint("primary")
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
            "0",
            "--marching-cubes",
            "true",
            "--output-dir",
            str(tmp_path),
        ]
    )
    assert args.stage == "orchestrate"
    assert args.marching_cubes == "true"
    with pytest.raises(SystemExit):
        adapter._arguments(
            ["--output-mime", "model/obj", "--output-dir", str(tmp_path)]
        )
    with pytest.raises(SystemExit):
        adapter._arguments(["--seed", "-1", "--output-dir", str(tmp_path)])


def test_parse_rig_txt(adapter: Any, tmp_path: Path) -> None:
    rig = tmp_path / "asset.txt"
    rig.write_text(
        "joints j0 0.0 0.0 0.0\n"
        "joints j1 0.0 0.5 0.0\n"
        "joints j2 0.2 1.0 0.0\n"
        "root j0\n"
        "hier j0 j1\n"
        "hier j1 j2\n",
        encoding="utf-8",
    )
    names, positions, parents = adapter.parse_rig_txt(rig)
    assert names == ["j0", "j1", "j2"]
    assert positions.shape == (3, 3)
    assert parents.tolist() == [-1, 0, 1]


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


def test_stubs_register_unused_runtime_imports(
    adapter: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    for mod_name in (
        "data_utils.pyrender_wrapper",
        "boto3",
        "h5py",
        "plyfile",
        "third_partys.PartField.partfield.dataloader",
    ):
        monkeypatch.delitem(sys.modules, mod_name, raising=False)
    adapter.install_skeleton_stubs()
    adapter.install_partfield_stubs()
    assert hasattr(sys.modules["data_utils.pyrender_wrapper"], "PyRenderWrapper")
    assert "boto3" in sys.modules
    assert "h5py" in sys.modules
    assert hasattr(sys.modules["plyfile"], "PlyData")
    assert hasattr(sys.modules["plyfile"], "PlyElement")
    assert hasattr(
        sys.modules["third_partys.PartField.partfield.dataloader"], "Demo_Dataset"
    )


def test_export_rigged_glb_skeleton_root_handling(
    adapter: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    np: Any = importlib.import_module("numpy")
    trimesh: Any = importlib.import_module("trimesh")
    captured_skins: list[Any] = []

    class _Record:
        def __init__(self, **kwargs: Any) -> None:
            self.__dict__.update(kwargs)

    class _FakeGLTF2:
        def __init__(self, **kwargs: Any) -> None:
            captured_skins.extend(kwargs["skins"])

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
    faces = np.asarray(mesh.faces, dtype=np.uint32)
    names = ["joint0", "joint1"]
    joints = np.array([[0.0, 0.0, 0.0], [0.0, 0.5, 0.0]], dtype=np.float32)
    weights = np.full((len(verts), 2), 0.5, dtype=np.float32)

    adapter.export_rigged_glb(
        verts, faces, names, joints, np.array([-1, 0]), weights, tmp_path / "one.glb"
    )
    adapter.export_rigged_glb(
        verts, faces, names, joints, np.array([-1, -1]), weights, tmp_path / "two.glb"
    )
    assert captured_skins[0].skeleton == 1
    assert captured_skins[1].skeleton is None

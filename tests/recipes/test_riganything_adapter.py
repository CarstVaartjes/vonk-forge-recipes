"""The RigAnything adapter's job contract, sampling, manifest checks, and CLI validation."""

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

np: Any = importlib.import_module("numpy")
trimesh: Any = importlib.import_module("trimesh")

RUNNER = ROOT / "adapters/three-d/riganything/run.py"
GLB_VALIDATION = ROOT / "adapters/_shared/glb_validation.py"
FIXTURE = ROOT / "qualification/fixtures/tiny.glb"
QUALIFICATION = ROOT / "qualification/recipes/riganything-pytorch-single.json"
SLUG = "riganything-pytorch-single"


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
    for optional in (
        "torch",
        "torch.nn",
        "torch.nn.functional",
        "yaml",
        "easydict",
        "pygltflib",
    ):
        if optional not in sys.modules:
            stub: Any = types.ModuleType(optional)
            if optional == "easydict":
                stub.EasyDict = dict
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
    sys.modules.pop("riganything_runner", None)
    return _load_module("riganything_runner", RUNNER)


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
    assert "seed" in recipe.settings.knobs
    assert recipe.settings.knobs["seed"].value == 777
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
            "--model",
            str(tmp_path),
            "--seed",
            "777",
            "--output-dir",
            str(tmp_path),
        ]
    )
    assert args.seed == 777
    with pytest.raises(SystemExit):
        adapter._arguments(
            [
                "--output-mime",
                "model/obj",
                "--model",
                str(tmp_path),
                "--seed",
                "0",
                "--output-dir",
                str(tmp_path),
            ]
        )
    with pytest.raises(SystemExit):
        adapter._arguments(
            [
                "--output-mime",
                "model/gltf-binary",
                "--model",
                str(tmp_path),
                "--seed",
                "-1",
                "--output-dir",
                str(tmp_path),
            ]
        )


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

    bad_slot = tmp_path / "bad_slot"
    _write_manifest(bad_slot, "in.obj", "model/obj", b"v 0 0 0\n", slot="image")
    with pytest.raises(SystemExit):
        adapter.load_input_path(bad_slot)


def test_sample_pointcloud_passes_seed_and_normalizes(
    adapter: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    mesh = trimesh.creation.box(extents=(1.0, 2.0, 0.5))
    seen_seeds: list[int] = []

    def fake_even(target: Any, count: int, seed: int | None = None) -> Any:
        assert seed is not None
        seen_seeds.append(seed)
        return trimesh.sample.sample_surface(target, count, seed=seed)

    monkeypatch.setattr(trimesh.sample, "sample_surface_even", fake_even)
    p1, n1, c1, s1 = adapter.sample_pointcloud(mesh, 128, np.random.default_rng(777))
    p2, n2, c2, s2 = adapter.sample_pointcloud(mesh, 128, np.random.default_rng(777))
    assert seen_seeds[0] == seen_seeds[1]
    assert p1.shape == (128, 3)
    assert n1.shape == (128, 3)
    np.testing.assert_allclose(p1, p2)
    np.testing.assert_allclose(n1, n2)
    np.testing.assert_allclose(c1, c2)
    assert s1 == pytest.approx(s2)
    assert float(np.max(np.abs(p1))) <= 1.0001
    np.testing.assert_allclose(np.linalg.norm(n1, axis=1), 1.0, atol=1e-5)


def test_smooth_weights_and_sanitize_parents(adapter: Any) -> None:
    mesh = trimesh.creation.box(extents=(1.0, 1.0, 1.0))
    weights = np.zeros((len(mesh.vertices), 2), dtype=np.float32)
    weights[:, 0] = 1.0
    smoothed = adapter.smooth_weights_per_vertex(mesh, weights, iterations=2)
    np.testing.assert_allclose(smoothed.sum(axis=1), 1.0, atol=1e-5)
    assert adapter._sanitize_parents(np.array([0, 0, 1, 99, 2])).tolist() == [
        -1,
        0,
        1,
        -1,
        2,
    ]


def test_export_rigged_glb_skeleton_root_handling(
    adapter: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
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
    joints = np.array([[0.0, 0.0, 0.0], [0.0, 0.5, 0.0]], dtype=np.float32)
    weights = np.full((len(verts), 2), 0.5, dtype=np.float32)

    adapter.export_rigged_glb(
        verts, faces, joints, np.array([0, 0]), weights, tmp_path / "one.glb"
    )
    adapter.export_rigged_glb(
        verts, faces, joints, np.array([0, 1]), weights, tmp_path / "two.glb"
    )
    assert captured_skins[0].skeleton == 1
    assert captured_skins[1].skeleton is None

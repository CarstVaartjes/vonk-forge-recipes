"""The Puppeteer adapter's job contract, RigNet parser, manifest checks, and CLI validation."""

from __future__ import annotations

import hashlib
import importlib
import importlib.util
import json
import sys
import types
from argparse import Namespace
from collections import OrderedDict
from contextlib import contextmanager, nullcontext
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


def _install_fake_omegaconf(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    classes = {
        "ContainerMetadata": type("ContainerMetadata", (), {}),
        "Metadata": type("Metadata", (), {}),
        "DictConfig": type("DictConfig", (), {}),
        "ListConfig": type("ListConfig", (), {}),
        "AnyNode": type("AnyNode", (), {}),
    }
    pkg = types.ModuleType("omegaconf")
    base = types.ModuleType("omegaconf.base")
    base.ContainerMetadata = classes["ContainerMetadata"]  # type: ignore[attr-defined]
    base.Metadata = classes["Metadata"]  # type: ignore[attr-defined]
    dictconfig = types.ModuleType("omegaconf.dictconfig")
    dictconfig.DictConfig = classes["DictConfig"]  # type: ignore[attr-defined]
    listconfig = types.ModuleType("omegaconf.listconfig")
    listconfig.ListConfig = classes["ListConfig"]  # type: ignore[attr-defined]
    nodes = types.ModuleType("omegaconf.nodes")
    nodes.AnyNode = classes["AnyNode"]  # type: ignore[attr-defined]
    for name, module in (
        ("omegaconf", pkg),
        ("omegaconf.base", base),
        ("omegaconf.dictconfig", dictconfig),
        ("omegaconf.listconfig", listconfig),
        ("omegaconf.nodes", nodes),
    ):
        monkeypatch.setitem(sys.modules, name, module)
    return classes


def test_checkpoint_safe_globals_contracts(
    adapter: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Real PyTorch WeightsUnpickler round-trips run in the Dockerfile build smoke."""
    np: Any = importlib.import_module("numpy")
    oc = _install_fake_omegaconf(monkeypatch)

    assert adapter._skeleton_skinning_checkpoint_globals() == [Namespace]
    assert adapter._partfield_checkpoint_globals() == [
        (OrderedDict, "yacs.config.CfgNode")
    ]
    for args in ((), (None,), (list,)):
        result = adapter._defaultdict_standin(*args)
        assert type(result) is OrderedDict
    michelangelo = adapter._michelangelo_checkpoint_globals()
    scalar_fn = np.float64(0).__reduce__()[0]
    assert michelangelo == [
        (adapter._defaultdict_standin, "collections.defaultdict"),
        dict,
        list,
        int,
        np.dtype,
        type(np.dtype("float64")),
        (scalar_fn, "numpy.core.multiarray.scalar"),
        oc["ContainerMetadata"],
        oc["Metadata"],
        oc["DictConfig"],
        oc["ListConfig"],
        oc["AnyNode"],
        (Any, "typing.Any"),
    ]


def test_stages_scope_safe_globals_around_model_init_and_loads(
    adapter: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    np: Any = importlib.import_module("numpy")
    oc = _install_fake_omegaconf(monkeypatch)
    events: list[tuple[str, Any, list[Any]]] = []
    active: list[Any] = []

    @contextmanager
    def _safe_globals(globs: list[Any]) -> Any:
        active.extend(globs)
        try:
            yield
        finally:
            del active[-len(globs) :]

    def _fake_load(path: Path, map_location: str, weights_only: bool) -> dict[str, Any]:
        assert map_location == "cpu"
        assert weights_only is True
        events.append(("load", path, list(active)))
        return {"model": {}, "state_dict": {}}

    fake_torch = types.SimpleNamespace(
        serialization=types.SimpleNamespace(safe_globals=_safe_globals),
        manual_seed=lambda _s: None,
        load=_fake_load,
        float16="float16",
        from_numpy=lambda a: types.SimpleNamespace(
            unsqueeze=lambda _d: types.SimpleNamespace(cuda=lambda: a)
        ),
        no_grad=nullcontext,
        autocast=lambda **_kw: nullcontext(),
    )
    monkeypatch.setattr(adapter, "torch", fake_torch)
    monkeypatch.setattr(adapter, "SOURCE_ROOT", tmp_path)
    monkeypatch.setattr(adapter.os, "chdir", lambda _p: None)
    (tmp_path / "skeleton").mkdir()
    (tmp_path / "skinning").mkdir()
    skel_ckpt = tmp_path / "skel.pth"
    skin_ckpt = tmp_path / "skin.pth"
    pf_ckpt = tmp_path / "partfield.ckpt"
    for p in (skel_ckpt, skin_ckpt, pf_ckpt):
        p.write_bytes(b"ckpt")
    monkeypatch.setattr(adapter, "SKELETON_CKPT", skel_ckpt)
    monkeypatch.setattr(adapter, "SKINNING_CKPT", skin_ckpt)
    monkeypatch.setattr(adapter, "PARTFIELD_CKPT", pf_ckpt)

    class _FakeModel:
        def __init__(self, label: str) -> None:
            events.append(("init", label, list(active)))
            self.point_embed = types.SimpleNamespace(
                model=types.SimpleNamespace(load_state_dict=lambda _s: None)
            )

        def cuda(self) -> _FakeModel:
            return self

        def load_state_dict(self, _s: Any) -> None:
            pass

        def eval(self) -> _FakeModel:
            return self

        def generate(self, _batch: Any) -> list[Any]:
            return [
                types.SimpleNamespace(
                    cpu=lambda: types.SimpleNamespace(numpy=lambda: np.zeros((1, 2, 3)))
                )
            ]

        def __call__(self, *_a: Any, **_kw: Any) -> Any:
            return [
                types.SimpleNamespace(
                    cpu=lambda: types.SimpleNamespace(
                        numpy=lambda: np.ones((4, 2), dtype=np.float32)
                    )
                )
            ]

    def _register(name: str, **attrs: Any) -> None:
        parts = name.split(".")
        for i in range(1, len(parts)):
            pkg_name = ".".join(parts[:i])
            if pkg_name not in sys.modules:
                pkg = types.ModuleType(pkg_name)
                pkg.__path__ = []
                monkeypatch.setitem(sys.modules, pkg_name, pkg)
        mod = types.ModuleType(name)
        for k, v in attrs.items():
            setattr(mod, k, v)
        monkeypatch.setitem(sys.modules, name, mod)
        if len(parts) > 1:
            setattr(sys.modules[".".join(parts[:-1])], parts[-1], mod)

    _register(
        "data_utils.save_npz",
        normalize_to_unit_cube=lambda pts, scale_factor: (pts, np.zeros(3), 1.0),
    )
    _register(
        "skeleton_models.skeletongen",
        SkeletonGPT=lambda _ns: _FakeModel("SkeletonGPT"),
    )
    _register(
        "utils.mesh_to_pc",
        MeshProcessor=types.SimpleNamespace(
            convert_meshes_to_point_clouds=lambda *_a, **_kw: [
                np.zeros((8, 6), dtype=np.float32)
            ]
        ),
    )
    _register(
        "utils.save_utils",
        pred_joints_and_bones=lambda _x: (np.zeros((2, 3)), np.array([[0, 1]])),
        merge_duplicate_joints_and_fix_bones=lambda j, b: (j, b),
        save_skeleton_to_txt_joint=lambda *_a: None,
    )
    monkeypatch.setattr(adapter.trimesh, "load", lambda *_a, **_kw: object())

    adapter._run_skeleton_stage(tmp_path / "m.obj", tmp_path / "r.txt", 0, True)

    class _FakeTensor:
        def __init__(self, arr: Any) -> None:
            self._arr = arr
            self.shape = arr.shape

        def numpy(self) -> Any:
            return self._arr

        def __getitem__(self, item: Any) -> _FakeTensor:
            return _FakeTensor(self._arr[item])

        def unsqueeze(self, _d: int) -> _FakeTensor:
            return self

        def cuda(self) -> _FakeTensor:
            return self

    sample = (
        _FakeTensor(np.zeros((4, 6), dtype=np.float32)),
        _FakeTensor(np.zeros((4, 6), dtype=np.float32)),
        _FakeTensor(np.zeros((2, 3), dtype=np.float32)),
        _FakeTensor(np.array([True, True])),
        _FakeTensor(np.zeros((2, 2), dtype=np.float32)),
        _FakeTensor(np.zeros((4, 3), dtype=np.float32)),
        "asset",
        _FakeTensor(np.zeros((0, 2), dtype=np.int64)),
    )
    _register(
        "skinning_models.models",
        SkinningNetStacked=lambda _ns: _FakeModel("SkinningNetStacked"),
    )
    _register("utils.skin_data", SkinData=lambda *_a, **_kw: [sample])
    _register("utils.util", post_filter=lambda s, *_a, **_kw: s)
    monkeypatch.setattr(
        adapter,
        "cKDTree",
        lambda _pts: types.SimpleNamespace(
            query=lambda verts: (np.zeros(len(verts)), np.arange(len(verts)))
        ),
    )

    skin_out = tmp_path / "skin.npy"
    adapter._run_skinning_stage(tmp_path / "m.obj", tmp_path / "r.txt", skin_out, 0)
    assert skin_out.is_file()

    expected_miche = adapter._michelangelo_checkpoint_globals()
    expected_pf = [(OrderedDict, "yacs.config.CfgNode")]
    expected_skel = [Namespace]
    assert events == [
        ("init", "SkeletonGPT", expected_miche),
        ("load", skel_ckpt, expected_skel),
        ("init", "SkinningNetStacked", expected_miche + expected_pf),
        ("load", pf_ckpt, expected_pf),
        ("load", skin_ckpt, expected_skel),
    ]
    assert oc["DictConfig"] in expected_miche

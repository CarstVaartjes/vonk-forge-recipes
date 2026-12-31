"""Behaviour tests for the PartUV mesh-job adapter."""

from __future__ import annotations

import importlib
import importlib.util
import json
import struct
import sys
import types
from collections import OrderedDict
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

import numpy as np
import pytest
from repo_root import ROOT

ADAPTER_DIR = ROOT / "adapters" / "three-d" / "partuv"
SHARED_DIR = ROOT / "adapters" / "_shared"
RECIPE_PATH = ROOT / "recipes" / "partuv-pytorch-single.json"


def _load_module(name: str, path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _load_run_module() -> ModuleType:
    # Stub container-only packages (trimesh, glb_validation, vonk_agent_protocol)
    # so the adapter logic tests run in the lightweight producer environment.
    fake_trimesh = ModuleType("trimesh")
    fake_yaml = ModuleType("yaml")

    def _safe_dump(obj: object, *, sort_keys: bool = False) -> str:
        return json.dumps(obj, sort_keys=sort_keys)

    setattr(fake_yaml, "safe_dump", _safe_dump)  # noqa: B010
    fake_protocol = ModuleType("vonk_agent_protocol")
    fake_job_inputs = ModuleType("vonk_agent_protocol.job_inputs")

    class _Manifest:
        def __init__(self, files: list[types.SimpleNamespace]) -> None:
            self.files = files

        @classmethod
        def model_validate_json(cls, raw: bytes) -> _Manifest:
            data = json.loads(raw.decode("utf-8"))
            files = [types.SimpleNamespace(**item) for item in data["files"]]
            return cls(files)

    fake_job_inputs.RecipeJobInputManifest = _Manifest  # type: ignore[attr-defined]
    fake_protocol.job_inputs = fake_job_inputs  # type: ignore[attr-defined]

    if str(SHARED_DIR) not in sys.path:
        sys.path.insert(0, str(SHARED_DIR))
    with patch.dict(
        sys.modules,
        {
            "trimesh": fake_trimesh,
            "yaml": fake_yaml,
            "vonk_agent_protocol": fake_protocol,
            "vonk_agent_protocol.job_inputs": fake_job_inputs,
        },
    ):
        return _load_module("partuv_run_test", ADAPTER_DIR / "run.py")


def test_arguments_validation(tmp_path: Path) -> None:
    run = _load_run_module()
    args = run._arguments(
        [
            "--entrypoint",
            "/opt/vonk/source/run.py",
            "--output-mime",
            "model/gltf-binary",
            "--threshold",
            "1.25",
            "--method",
            "abf",
            "--seed",
            "42",
            "--output-dir",
            str(tmp_path),
        ]
    )
    assert args.threshold == 1.25
    assert args.method == "abf"
    assert args.seed == 42

    for bad_flag, bad_value in [
        ("--entrypoint", "/wrong.py"),
        ("--output-mime", "model/obj"),
        ("--threshold", "0.5"),
        ("--threshold", "5.0"),
        ("--method", "invalid"),
        ("--seed", "-1"),
    ]:
        argv = [
            "--entrypoint",
            "/opt/vonk/source/run.py",
            "--output-mime",
            "model/gltf-binary",
            "--threshold",
            "1.25",
            "--method",
            "abf",
            "--seed",
            "42",
            "--output-dir",
            str(tmp_path),
        ]
        idx = argv.index(bad_flag)
        argv[idx + 1] = bad_value
        with pytest.raises(SystemExit):
            run._arguments(argv)


def test_load_input_path_validates_manifest(tmp_path: Path) -> None:
    run = _load_run_module()
    mesh = tmp_path / "input.glb"
    mesh.write_bytes(b"glTF" + b"\x00" * 16)
    manifest = {
        "files": [
            {
                "name": "input.glb",
                "slot": "mesh",
                "size_bytes": mesh.stat().st_size,
                "media_type": "model/gltf-binary",
            }
        ]
    }
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    assert run.load_input_path(tmp_path) == mesh

    # Extra unexpected file is refused.
    (tmp_path / "extra.bin").write_bytes(b"x")
    with pytest.raises(SystemExit, match="do not match"):
        run.load_input_path(tmp_path)
    (tmp_path / "extra.bin").unlink()

    # Wrong media type for extension is refused.
    manifest["files"][0]["media_type"] = "model/obj"
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(SystemExit, match="media type"):
        run.load_input_path(tmp_path)


def test_write_runtime_config(tmp_path: Path) -> None:
    run = _load_run_module()
    cfg_path = run.write_runtime_config(
        tmp_path / "config.yaml", threshold=1.6, method="lscm"
    )
    data = json.loads(cfg_path.read_text(encoding="utf-8"))
    assert data["pipeline"]["threshold"] == 1.6
    assert data["pipeline"]["checkNon2Manifold"] is False
    assert data["unwrap"]["method"] == "lscm"
    assert data["unwrap"]["pamo"] is True


def test_glb_has_texcoord0(tmp_path: Path) -> None:
    run = _load_run_module()

    def _write_glb(name: str, attrs: dict[str, int]) -> Path:
        doc = {"meshes": [{"primitives": [{"attributes": attrs}]}]}
        chunk = json.dumps(doc).encode("utf-8")
        chunk += b" " * ((4 - len(chunk) % 4) % 4)
        header = struct.pack("<III", 0x46546C67, 2, 20 + len(chunk))
        chunk_hdr = struct.pack("<II", len(chunk), 0x4E4F534A)
        out = tmp_path / name
        out.write_bytes(header + chunk_hdr + chunk)
        return out

    with_uv = _write_glb("with_uv.glb", {"POSITION": 0, "TEXCOORD_0": 1})
    without_uv = _write_glb("without_uv.glb", {"POSITION": 0})
    assert run.glb_has_texcoord0(with_uv) is True
    assert run.glb_has_texcoord0(without_uv) is False


def test_prepare_upstream_patches_expected_anchors(tmp_path: Path) -> None:
    prep = _load_module(
        "partuv_prepare_upstream_test", ADAPTER_DIR / "patches" / "prepare_upstream.py"
    )
    (tmp_path / "src" / "triangle_intersection").mkdir(parents=True)
    pvcnn = (
        tmp_path
        / "preprocess_utils"
        / "partfield_official"
        / "partfield"
        / "model"
        / "PVCNN"
    )
    pvcnn.mkdir(parents=True)

    (tmp_path / "pyproject.toml").write_text(
        "[tool.scikit-build]\ncmake.verbose = true\n",
        encoding="utf-8",
    )
    (tmp_path / "CMakeLists.txt").write_text(
        "set(CMAKE_CUDA_ARCHITECTURES 80 89 90 120)\n"
        "set(CMAKE_CUDA_STANDARD 14)\n"
        'set(CMAKE_CXX_FLAGS_RELEASE "${CMAKE_CXX_FLAGS_RELEASE} -ffast-math -mfpmath=sse -Ofast -fno-omit-frame-pointer -march=native")\n',
        encoding="utf-8",
    )
    (tmp_path / "src" / "triangle_intersection" / "CMakeLists.txt").write_text(
        'find_package(easy_profiler REQUIRED\n    HINTS "${CMAKE_CURRENT_SOURCE_DIR}/extern/easy_profiler/lib/cmake/easy_profiler"\n)\n',
        encoding="utf-8",
    )
    (pvcnn / "conv_pointnet.py").write_text(
        "try:\n    from torch_scatter import scatter_mean, scatter_max\nexcept ImportError:\n    pass\n",
        encoding="utf-8",
    )
    (pvcnn / "encoder_pc.py").write_text(
        "from torch_scatter import scatter_mean #, scatter_max\n",
        encoding="utf-8",
    )
    (tmp_path / "preprocess_utils" / "partfield_official" / "run_PF.py").write_text(
        "        ckpt = torch.load(checkpoint_path, map_location=device,weights_only=False)\n",
        encoding="utf-8",
    )

    prep.patch_partuv(tmp_path)

    assert "build.verbose = true" in (tmp_path / "pyproject.toml").read_text(
        encoding="utf-8"
    )
    cmake = (tmp_path / "CMakeLists.txt").read_text(encoding="utf-8")
    assert "CMAKE_CUDA_ARCHITECTURES 120" in cmake
    assert "CMAKE_CUDA_STANDARD 17" in cmake
    assert "-mfpmath=sse" not in cmake
    assert "CMAKE_SOURCE_DIR" in (
        tmp_path / "src" / "triangle_intersection" / "CMakeLists.txt"
    ).read_text(encoding="utf-8")
    conv_text = (pvcnn / "conv_pointnet.py").read_text(encoding="utf-8")
    assert "from torch_scatter" not in conv_text
    assert "def scatter_mean" in conv_text
    assert "def scatter_max" in conv_text
    enc_text = (pvcnn / "encoder_pc.py").read_text(encoding="utf-8")
    assert "from torch_scatter" not in enc_text
    assert "def scatter_mean" in enc_text
    run_pf_text = (
        tmp_path / "preprocess_utils" / "partfield_official" / "run_PF.py"
    ).read_text(encoding="utf-8")
    assert "weights_only=False" not in run_pf_text
    assert "weights_only=True" in run_pf_text

    # Re-running fails loudly because anchors are already replaced.
    with pytest.raises(SystemExit):
        prep.patch_partuv(tmp_path)


def test_scatter_shim_matches_expected_semantics(tmp_path: Path) -> None:
    prep = _load_module(
        "partuv_prepare_upstream_shim_test",
        ADAPTER_DIR / "patches" / "prepare_upstream.py",
    )
    shim_file = tmp_path / "scatter_shim.py"
    shim_file.write_text(prep.SCATTER_SHIM, encoding="utf-8")
    shim = _load_module("partuv_scatter_shim_test", shim_file)
    scatter_mean = shim.scatter_mean
    scatter_max = shim.scatter_max

    # Minimal array fake implementing new_zeros and scatter_reduce to verify
    # empty-bin preservation and return shapes without requiring torch in CI.
    class _FakeTensor:
        def __init__(self, data: np.ndarray) -> None:
            self.data = data

        @property
        def shape(self) -> tuple[int, ...]:
            return self.data.shape

        def new_zeros(self, size: list[int]) -> _FakeTensor:
            return _FakeTensor(np.zeros(size, dtype=self.data.dtype))

        def expand_as(self, other: _FakeTensor) -> _FakeTensor:
            return _FakeTensor(np.broadcast_to(self.data, other.data.shape).copy())

        def scatter_reduce(
            self,
            dim: int,
            index: _FakeTensor,
            src: _FakeTensor,
            *,
            reduce: str,
            include_self: bool,
        ) -> _FakeTensor:
            assert include_self is False
            out = self.data.copy()
            assert dim == -1
            for b in range(src.data.shape[0]):
                for c in range(src.data.shape[1]):
                    buckets: dict[int, list[float]] = {}
                    for n in range(src.data.shape[2]):
                        k = int(index.data[b, c, n])
                        buckets.setdefault(k, []).append(float(src.data[b, c, n]))
                    for k, vals in buckets.items():
                        out[b, c, k] = (
                            sum(vals) / len(vals) if reduce == "mean" else max(vals)
                        )
            return _FakeTensor(out)

    src = _FakeTensor(np.array([[[1.0, 3.0, 10.0], [2.0, 6.0, 20.0]]]))
    idx = _FakeTensor(np.array([[[0, 0, 2]]]))
    mean_out = scatter_mean(src, idx, dim_size=4)
    np.testing.assert_allclose(
        mean_out.data, np.array([[[2.0, 0.0, 10.0, 0.0], [4.0, 0.0, 20.0, 0.0]]])
    )
    max_val, max_arg = scatter_max(src, idx, dim_size=4)
    assert max_arg is None
    np.testing.assert_allclose(
        max_val.data, np.array([[[3.0, 0.0, 10.0, 0.0], [6.0, 0.0, 20.0, 0.0]]])
    )


def test_recipe_matches_dockerfile_pins() -> None:
    recipe = json.loads(RECIPE_PATH.read_text(encoding="utf-8"))
    dockerfile = (ADAPTER_DIR / "Dockerfile").read_text(encoding="utf-8")
    source_ref = recipe["provenance"]["source_reference"]
    commit = source_ref.rsplit("/", 1)[-1]
    assert commit in dockerfile
    assert recipe["execution"]["build"]["base_image"]["digest"] in dockerfile
    assert "scan-sm121.py" in dockerfile


def test_recipe_arguments_match_adapter_parser(tmp_path: Path) -> None:
    run = _load_run_module()
    recipe = json.loads(RECIPE_PATH.read_text(encoding="utf-8"))
    knobs = recipe["settings"]["knobs"]
    arguments = {item["name"]: item for item in recipe["runtime"]["arguments"]}
    assert set(arguments) == {"entrypoint", "output-mime", *knobs}
    assert arguments["entrypoint"]["value"] == run.ENTRYPOINT
    assert arguments["output-mime"]["value"] == run.OUTPUT_MIME
    argv: list[str] = []
    for item in recipe["runtime"]["arguments"]:
        value = (
            knobs[item["setting"]]["value"]
            if item["setting"] is not None
            else item["value"]
        )
        argv.extend([f"--{item['name']}", str(value)])
    argv.extend(["--output-dir", str(tmp_path)])
    args = run._arguments(argv)
    assert args.entrypoint == run.ENTRYPOINT
    assert args.output_mime == run.OUTPUT_MIME
    assert args.threshold == knobs["threshold"]["value"]
    assert args.method == knobs["method"]["value"]
    assert args.seed == knobs["seed"]["value"]
    assert args.output_dir == tmp_path


def test_checkpoint_globals_maps_cfgnode_to_ordered_dict() -> None:
    """Real PyTorch WeightsUnpickler round-trip runs in the Dockerfile build smoke."""
    run = _load_run_module()
    assert [(OrderedDict, "yacs.config.CfgNode")] == run.CHECKPOINT_GLOBALS


def _load_run_module_with_real_trimesh() -> ModuleType:
    fake_yaml = ModuleType("yaml")
    setattr(fake_yaml, "safe_dump", json.dumps)  # noqa: B010
    fake_protocol = ModuleType("vonk_agent_protocol")
    fake_job_inputs = ModuleType("vonk_agent_protocol.job_inputs")
    fake_job_inputs.RecipeJobInputManifest = object  # type: ignore[attr-defined]
    fake_protocol.job_inputs = fake_job_inputs  # type: ignore[attr-defined]
    if str(SHARED_DIR) not in sys.path:
        sys.path.insert(0, str(SHARED_DIR))
    with patch.dict(
        sys.modules,
        {
            "yaml": fake_yaml,
            "vonk_agent_protocol": fake_protocol,
            "vonk_agent_protocol.job_inputs": fake_job_inputs,
        },
    ):
        return _load_module("partuv_run_trimesh_test", ADAPTER_DIR / "run.py")


def test_export_packed_glb_omits_dummy_texture_and_passes_validation(
    tmp_path: Path,
) -> None:
    """OBJ+MTL+PNG -> GLB export preserves TEXCOORD_0 without embedding a dummy PNG."""
    trimesh = importlib.import_module("trimesh")
    image_module = importlib.import_module("PIL.Image")
    run = _load_run_module_with_real_trimesh()
    glb_validation = importlib.import_module("glb_validation")

    # Reproduce the OBJ+MTL+PNG sidecar produced by an untextured TextureVisuals export.
    png = tmp_path / "material_0.png"
    image_module.new("RGBA", (2, 2), (255, 255, 255, 255)).save(png)
    (tmp_path / "material.mtl").write_text(
        "newmtl material_0\nmap_Kd material_0.png\n",
        encoding="utf-8",
    )
    packed_obj = tmp_path / "final_packed.obj"
    packed_obj.write_text(
        "mtllib material.mtl\n"
        "usemtl material_0\n"
        "v 0.0 0.0 0.0\n"
        "v 1.0 0.0 0.0\n"
        "v 0.0 1.0 0.0\n"
        "vt 0.1 0.2\n"
        "vt 0.9 0.2\n"
        "vt 0.5 0.8\n"
        "f 1/1 2/2 3/3\n",
        encoding="utf-8",
    )

    staged = tmp_path / "unwrapped.glb"
    result = run.export_packed_glb(packed_obj, staged)
    assert result == staged
    assert run.glb_has_texcoord0(staged) is True
    facts = glb_validation.validate_mesh_glb(staged, profile="geometry")
    assert facts["image_count"] == 0
    assert facts["texture_count"] == 0

    # Exporting the intermediate unwrapped OBJ must not synthesize a dummy PNG sidecar.
    obj_dir = tmp_path / "intermediate"
    obj_dir.mkdir()
    unwrapped = trimesh.Trimesh(
        vertices=np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
        faces=np.array([[0, 1, 2]], dtype=np.int64),
        visual=run._uv_visual(np.array([[0.1, 0.2], [0.9, 0.2], [0.5, 0.8]])),
        process=False,
    )
    unwrapped.export(
        str(obj_dir / "final_components.obj"),
        file_type="obj",
        include_normals=False,
    )
    assert not list(obj_dir.glob("*.png"))

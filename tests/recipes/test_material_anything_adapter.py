"""Material Anything adapter behaviour that needs no GPU, weights, or upstream tarball.

Exercises the PBR GLB writer (base color, packed metallic-roughness, tangent-space normal map from
bump, and PNG alignment trimming), the Voronoi patch script, CLI validation, manifest ingress,
model-file checks, and recipe/model wiring.
"""

from __future__ import annotations

import importlib.machinery
import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest
from PIL import Image
from pydantic import BaseModel
from repo_root import ROOT

from recipe_tooling.qualification import documents

ADAPTER = ROOT / "adapters/three-d/material-anything"
SHARED_GLB_VALIDATION = ROOT / "adapters/_shared/glb_validation.py"
RECIPE_SLUG = "material-anything-pytorch-single"
QUAD = (
    "v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\n"
    "vt 0 0\nvt 1 0\nvt 1 1\nvt 0 1\n"
    "f 1/1 2/2 3/3\nf 1/1 3/3 4/4\n"
)


class _ManifestFile(BaseModel):
    slot: str
    name: str
    media_type: str
    size_bytes: int


class _FakeManifest(BaseModel):
    files: list[_ManifestFile]


def _stub_module(name: str) -> ModuleType:
    module = ModuleType(name)
    module.__spec__ = importlib.machinery.ModuleSpec(name, loader=None)
    return module


def _load_file(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def adapter_modules(monkeypatch: pytest.MonkeyPatch) -> tuple[Any, Any, Any, Any]:
    glb_val = _load_file("glb_validation", SHARED_GLB_VALIDATION)
    monkeypatch.setitem(sys.modules, "glb_validation", glb_val)

    protocol_pkg = _stub_module("vonk_agent_protocol")
    job_inputs_mod = _stub_module("vonk_agent_protocol.job_inputs")
    job_inputs_mod.RecipeJobInputManifest = _FakeManifest  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "vonk_agent_protocol", protocol_pkg)
    monkeypatch.setitem(sys.modules, "vonk_agent_protocol.job_inputs", job_inputs_mod)

    monkeypatch.syspath_prepend(str(ADAPTER))
    export = _load_file("ma_export_pbr_glb", ADAPTER / "export_pbr_glb.py")
    run = _load_file("ma_run", ADAPTER / "run.py")
    prepare = _load_file("ma_prepare_upstream", ADAPTER / "prepare_upstream.py")
    return export, run, prepare, glb_val


def test_pbr_glb_writer_passes_textured_pbr_validation_with_normal_map(
    tmp_path: Path, adapter_modules: tuple[Any, Any, Any, Any]
) -> None:
    export, _run, _prepare, glb_val = adapter_modules
    obj = tmp_path / "quad.obj"
    obj.write_text(QUAD, encoding="utf-8")
    rng = np.random.default_rng(7)
    albedo = tmp_path / "albedo.png"
    metallic = tmp_path / "metallic.png"
    roughness = tmp_path / "roughness.png"
    bump = tmp_path / "bump.png"
    Image.fromarray(rng.integers(0, 255, (9, 11, 3), dtype=np.uint8)).save(albedo)
    Image.fromarray(rng.integers(0, 255, (9, 11), dtype=np.uint8)).save(metallic)
    Image.fromarray(rng.integers(0, 255, (9, 11), dtype=np.uint8)).save(roughness)
    Image.fromarray(rng.integers(0, 255, (9, 11), dtype=np.uint8)).save(bump)

    out = tmp_path / "mesh.glb"
    export.write_pbr_glb(obj, albedo, metallic, roughness, out, bump_path=bump)
    glb_val.normalize_glb_json_padding(out)
    meta = glb_val.validate_mesh_glb(out, profile="textured-pbr")
    assert meta["image_count"] == 3
    assert meta["texture_count"] == 3
    assert meta["material_count"] == 1


def test_bump_to_normal_image_flat_and_ramp(
    adapter_modules: tuple[Any, Any, Any, Any],
) -> None:
    export, _run, _prepare, _glb_val = adapter_modules
    flat = Image.new("L", (8, 8), 128)
    normal_flat = export.bump_to_normal_image(flat)
    assert normal_flat.getpixel((4, 4)) == (128, 128, 255)

    ramp_arr = np.tile(np.linspace(0, 255, 16, dtype=np.uint8), (16, 1))
    normal_ramp = export.bump_to_normal_image(Image.fromarray(ramp_arr), strength=2.0)
    r, g, b = normal_ramp.getpixel((8, 8))
    # Positive +X height slope tilts normal toward -X (R < 128), flat in Y (G ~ 128).
    assert r < 128
    assert 125 <= g <= 131
    assert b > 128


def test_metallic_roughness_channel_order(
    adapter_modules: tuple[Any, Any, Any, Any],
) -> None:
    export, _run, _prepare, _glb_val = adapter_modules
    metallic = Image.new("L", (4, 4), 200)
    roughness = Image.new("L", (4, 4), 50)
    packed = export.metallic_roughness_image(metallic, roughness)
    assert packed.getpixel((0, 0)) == (255, 50, 200)


def test_prepare_upstream_replaces_cupy_voronoi_only_when_expected(
    tmp_path: Path, adapter_modules: tuple[Any, Any, Any, Any]
) -> None:
    _export, _run, prepare, _glb_val = adapter_modules
    voronoi = tmp_path / "lib" / "voronoi.py"
    voronoi.parent.mkdir(parents=True)
    voronoi.write_text("import cupy as cp\n", encoding="utf-8")
    prepare.patch_source(tmp_path)
    patched = voronoi.read_text(encoding="utf-8")
    assert "cupy" not in patched
    assert "distance_transform_edt" in patched

    with pytest.raises(SystemExit):
        prepare.patch_source(tmp_path)


def test_run_arguments_validate_bounds(
    tmp_path: Path, adapter_modules: tuple[Any, Any, Any, Any]
) -> None:
    _export, run, _prepare, _glb_val = adapter_modules
    base = [
        "--entrypoint",
        run.ENTRYPOINT,
        "--output-mime",
        "model/gltf-binary",
        "--seed",
        "42",
        "--num-steps",
        "50",
        "--uv-refine",
        "on",
        "--output-dir",
        str(tmp_path),
    ]
    parsed = run._arguments(base)
    assert parsed.seed == 42
    assert parsed.num_steps == 50
    assert parsed.uv_refine == "on"

    with pytest.raises(SystemExit):
        run._arguments(
            [*base[:-4], "off", "--output-dir", str(tmp_path), "--seed", "-1"]
        )
    with pytest.raises(SystemExit):
        run._arguments([*base, "--num-steps", "0"])
    with pytest.raises(SystemExit):
        run._arguments([*base, "--uv-refine", "maybe"])


def test_load_inputs_accepts_mesh_only_and_mesh_plus_prompt(
    tmp_path: Path, adapter_modules: tuple[Any, Any, Any, Any]
) -> None:
    _export, run, _prepare, _glb_val = adapter_modules
    input_dir = tmp_path / "inputs"
    input_dir.mkdir()
    obj = input_dir / "hero.obj"
    obj.write_text(QUAD, encoding="utf-8")
    manifest = {
        "files": [
            {
                "slot": "mesh",
                "name": "hero.obj",
                "media_type": "model/obj",
                "size_bytes": obj.stat().st_size,
            }
        ]
    }
    (input_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    loaded = run.load_inputs(input_dir)
    assert loaded.mesh == obj
    assert loaded.prompt is None

    prompt = input_dir / "prompt.txt"
    prompt.write_text("weathered bronze armor", encoding="utf-8")
    manifest["files"].append(
        {
            "slot": "prompt",
            "name": "prompt.txt",
            "media_type": "text/plain",
            "size_bytes": prompt.stat().st_size,
        }
    )
    (input_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    loaded = run.load_inputs(input_dir)
    assert loaded.mesh == obj
    assert loaded.prompt == prompt

    extra = input_dir / "stray.txt"
    extra.write_text("nope", encoding="utf-8")
    with pytest.raises(SystemExit):
        run.load_inputs(input_dir)


def test_load_inputs_rejects_missing_mesh_and_bad_mime(
    tmp_path: Path, adapter_modules: tuple[Any, Any, Any, Any]
) -> None:
    _export, run, _prepare, _glb_val = adapter_modules
    input_dir = tmp_path / "inputs"
    input_dir.mkdir()
    prompt = input_dir / "prompt.txt"
    prompt.write_text("copper", encoding="utf-8")
    (input_dir / "manifest.json").write_text(
        json.dumps(
            {
                "files": [
                    {
                        "slot": "prompt",
                        "name": "prompt.txt",
                        "media_type": "text/plain",
                        "size_bytes": prompt.stat().st_size,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(SystemExit):
        run.load_inputs(input_dir)

    obj = input_dir / "mesh.obj"
    obj.write_text(QUAD, encoding="utf-8")
    (input_dir / "manifest.json").write_text(
        json.dumps(
            {
                "files": [
                    {
                        "slot": "mesh",
                        "name": "mesh.obj",
                        "media_type": "model/gltf-binary",
                        "size_bytes": obj.stat().st_size,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(SystemExit):
        run.load_inputs(input_dir)


def test_recipe_mounts_every_model_file_run_checks(
    adapter_modules: tuple[Any, Any, Any, Any],
) -> None:
    _export, run, _prepare, _glb_val = adapter_modules
    recipe = documents.recipe_document(RECIPE_SLUG)
    assert recipe["interfaces"][0]["input"]["required"] is True
    assert {s["id"] for s in recipe["interfaces"][0]["input"]["slots"]} == {
        "mesh",
        "prompt",
    }
    mounted: dict[Path, set[str]] = {}
    for binding in recipe["models"]:
        model_doc = documents.model(binding["model"]["slug"])
        by_id = {f.id: f.path for f in model_doc.files}
        for entry in binding["files"]:
            target = Path(entry["mount"]["target"])
            mounted.setdefault(target, set()).add(by_id[entry["file_id"]])
    assert set(mounted) == set(run.MODEL_FILES)
    for root, expected_files in run.MODEL_FILES.items():
        assert set(expected_files).issubset(mounted[root]), (
            f"missing files under {root}: {set(expected_files) - mounted[root]}"
        )

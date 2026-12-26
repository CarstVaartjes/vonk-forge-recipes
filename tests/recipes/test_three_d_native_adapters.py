from __future__ import annotations

import ast
import hashlib
import importlib.machinery
import importlib.util
import json
import re
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Protocol, cast
from unittest import mock

import pytest
from documents import (
    model_display,
    model_document,
    recipe_document,
)
from repo_root import ROOT

from recipe_tooling import catalog_index

CATALOG = catalog_index

CASES = {
    "skintokens-pytorch-single": {
        "context": "adapters/three-d/skintokens",
        "model": "models/skintokens.json",
        "source_revision": "273b691d35989d71cd17ff2895fdc735097b92d1",
        "source_archive_url": "https://codeload.github.com/VAST-AI-Research/SkinTokens/tar.gz/273b691d35989d71cd17ff2895fdc735097b92d1",
        "source_archive": "skintokens.tar.gz",
        "source_archive_sha256": "f886ce830f8f6ed5a3eabebb9399244812ac17a44d5b51fe8853c381a214e334",
        # Upstream reads models/ and experiments/ relative to the working
        # directory, which the platform's image stage sets to /tmp.
        "upstream_cwd": True,
        "base_image": "nvcr.io/nvidia/cuda:13.4.1-devel-ubuntu24.04@sha256:d44d6dc249c2c8330d0b380c595a514f0e86137fcc717fe7a4389a25720ade37",
    },
    "triposg-pytorch-single": {
        "context": "adapters/three-d/triposg",
        "model": "models/triposg.json",
        "source_revision": "a2fce33522cebc080247ad35ab811aeeedc19581",
        "source_archive_url": "https://github.com/VAST-AI-Research/TripoSG/archive/a2fce33522cebc080247ad35ab811aeeedc19581.tar.gz",
        "source_archive": "triposg.tar.gz",
        "source_archive_sha256": "c95f3e0da80a759f0bc72da983535b51f6e0056be7b0e6373486b22beb0e16d7",
        "base_image": "nvcr.io/nvidia/cuda:13.4.1-devel-ubuntu24.04@sha256:d44d6dc249c2c8330d0b380c595a514f0e86137fcc717fe7a4389a25720ade37",
    },
    "hunyuan3d-omni-pytorch-single": {
        "context": "adapters/three-d/hunyuan3d-omni",
        "model": "models/hunyuan3d-omni.json",
        "source_revision": "4d47c0cc2bd0c4281963a7314ab330a5af36bfa8",
        "source_archive_url": "https://github.com/Tencent-Hunyuan/Hunyuan3D-Omni/archive/4d47c0cc2bd0c4281963a7314ab330a5af36bfa8.tar.gz",
        "source_archive": "hunyuan3d-omni.tar.gz",
        "source_archive_sha256": "1191700188114ac9fd257ed617c3a46bb523adc90a05316c2bbed433063e32d3",
        "base_image": "nvcr.io/nvidia/cuda:13.4.1-runtime-ubuntu24.04@sha256:2eaf346843c93ae617a718818f4a804e2c46c0d97a85392212ec5b310ee57962",
    },
}
SLOTTED_RECIPES = (
    "hunyuan3d-omni-pytorch-single",
    "pixal3d-pytorch-single",
    "skintokens-pytorch-single",
    "step1x-3d-geometry-pytorch-single",
    "step1x-3d-label-geometry-pytorch-single",
    "step1x-3d-texture-pytorch-single",
    "trellis-2-4b-pytorch-single",
    "triposg-pytorch-single",
)


class NativeThreeDAdapterTests(unittest.TestCase):
    def test_trellis_and_pixal_reject_unsafe_or_oversized_images_before_model_load(
        self,
    ) -> None:
        for adapter in ("pixal3d_job.py", "trellis2_job.py"):
            with self.subTest(adapter=adapter), tempfile.TemporaryDirectory() as value:
                source_path = ROOT / "adapters/three-d/trellis2-native" / adapter
                module = {"__name__": "adapter_test"}
                validation = type(sys)("glb_validation")
                validation.normalize_glb_json_padding = lambda _path: None
                validation.validate_mesh_glb = lambda _path, *, profile: None
                with mock.patch.dict(sys.modules, {"glb_validation": validation}):
                    exec(  # noqa: S102 - load the adapter source without importing heavy dependencies.
                        compile(source_path.read_bytes(), str(source_path), "exec"),
                        module,
                    )
                inputs = Path(value)
                image = inputs / "source.png"
                image.write_bytes(b"png")
                assert module["one_input"](inputs) == image  # pyright: ignore[reportCallIssue]
                image.unlink()
                target = inputs / "target.bin"
                target.write_bytes(b"png")
                (inputs / "source.png").symlink_to(target)
                with pytest.raises(SystemExit, match="found 0"):
                    module["one_input"](inputs)  # pyright: ignore[reportCallIssue]
                (inputs / "source.png").unlink()
                target.unlink()
                oversized = inputs / "large.png"
                with oversized.open("wb") as stream:
                    stream.truncate(16 * 1024 * 1024 + 1)
                with pytest.raises(SystemExit, match="16 MiB"):
                    module["one_input"](inputs)  # pyright: ignore[reportCallIssue]

        trellis = (
            ROOT / "adapters/three-d/trellis2-native/trellis2_job.py"
        ).read_text()
        assert trellis.index("input_image = validated_input") < trellis.index(
            "    import o_voxel"
        )

    def test_three_d_job_contracts_have_truthful_bounded_input_and_glb_output_slots(
        self,
    ) -> None:
        for slug in SLOTTED_RECIPES:
            with self.subTest(slug=slug):
                recipe = recipe_document(slug)
                interface = recipe["interfaces"][0]
                input_contract = interface["input"]
                output_contract = interface["output"]
                assert input_contract["slots"]
                assert (
                    sum(slot["max_total_bytes"] for slot in input_contract["slots"])
                    <= input_contract["max_bytes"]
                )
                assert len(output_contract["slots"]) == 1
                output = output_contract["slots"][0]
                assert output["media_types"] == ["model/gltf-binary"]
                assert output["extensions"] == [".glb"]
                assert (output["min_files"], output["max_files"]) == (1, 1)
                assert output["max_total_bytes"] <= output_contract["max_total_bytes"]

    def test_entrypoints_are_syntax_valid_and_have_no_runtime_downloads(self) -> None:
        forbidden = (
            "snapshot_download",
            "hf_hub_download",
            "requests.get",
            "requests.post",
            "urlopen(",
            "curl ",
        )
        for case in CASES.values():
            context_name = case["context"]
            with self.subTest(context=context_name):
                source = (ROOT / context_name / "run.py").read_text()
                ast.parse(source)
                for marker in forbidden:
                    assert marker not in source
                assert "output.glb" in source
                assert "validate_mesh_glb(" in source

    def test_entrypoints_put_the_extracted_upstream_tree_on_sys_path_first(
        self,
    ) -> None:
        # The image runs run.py as a script, so only /opt/vonk/source is on
        # sys.path; every deferred upstream import needs the tree the
        # Dockerfile extracted inserted before it (SkinTokens lacked this).
        # The platform's image stage ends with WORKDIR /tmp, so an adapter
        # whose upstream reads cwd-relative files also changes into SOURCE.
        for case in CASES.values():
            context = ROOT / case["context"]
            with self.subTest(context=case["context"]):
                dockerfile = (context / "Dockerfile").read_text()
                extracted = re.search(
                    rf"--file /tmp/{re.escape(case['source_archive'])}\b.*?"
                    r"--directory (\S+)",
                    dockerfile,
                )
                assert extracted is not None
                tree = ast.parse((context / "run.py").read_text())
                roots = [
                    node.value
                    for node in tree.body
                    if isinstance(node, ast.Assign)
                    and [ast.unparse(target) for target in node.targets] == ["SOURCE"]
                ]
                assert [ast.unparse(value) for value in roots] == [
                    f"Path({extracted.group(1)!r})"
                ]
                deferred = 0
                for function in ast.walk(tree):
                    if not isinstance(function, ast.FunctionDef):
                        continue
                    required = ["sys.path.insert(0, str(SOURCE))"]
                    if case.get("upstream_cwd"):
                        required.append("os.chdir(SOURCE)")
                    calls = [
                        (ast.unparse(node), node.lineno)
                        for node in ast.walk(function)
                        if isinstance(node, ast.Call)
                    ]
                    firsts = [
                        min(
                            (line for text, line in calls if text == call), default=None
                        )
                        for call in required
                    ]
                    for node in ast.walk(function):
                        if isinstance(node, (ast.Import, ast.ImportFrom)):
                            deferred += 1
                            for call, first in zip(required, firsts, strict=True):
                                assert first is not None, (
                                    f"{ast.unparse(node)} precedes {call}"
                                )
                                assert first < node.lineno, (
                                    f"{ast.unparse(node)} precedes {call}"
                                )
                assert deferred > 0

    def test_hunyuan_declares_and_forces_exact_local_dinov2(self) -> None:
        recipe = recipe_document("hunyuan3d-omni-pytorch-single")
        model_version = model_document("hunyuan3d-omni")
        model_license = model_display("hunyuan3d-omni").license
        assert (
            model_license.spdx == "LicenseRef-Tencent-Hunyuan-3D-Omni-Community-License"
        )
        assert model_license.url.startswith("https://")
        assert (
            recipe["models"][0]["model"]["content_sha256"]
            == hashlib.sha256(CATALOG.canonical(model_version)).hexdigest()
        )
        primary_files = recipe["models"][0]["files"]
        assert {selection["file_id"] for selection in primary_files} == {
            file["id"] for file in model_version["files"]
        }
        assert all(
            selection["mount"]["target"] == "/models/target"
            and selection["roles"] == ["entrypoint"]
            for selection in primary_files
        )
        dinov2 = recipe["models"][1]
        dinov2_model = model_document(dinov2["model"]["slug"])
        assert (
            dinov2_model["source"]["repository"]
            == "https://huggingface.co/facebook/dinov2-large"
        )
        assert {selection["file_id"] for selection in dinov2["files"]} == {
            file["id"] for file in dinov2_model["files"]
        }
        assert all(
            selection["mount"]["target"] == "/models/dinov2-large"
            and selection["roles"] == ["entrypoint"]
            for selection in dinov2["files"]
        )
        source = (ROOT / "adapters/three-d/hunyuan3d-omni/run.py").read_text()
        assert 'identifier != "facebook/dinov2-large"' in source
        assert 'loader_kwargs["local_files_only"] = True' in source
        assert "np.random.seed(args.seed)" in source
        assert "sample_surface(loaded, 81920, seed=seed)" in source

    def test_pixal_validates_input_before_model_load_and_uses_writable_cache(
        self,
    ) -> None:
        source = (ROOT / "adapters/three-d/trellis2-native/pixal3d_job.py").read_text()
        dockerfile = (ROOT / "adapters/three-d/trellis2-native/Dockerfile").read_text()
        assert source.index("input_image = validated_input") < source.index(
            "    import torch"
        )
        assert (
            'FLEX_GEMM_AUTOTUNE_CACHE_PATH="/tmp/flexgemm-autotune-cache.json"'
            in dockerfile
        )
        assert 'FLEX_GEMM_AUTOSAVE_AUTOTUNE_CACHE="0"' in dockerfile
        assert 'validate_mesh_glb(temporary, profile="textured-pbr")' in source
        assert source.index(
            'validate_mesh_glb(temporary, profile="textured-pbr")'
        ) < source.index("os.replace(temporary")

    def test_all_native_adapters_validate_before_atomic_publication(self) -> None:
        cases = {
            "hunyuan3d-omni/run.py": 'validate_mesh_glb(temporary, profile="geometry")',
            "trellis2-native/pixal3d_job.py": 'validate_mesh_glb(temporary, profile="textured-pbr")',
            "trellis2-native/trellis2_job.py": 'validate_mesh_glb(temporary, profile="textured-pbr")',
            "step1x-3d/run.py": '_publish_glb(temporary, output_dir / "step1x-textured.glb", profile="textured")',
            "triposg/run.py": 'validate_mesh_glb(temporary, profile="geometry")',
            "skintokens/run.py": 'validate_mesh_glb(temporary_output, profile="skinned")',
        }
        for relative, validation in cases.items():
            with self.subTest(adapter=relative):
                source = (ROOT / "adapters/three-d" / relative).read_text()
                assert validation in source
                assert "os.replace(" in source

    def test_mesh_conditioned_adapters_validate_inputs_before_model_work(self) -> None:
        step = (ROOT / "adapters/three-d/step1x-3d/run.py").read_text()
        skin = (ROOT / "adapters/three-d/skintokens/run.py").read_text()

        assert 'validate_mesh_glb(path, profile="geometry")' in step
        assert step.index("mesh_path = _validated_input_glb(") < step.index(
            "pipeline = Step1X3DTexturePipeline(config)"
        )
        assert 'validate_mesh_glb(candidate, profile="geometry")' in skin
        assert skin.index(
            'validate_mesh_glb(candidate, profile="geometry")'
        ) < skin.index("model = get_model(str(CHECKPOINT))")


class _OmniRun(Protocol):
    """The Hunyuan3D-Omni adapter's job reading, as this test drives it."""

    INPUTS: Path

    def job(self, kind: str, bbox: list[float]) -> tuple[str, Path, object]: ...


class HunyuanOmniControlTests(unittest.TestCase):
    """The control-type knob must agree with the files in the control slot.

    Sweep 2026-10-16: six min/max numbers became a (1, 1, 12) input after the
    encoder's own repeat, and the run failed with "mat1 and mat2 shapes cannot
    be multiplied (1x204 and 102x1024)". Upstream's demos/bbox/data.json gives
    three sizes in (0, 1]; they are now three typed knobs with that range.
    """

    def _job(
        self, inputs: Path, kind: str = "bbox", **slots: list[str]
    ) -> tuple[str, Path, object]:
        files = [
            {"slot": slot, "name": name}
            for slot, names in slots.items()
            for name in names
        ]
        (inputs / "manifest.json").write_text(json.dumps({"files": files}))
        heavy = ("numpy", "torch", "trimesh", "PIL", "glb_validation")
        stubs = {name: mock.MagicMock() for name in heavy}
        with mock.patch.dict(sys.modules, stubs):
            spec = importlib.util.spec_from_file_location(
                "hunyuan3d_omni_run", ROOT / "adapters/three-d/hunyuan3d-omni/run.py"
            )
            assert spec is not None
            assert spec.loader is not None
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            run = cast(_OmniRun, module)
            run.INPUTS = inputs
            return run.job(kind, [0.8, 0.64, 1.0])

    def test_bbox_takes_the_three_sizes_and_no_control_file(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            inputs = Path(directory)
            (inputs / "object.png").write_bytes(b"png")
            assert self._job(inputs, image=["object.png"])[2] == [0.8, 0.64, 1.0]
            (inputs / "box.glb").write_bytes(b"glb")
            with pytest.raises(SystemExit, match="takes no control file"):
                self._job(inputs, image=["object.png"], control=["box.glb"])

    def test_point_and_voxel_need_a_geometry_file(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            inputs = Path(directory)
            (inputs / "object.png").write_bytes(b"png")
            (inputs / "cloud.ply").write_bytes(b"ply")
            kind, _image, control = self._job(
                inputs, "point", image=["object.png"], control=["cloud.ply"]
            )
            assert (kind, control) == ("point", inputs / "cloud.ply")
            with pytest.raises(SystemExit, match="needs a control file"):
                self._job(inputs, "voxel", image=["object.png"])
            (inputs / "pose.json").write_text("[[0, 0, 0]]")
            with pytest.raises(SystemExit, match="GLB, glTF, OBJ or PLY"):
                self._job(inputs, "point", image=["object.png"], control=["pose.json"])

    def test_pose_reads_xyz_triples_from_a_json_file(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            inputs = Path(directory)
            (inputs / "object.png").write_bytes(b"png")
            (inputs / "pose.json").write_text("[[0, 0.5, 1], [1, 1, 1]]")
            assert self._job(
                inputs, "pose", image=["object.png"], control=["pose.json"]
            )[2] == [[0, 0.5, 1], [1, 1, 1]]
            (inputs / "pose.json").write_text("[[0, 0]]")
            with pytest.raises(SystemExit, match="xyz triples"):
                self._job(inputs, "pose", image=["object.png"], control=["pose.json"])


if __name__ == "__main__":
    unittest.main()

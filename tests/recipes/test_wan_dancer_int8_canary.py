from __future__ import annotations

import ast
import hashlib
import io
import json
import subprocess
import sys
import tarfile
import tempfile
import types
import unittest
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest import mock

import pytest
from documents import recipe_display, repository_bytes
from generated_catalog import GENERATED
from PIL import Image
from repo_root import ROOT

from recipe_tooling.qualification.recipe_source import read_recipe_document
from vonk_forge_contracts import (
    document_sha256,
)

ADAPTER = ROOT / "adapters/video/wan-dancer-diffsynth-int8"
RECIPE = ROOT / "recipes/wan-dancer-14b-int8-diffsynth-pytorch-single.json"
MODEL = ROOT / "models/wan-dancer-14b.json"
ARCHIVE = (
    ADAPTER / "vendor/diffsynth-studio-040ba98b3769726bb0df9f6ad253b901b9362af8.tar.gz"
)
ARCHIVE_SHA256 = "84e8cee54463222e0d77a5b9e3a0fa7b4abceb5836cee9c752087dd46bde0da6"
DIFFSYNTH_REVISION = "040ba98b3769726bb0df9f6ad253b901b9362af8"
PACKAGE = GENERATED / "packages/wan-dancer-14b-int8-diffsynth-pytorch-single.tar.gz"
BASE_IMAGE = {
    "repository": "nvcr.io/nvidia/cuda",
    "digest": "2eaf346843c93ae617a718818f4a804e2c46c0d97a85392212ec5b310ee57962",
}
BUILD_NETWORK_HOSTS = [
    "download.pytorch.org",
    "download-r2.pytorch.org",
    "pypi.org",
    "pypi.nvidia.com",
    "files.pythonhosted.org",
    "archive.ubuntu.com",
    "security.ubuntu.com",
    "ports.ubuntu.com",
]
PLATFORM_OWNED_CACHE_ENVIRONMENT = {
    "FLASHINFER_WORKSPACE_BASE",
    "TILELANG_CACHE_DIR",
    "B12X_CUTE_COMPILE_CACHE_DIR",
    "TORCH_FR_DUMP_TEMP_FILE",
    "TORCH_NCCL_DEBUG_INFO_PIPE_FILE",
    "XDG_CACHE_HOME",
    "HF_HOME",
    "VLLM_CACHE_ROOT",
    "TRITON_CACHE_DIR",
}


def canonical_digest(path: Path) -> str:
    return document_sha256(json.loads(path.read_text(encoding="utf-8")))


def package_manifest() -> dict[str, object]:
    with tarfile.open(fileobj=io.BytesIO(PACKAGE.read_bytes()), mode="r:gz") as archive:
        return json.load(archive.extractfile("manifest.json"))  # pyright: ignore[reportArgumentType]


def load_module(filename: str, name: str):
    path = ADAPTER / filename
    module = types.ModuleType(name)
    exec(compile(path.read_bytes(), str(path), "exec"), module.__dict__)  # noqa: S102
    return module


class WanDancerInt8AuthorityTests(unittest.TestCase):
    def test_canary_resolves_pinned_model_runtime_and_bounded_memory(self) -> None:
        recipe = read_recipe_document(RECIPE)
        assert recipe["models"][0]["model"]["content_sha256"] == canonical_digest(MODEL)
        build = recipe["execution"]["build"]
        assert build["base_image"] == BASE_IMAGE
        assert build["context"] == {"path": "adapters/video/wan-dancer-diffsynth-int8"}
        assert (
            build["dockerfile"] == "adapters/video/wan-dancer-diffsynth-int8/Dockerfile"
        )
        assert build["patches"] == [
            {"path": "adapters/video/wan-dancer-diffsynth-int8/patch-runtime.py"}
        ]
        assert build["network"] == {"hosts": BUILD_NETWORK_HOSTS}
        dockerfile = (ADAPTER / "Dockerfile").read_text(encoding="utf-8")
        assert (
            'org.opencontainers.image.revision="040ba98b3769726bb0df9f6ad253b901b9362af8"'
            in dockerfile
        )
        assert (
            "diffsynth-studio-040ba98b3769726bb0df9f6ad253b901b9362af8.tar.gz"
            in dockerfile
        )
        assert (
            json.loads(MODEL.read_text())["source"]["revision"]
            == "85ce88dd8d025459dcf0fe93982d6da8b9002957"
        )
        assert (
            recipe["provenance"]["source_reference"]
            == "https://github.com/modelscope/DiffSynth-Studio/tree/"
            "040ba98b3769726bb0df9f6ad253b901b9362af8"
        )
        assert {
            "experimental",
            "int8",
            "not-default",
        } <= set(recipe_display(recipe["identity"]["slug"]).tags)

        memory = recipe["topology"]["roles"][0]["resources"]["memory"]
        assert memory["peak_bytes"] == 81905370717

        runtime = recipe["runtime"]
        assert set(runtime) == {
            "engine",
            "entrypoint",
            "arguments",
            "environment",
            "lifecycle",
        }
        assert runtime["engine"] == "pytorch-pipeline"
        environment_names = {item["name"] for item in runtime["environment"]}
        assert not PLATFORM_OWNED_CACHE_ENVIRONMENT & environment_names
        manifest = package_manifest()
        assert manifest["schema_version"] == 2
        assert manifest["package_type"] == "recipe"
        assert manifest["build_inputs"] == [
            {
                "kind": "oci-image",
                "platform": "linux/arm64",
                "reference": "nvcr.io/nvidia/cuda:13.4.1-runtime-ubuntu24.04@sha256:"
                "2eaf346843c93ae617a718818f4a804e2c46c0d97a85392212ec5b310ee57962",
            }
        ]
        assert manifest["recipe_content_sha256"] == document_sha256(recipe)
        package_paths = {item["path"] for item in manifest["files"]}  # pyright: ignore[reportGeneralTypeIssues]
        assert {
            build["context"]["path"] + "/Dockerfile",
            build["dockerfile"],
            build["patches"][0]["path"],
            "models/wan-dancer-14b.json",
            "recipe.json",
        } <= package_paths
        with tarfile.open(
            fileobj=io.BytesIO(PACKAGE.read_bytes()), mode="r:gz"
        ) as archive:
            for path in (
                build["dockerfile"],
                build["patches"][0]["path"],
                "models/wan-dancer-14b.json",
            ):
                packaged = archive.extractfile(path)
                assert packaged is not None
                payload = packaged.read()
                if path == "models/wan-dancer-14b.json":
                    assert document_sha256(json.loads(payload)) == canonical_digest(
                        MODEL
                    )
                else:
                    assert payload == repository_bytes(path)

    def test_vendored_diffsynth_source_is_exact_and_offline_patch_applies(self) -> None:
        assert hashlib.sha256(ARCHIVE.read_bytes()).hexdigest() == ARCHIVE_SHA256
        dockerfile = (ADAPTER / "Dockerfile").read_text(encoding="utf-8")
        assert f'org.opencontainers.image.revision="{DIFFSYNTH_REVISION}"' in dockerfile
        assert f"diffsynth-studio-{DIFFSYNTH_REVISION}.tar.gz" in dockerfile

        with tempfile.TemporaryDirectory() as value:
            source_root = Path(value) / "source"
            source_root.mkdir()
            with tarfile.open(ARCHIVE, "r:gz") as source:
                source.extractall(source_root, filter="data")
            unpacked = next(source_root.iterdir())
            subprocess.run(
                ["python3", str(ADAPTER / "patch-runtime.py"), str(unpacked)],
                check=True,
            )
            config = (unpacked / "diffsynth/core/loader/config.py").read_text()
            assert "from modelscope import" not in config
            assert "from huggingface_hub import" not in config
            assert "network model loading is disabled" in config

    def test_pinned_global_stage_emits_one_keyframe_per_latent(self) -> None:
        generator = load_module("generate.py", "wan_dancer_int8_generator")
        with tarfile.open(ARCHIVE, "r:gz") as source:
            members = {
                Path(member.name).relative_to(Path(member.name).parts[0]).as_posix(): (
                    member
                )
                for member in source.getmembers()
                if member.isfile()
            }

            def pinned_method(
                path: str, class_name: str, method: str, namespace: dict[str, Any]
            ) -> Callable[..., Any]:
                payload = source.extractfile(members[path])
                assert payload is not None
                tree = ast.parse(payload.read())
                owner = next(
                    node
                    for node in tree.body
                    if isinstance(node, ast.ClassDef) and node.name == class_name
                )
                function = next(
                    node
                    for node in owner.body
                    if isinstance(node, ast.FunctionDef) and node.name == method
                )
                module = ast.Module(body=[function], type_ignores=[])
                exec(compile(module, path, "exec"), namespace)  # noqa: S102
                return namespace[method]

            initialize_noise = pinned_method(
                "diffsynth/pipelines/wan_video.py",
                "WanVideoUnit_NoiseInitializer",
                "process",
                {"WanVideoPipeline": object},
            )
            decode_framewise = pinned_method(
                "diffsynth/models/wan_video_vae.py",
                "WanVideoVAE",
                "decode_framewise",
                {
                    "torch": SimpleNamespace(
                        concat=lambda parts, dim: [
                            frame for part in parts for frame in part
                        ]
                    )
                },
            )

        pipe = SimpleNamespace(
            vae=SimpleNamespace(model=SimpleNamespace(z_dim=16), upsampling_factor=8),
            generate_noise=lambda shape, seed, rand_device: shape,
        )
        noise = initialize_noise(
            None, pipe, 1280, 720, generator.FRAME_COUNT, 0, "cpu", None, None
        )["noise"]
        assert noise[2] == generator.GLOBAL_KEYFRAMES

        class Latents:
            shape = noise

            def __getitem__(self, key):
                return key

        decoded = []
        vae = SimpleNamespace(
            single_decode=lambda latent, _device: decoded.append(latent[2]) or [latent]
        )
        frames = decode_framewise(vae, Latents(), "cuda")
        assert len(frames) == generator.GLOBAL_KEYFRAMES
        assert decoded == [slice(k, k + 1) for k in range(generator.GLOBAL_KEYFRAMES)]

    def test_pipeline_loads_the_creators_low_vram_config(self) -> None:
        generator = load_module("generate.py", "wan_dancer_int8_pipeline")
        calls: dict[str, Any] = {}

        def quantize_config(**kwargs: Any) -> tuple[str, dict[str, Any]]:
            return ("quantize", kwargs)

        def from_pretrained(**kwargs: Any) -> str:
            calls.update(kwargs)
            return "pipe"

        total = 128 * 1024**3
        torch = SimpleNamespace(
            bfloat16="bf16",
            cuda=SimpleNamespace(mem_get_info=lambda _device: (0, total)),
        )
        modules = {
            "torch": torch,
            "diffsynth": types.ModuleType("diffsynth"),
            "diffsynth.core": types.ModuleType("diffsynth.core"),
            "diffsynth.core.quant": SimpleNamespace(QuantizeConfig=quantize_config),
            "diffsynth.pipelines": types.ModuleType("diffsynth.pipelines"),
            "diffsynth.pipelines.wan_video": SimpleNamespace(
                ModelConfig=lambda **kwargs: kwargs,
                WanVideoPipeline=SimpleNamespace(from_pretrained=from_pretrained),
            ),
        }
        with (
            mock.patch.dict(sys.modules, modules),
            mock.patch.dict("os.environ", {"DIFFSYNTH_SKIP_DOWNLOAD": "True"}),
        ):
            assert generator._pipeline("local") == "pipe"

        # examples/wanvideo/model_inference_low_vram/Wan-Dancer-14B-local.py at
        # the pinned revision.
        creator = {
            "offload_dtype": "bf16",
            "offload_device": "cpu",
            "onload_dtype": "bf16",
            "onload_device": "cpu",
            "preparing_dtype": "bf16",
            "preparing_device": "cuda",
            "computation_dtype": "bf16",
            "computation_device": "cuda",
            "quantize": (
                "quantize",
                {
                    "method": "entropack_lossy_quant_int8_raw",
                    "exclude_modules": ["music_projection", "self_attn.out_proj"],
                },
            ),
        }
        assert [config["path"] for config in calls["model_configs"]] == [
            "/models/local_model.safetensors",
            "/models/models_t5_umt5-xxl-enc-bf16.pth",
            "/models/Wan2.1_VAE.pth",
            "/models/models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth",
        ]
        for config in calls["model_configs"]:
            assert {key: config[key] for key in creator} == creator
        assert calls["vram_limit"] == 126
        assert calls["use_usp"] is False
        assert calls["redirect_common_files"] is False

    def test_runtime_runs_stages_in_processes_without_downloads(self) -> None:
        runner = (ADAPTER / "run.py").read_text(encoding="utf-8")
        dockerfile = (ADAPTER / "Dockerfile").read_text(encoding="utf-8")
        assert '"--stage",\n            "global"' in runner
        assert '"--stage",\n            "local"' in runner
        assert "DIFFSYNTH_SKIP_DOWNLOAD=True" in dockerfile
        assert "HF_HUB_OFFLINE=1" in dockerfile
        assert "USER 10001:10001" in dockerfile
        assert "git clone" not in dockerfile


class WanDancerInt8InputTests(unittest.TestCase):
    def test_generation_canvas_accepts_720p_and_rejects_a_larger_canvas(self) -> None:
        runner = load_module("run.py", "wan_dancer_int8_runner")
        assert runner._generation_dimensions(720, 1280) == (720, 1280)
        assert runner._generation_dimensions(1280, 720) == (1280, 720)
        with pytest.raises(ValueError, match="at most 921600 pixels"):
            runner._generation_dimensions(1280, 1280)

    def _local_keyframes(self, source_frames: int, output_frames: int):
        generator = load_module("generate.py", "wan_dancer_int8_generator")

        class Image:
            @staticmethod
            def new(_mode, _size, _color):
                return "black"

        class VideoData:
            def __init__(self, **_kwargs):
                self.frames = [f"keyframe-{index}" for index in range(source_frames)]

            def __len__(self):
                return len(self.frames)

            def __getitem__(self, index):
                return self.frames[index]

        modules = {
            "PIL": SimpleNamespace(Image=Image),
            "diffsynth": types.ModuleType("diffsynth"),
            "diffsynth.utils": types.ModuleType("diffsynth.utils"),
            "diffsynth.utils.data": SimpleNamespace(VideoData=VideoData),
        }
        with mock.patch.dict(sys.modules, modules):
            return generator._local_keyframes(
                Path("global.mp4"), output_frames, 1280, 720
            )

    def test_local_keyframes_place_every_global_keyframe_on_its_latent_frame(
        self,
    ) -> None:
        generator = load_module("generate.py", "wan_dancer_int8_generator")
        runner = load_module("run.py", "wan_dancer_int8_runner")

        with tempfile.TemporaryDirectory() as value:
            image = Path(value) / "reference.png"
            Image.new("RGB", (720, 1280)).save(image)
            # The longest music run.py accepts gives the most output frames.
            *_, output_frames, _ = runner._expected_output(
                image, target_height=1280, target_width=720, music_duration=5.0
            )
        assert output_frames == 144

        frames, mask = self._local_keyframes(generator.GLOBAL_KEYFRAMES, output_frames)
        positions = [index for index, flag in enumerate(mask) if flag]
        assert len(mask) == generator.FRAME_COUNT
        assert positions == [4 * k for k in range(38)]
        assert positions[-1] == generator.FRAME_COUNT - 1
        assert [frames[index] for index in positions] == [
            f"keyframe-{k}" for k in range(38)
        ]
        assert {frames[index] for index in range(len(frames)) if not mask[index]} == {
            "black"
        }

    def test_local_stage_rejects_a_global_video_with_one_frame_per_local_frame(
        self,
    ) -> None:
        generator = load_module("generate.py", "wan_dancer_int8_generator")
        with pytest.raises(SystemExit, match="expected 38"):
            self._local_keyframes(generator.FRAME_COUNT, 24)


if __name__ == "__main__":
    unittest.main()

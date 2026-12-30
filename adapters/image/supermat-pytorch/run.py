"""Offline SuperMat job adapter: one RGBA/RGB image in, PBR maps out.

The creator's single-image pipeline (vendored byte-identical under ``src/``) runs
single-step diffusion on a Stable Diffusion 2.1 base pipeline with the ``supermat.pth``
replicated UNet checkpoint, emitting ``albedo.png``, ``roughness.png`` and
``metallic.png`` as 8-bit RGB PNGs. RGBA inputs are alpha-composited over mid-gray
``(0.5, 0.5, 0.5)``, matching upstream ``load_rgba_image_as_rgb_tensor``.
"""

from __future__ import annotations

import argparse
import os
import struct
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps
from vonk_agent_protocol.job_inputs import RecipeJobInputManifest

_INPUT_ROOT = Path("/inputs")
_FORMATS = {
    ".png": ("PNG", "image/png"),
    ".jpg": ("JPEG", "image/jpeg"),
    ".jpeg": ("JPEG", "image/jpeg"),
}
_UNSUPPORTED_MODES = frozenset({"F", "I", "I;16", "I;16B", "I;16L"})
_MAX_MANIFEST_BYTES = 256 * 1024
_MAX_INPUT_BYTES = 32 * 1024 * 1024
_MAX_SIDE = 4096
_MAX_SEED = 2**31 - 1
_MIN_RESOLUTION = 256
_MAX_RESOLUTION = 1024
_RGB = 2
_CHECKPOINT = "supermat.pth"
_OUTPUTS = ("albedo.png", "roughness.png", "metallic.png")


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-mime", required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--base-model", type=Path, required=True)
    parser.add_argument("--resolution", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.output_mime != "image/png":
        raise SystemExit("SuperMat emits image/png only")
    if not 0 <= args.seed <= _MAX_SEED:
        raise SystemExit(f"seed must be 0..{_MAX_SEED}")
    if (
        not _MIN_RESOLUTION <= args.resolution <= _MAX_RESOLUTION
        or args.resolution % 8 != 0
    ):
        raise SystemExit(
            f"resolution must be a multiple of 8 in {_MIN_RESOLUTION}..{_MAX_RESOLUTION}"
        )
    return args


def _job_deadline() -> float:
    try:
        seconds = int(os.environ["VONK_JOB_TIMEOUT_SECONDS"])
    except (KeyError, ValueError) as error:
        raise SystemExit("job must declare VONK_JOB_TIMEOUT_SECONDS") from error
    if not 1 <= seconds <= 3600:
        raise SystemExit("job timeout must be between 1 and 3600 seconds")
    return time.monotonic() + seconds


def _check_deadline(deadline: float) -> None:
    if time.monotonic() >= deadline:
        raise SystemExit("estimation exceeded the declared job budget")


def _input_path() -> Path:
    """The one declared ``image`` file, verified against the job manifest."""
    manifest_path = _INPUT_ROOT / "manifest.json"
    if (
        not _INPUT_ROOT.is_dir()
        or _INPUT_ROOT.is_symlink()
        or manifest_path.is_symlink()
        or not manifest_path.is_file()
        or manifest_path.stat().st_size > _MAX_MANIFEST_BYTES
    ):
        raise SystemExit("a regular, bounded Vonk job input manifest is required")
    try:
        manifest = RecipeJobInputManifest.model_validate_json(
            manifest_path.read_bytes()
        )
    except (OSError, ValueError) as error:
        raise SystemExit(f"invalid Vonk job input manifest: {error}") from error
    if len(manifest.files) != 1 or manifest.files[0].slot != "image":
        raise SystemExit("estimation requires exactly one image input")
    item = manifest.files[0]
    suffix = Path(item.name).suffix.lower()
    if suffix not in _FORMATS or item.media_type != _FORMATS[suffix][1]:
        raise SystemExit("the image input must be a .png, .jpg or .jpeg file")
    if {entry.name for entry in _INPUT_ROOT.iterdir()} != {item.name, "manifest.json"}:
        raise SystemExit("job input files do not match the manifest")
    path = _INPUT_ROOT / item.name
    if path.is_symlink() or not path.is_file():
        raise SystemExit("the image input must be a regular file")
    if not 1 <= item.size_bytes <= _MAX_INPUT_BYTES:
        raise SystemExit("the image input must hold 1 byte to 32 MiB")
    if path.stat().st_size != item.size_bytes:
        raise SystemExit("image size does not match the job manifest")
    return path


def _read_image(path: Path) -> Image.Image:
    """The upright RGBA image; a larger image is refused, never resized silently."""
    expected = _FORMATS[path.suffix.lower()][0]
    try:
        with Image.open(path) as source:
            if source.format != expected:
                raise SystemExit("the image content does not match its file extension")
            if source.mode in _UNSUPPORTED_MODES:
                raise SystemExit(
                    f"{source.mode} images are not supported; use an 8-bit image"
                )
            if max(source.size) > _MAX_SIDE:
                raise SystemExit(
                    f"the image is {source.width}x{source.height}; the limit is "
                    f"{_MAX_SIDE}x{_MAX_SIDE}. Crop or downscale it first; it is "
                    "never resized silently"
                )
            return ImageOps.exif_transpose(source).convert("RGBA")
    except (OSError, ValueError, Image.DecompressionBombError) as error:
        raise SystemExit(f"the image input cannot be decoded: {error}") from error


def _composite_rgba(image: Image.Image, size: int) -> np.ndarray:
    """Resize to ``size x size`` and alpha-composite over mid-gray ``(0.5, 0.5, 0.5)``."""
    resized = image.convert("RGBA").resize(
        (size, size), Image.Resampling.BILINEAR
    )
    array = np.asarray(resized, dtype=np.float32) / 255.0
    rgb = array[:, :, :3]
    alpha = array[:, :, 3:4]
    return rgb * alpha + 0.5 * (1.0 - alpha)


def _to_uint8_rgb(image_tensor: Any) -> np.ndarray:
    image = image_tensor.detach().float().cpu().clamp(0.0, 1.0)
    if image.ndim == 4:
        image = image.permute(0, 2, 3, 1).squeeze(0)
    elif image.ndim == 3:
        image = image.permute(1, 2, 0)
    else:
        raise SystemExit(
            f"expected image tensor with 3 or 4 dims, got {tuple(image.shape)}"
        )
    return (image.numpy() * 255.0).round().astype(np.uint8)


def _orm_to_roughness_metallic(orm_tensor: Any) -> tuple[np.ndarray, np.ndarray]:
    orm = orm_tensor.detach().float().cpu().clamp(0.0, 1.0)
    if orm.ndim == 4:
        orm = orm.permute(0, 2, 3, 1).squeeze(0)
    elif orm.ndim == 3:
        orm = orm.permute(1, 2, 0)
    else:
        raise SystemExit(
            f"expected ORM tensor with 3 or 4 dims, got {tuple(orm.shape)}"
        )
    roughness = orm[:, :, 1:2].repeat(1, 1, 3)
    metallic = orm[:, :, 2:3].repeat(1, 1, 3)
    return (
        (roughness.numpy() * 255.0).round().astype(np.uint8),
        (metallic.numpy() * 255.0).round().astype(np.uint8),
    )


def _load_pipeline(checkpoint_dir: Path, base_model_dir: Path) -> Any:
    import torch
    from diffusers import DDIMScheduler
    from src.models.supermat_unet_2d_condition import SuperMatUNet2DConditionModel
    from src.pipelines.pipeline_supermat_stable_diffusion import (
        SuperMatStableDiffusionPipeline,
    )

    checkpoint = checkpoint_dir / _CHECKPOINT
    if not checkpoint.is_file():
        raise SystemExit(f"the pinned checkpoint is missing at {checkpoint}")

    pipeline = SuperMatStableDiffusionPipeline.from_pretrained(
        base_model_dir,
        safety_checker=None,
        requires_safety_checker=False,
        local_files_only=True,
    ).to("cuda")

    unet = SuperMatUNet2DConditionModel.from_config(pipeline.unet.config)
    unet.load_state_dict(pipeline.unet.state_dict(), strict=False)
    unet.replicate(replicate_num=2, shared_blocks_lora=False)
    pipeline.unet = unet

    unet_weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
    pipeline.unet.load_state_dict(unet_weights, strict=False)
    pipeline.unet.eval()

    pipeline.scheduler = DDIMScheduler.from_config(
        pipeline.scheduler.config, timestep_spacing="trailing"
    )
    pipeline.set_progress_bar_config(disable=True)
    return pipeline.to("cuda")


def _run_inference(
    pipeline: Any, image: Image.Image, resolution: int, seed: int
) -> dict[str, Image.Image]:
    import torch

    torch.manual_seed(seed)
    np.random.seed(seed)
    composited = _composite_rgba(image, resolution)
    tensor = torch.from_numpy(composited).permute(2, 0, 1).unsqueeze(0).to("cuda")
    generator = torch.Generator(device="cuda").manual_seed(seed)
    with torch.no_grad():
        outputs = pipeline(
            prompt="",
            num_inference_steps=1,
            source_image=tensor,
            output_type="pt",
            generator=generator,
        )
    albedo = _to_uint8_rgb(outputs[0])
    roughness, metallic = _orm_to_roughness_metallic(outputs[1])
    size = image.size
    return {
        "albedo.png": Image.fromarray(albedo).resize(size, Image.Resampling.BILINEAR),
        "roughness.png": Image.fromarray(roughness).resize(
            size, Image.Resampling.BILINEAR
        ),
        "metallic.png": Image.fromarray(metallic).resize(
            size, Image.Resampling.BILINEAR
        ),
    }


def _validate(path: Path, size: tuple[int, int]) -> None:
    with path.open("rb") as stream:
        header = stream.read(26)
    if len(header) < 26 or header[:8] != b"\x89PNG\r\n\x1a\n":
        raise SystemExit(f"{path.name} is not a PNG")
    width, height, bit_depth, kind = struct.unpack(">IIBB", header[16:26])
    if (width, height, bit_depth, kind) != (*size, 8, _RGB):
        raise SystemExit(f"{path.name} is outside the output contract")


def main() -> None:
    deadline = _job_deadline()
    args = _arguments()
    if not args.model.is_dir():
        raise SystemExit(f"the pinned Model is missing at {args.model}")
    if not args.base_model.is_dir():
        raise SystemExit(f"the pinned base Model is missing at {args.base_model}")
    image = _read_image(_input_path())
    _check_deadline(deadline)
    pipeline = _load_pipeline(args.model, args.base_model)
    _check_deadline(deadline)
    maps = _run_inference(pipeline, image, args.resolution, args.seed)
    if set(maps) != set(_OUTPUTS):
        raise SystemExit(f"the job produced {sorted(maps)}, not {sorted(_OUTPUTS)}")
    _check_deadline(deadline)
    # The platform owns tmp/ and cache/; only our unique workspace must be fresh.
    scratch = args.output_dir / "tmp"
    scratch.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="vonk-supermat-", dir=scratch) as staging:
        staged = Path(staging)
        for name, picture in maps.items():
            picture.save(staged / name, format="PNG")
            _validate(staged / name, image.size)
        _check_deadline(deadline)
        for name in _OUTPUTS:
            os.replace(staged / name, args.output_dir / name)


if __name__ == "__main__":
    main()

"""Offline RGB-X job adapter: one RGB image in, intrinsic channels out.

The creator's pipeline (vendored byte-identical under ``rgb2x/``) runs one diffusion
pass per requested channel, with the creator's prompts, linear-light input, 1000-pixel
working size, scheduler settings and output resampling. A job emits either all five
channels (``albedo.png``, ``normal.png``, ``roughness.png``, ``metallic.png``,
``irradiance.png``) or the one the ``channel`` setting names.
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
_MAX_STEPS = 100
_ALL = "all"
# The creator's five intrinsic channels, in the order its demo runs them.
CHANNELS = ("albedo", "normal", "roughness", "metallic", "irradiance")
CHOICES = (_ALL, *CHANNELS)
# The creator's working size: the longer side is resized to 1000 pixels.
_WORKING_SIDE = 1000
_RGB = 2
_PROMPTS = {
    "albedo": "Albedo (diffuse basecolor)",
    "normal": "Camera-space Normal",
    "roughness": "Roughness",
    "metallic": "Metallicness",
    "irradiance": "Irradiance (diffuse lighting)",
}


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-mime", required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--channel", required=True, choices=CHOICES)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.output_mime != "image/png":
        raise SystemExit("RGB-X emits image/png only")
    if not 0 <= args.seed <= _MAX_SEED:
        raise SystemExit(f"seed must be 0..{_MAX_SEED}")
    if not 1 <= args.steps <= _MAX_STEPS:
        raise SystemExit(f"steps must be 1..{_MAX_STEPS}")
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
    """The upright RGB image the model sees; a larger image is refused, never resized."""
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
            return ImageOps.exif_transpose(source).convert("RGB")
    except (OSError, ValueError, Image.DecompressionBombError) as error:
        raise SystemExit(f"the image input cannot be decoded: {error}") from error


def _working_size(width: int, height: int) -> tuple[int, int]:
    """The creator's working size: longer side 1000, both sides multiples of 8."""
    ratio = height / width
    if height > width:
        new_height, new_width = _WORKING_SIDE, int(_WORKING_SIDE / ratio)
    else:
        new_width, new_height = _WORKING_SIDE, int(_WORKING_SIDE * ratio)
    return max(8, new_height // 8 * 8), max(8, new_width // 8 * 8)


def _channels(selection: str) -> tuple[str, ...]:
    return CHANNELS if selection == _ALL else (selection,)


def _generator(seed: int) -> Any:
    import torch

    return torch.Generator(device="cuda").manual_seed(seed)


def _load_pipeline(mount: Path) -> Any:
    import torch
    from diffusers import DDIMScheduler
    from rgb2x.pipeline_rgb2x import StableDiffusionAOVMatEstPipeline

    # The creator's demo path: fp16 weights on the GPU, then its scheduler settings.
    pipeline = StableDiffusionAOVMatEstPipeline.from_pretrained(
        mount, torch_dtype=torch.float16, local_files_only=True
    ).to("cuda")
    pipeline.scheduler = DDIMScheduler.from_config(
        pipeline.scheduler.config,
        rescale_betas_zero_snr=True,
        timestep_spacing="trailing",
    )
    pipeline.set_progress_bar_config(disable=True)
    return pipeline.to("cuda")


def _prepare_photo(image: Image.Image, size: tuple[int, int]) -> Any:
    """The creator's input: sRGB decoded to linear light, resized to the working size."""
    import torch
    import torchvision.transforms

    array = np.asarray(image, dtype=np.float32) / 255.0
    linear = torch.from_numpy(array).permute(2, 0, 1) ** 2.2
    return torchvision.transforms.Resize(size)(linear.to("cuda"))


def _run_channel(
    pipeline: Any, photo: Any, channel: str, seed: int, steps: int
) -> Image.Image:
    height, width = int(photo.shape[-2]), int(photo.shape[-1])
    output = pipeline(
        prompt=_PROMPTS[channel],
        photo=photo,
        num_inference_steps=steps,
        height=height,
        width=width,
        generator=_generator(seed),
        required_aovs=[channel],
    )
    return output.images[0][0]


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
    image = _read_image(_input_path())
    old_width, old_height = image.size
    working_height, working_width = _working_size(old_width, old_height)
    _check_deadline(deadline)
    pipeline = _load_pipeline(args.model)
    photo = _prepare_photo(image, (working_height, working_width))
    maps: dict[str, Image.Image] = {}
    for channel in _channels(args.channel):
        _check_deadline(deadline)
        picture = _run_channel(pipeline, photo, channel, args.seed, args.steps)
        maps[f"{channel}.png"] = picture.convert("RGB").resize(
            (old_width, old_height), Image.Resampling.BILINEAR
        )
    contract = {f"{channel}.png" for channel in _channels(args.channel)}
    if maps.keys() != contract:
        raise SystemExit(f"the job produced {sorted(maps)}, not {sorted(contract)}")
    _check_deadline(deadline)
    # The platform owns tmp/ and cache/; only our unique workspace must be fresh.
    scratch = args.output_dir / "tmp"
    scratch.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="vonk-rgbx-", dir=scratch) as staging:
        staged = Path(staging)
        for name, picture in maps.items():
            picture.save(staged / name, format="PNG")
            _validate(staged / name, image.size)
        _check_deadline(deadline)
        for name in contract:
            os.replace(staged / name, args.output_dir / name)


if __name__ == "__main__":
    main()

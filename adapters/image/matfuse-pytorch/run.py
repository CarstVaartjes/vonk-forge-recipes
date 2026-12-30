"""Offline MatFuse job adapter: optional text/image/sketch in, four tileable PBR maps out.

Loads the pinned ``gvecchio/MatFuse`` diffusers snapshot (``pipeline_matfuse.py``,
``vae_matfuse.py``, ``condition_encoders.py``, UNet, VQ-VAE, MultiConditionEncoder,
scheduler) from ``--model`` and replaces the lazy online CLIP/sentence-transformers
downloads in ``MultiConditionEncoder`` with offline ``transformers.CLIPModel`` and
``CLIPTokenizer`` wrappers backed by the pinned ``sentence-transformers/clip-ViT-B-16``
safetensors snapshot at ``--clip-model``.

Outputs the creator's four aligned PNG maps: ``diffuse.png``, ``normal.png``,
``roughness.png``, and ``specular.png``.
"""

from __future__ import annotations

import argparse
import os
import struct
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps
from vonk_agent_protocol.job_inputs import RecipeJobInputManifest

_INPUT_ROOT = Path("/inputs")
_IMAGE_FORMATS = {
    ".png": ("PNG", "image/png"),
    ".jpg": ("JPEG", "image/jpeg"),
    ".jpeg": ("JPEG", "image/jpeg"),
}
_UNSUPPORTED_MODES = frozenset({"F", "I", "I;16", "I;16B", "I;16L"})
_MAX_MANIFEST_BYTES = 256 * 1024
_MAX_PROMPT_BYTES = 16 * 1024
_MAX_IMAGE_BYTES = 16 * 1024 * 1024
_MAX_SIDE = 4096
_MAX_SEED = 2**31 - 1
_MAX_STEPS = 200
_MIN_GUIDANCE = 1.0
_MAX_GUIDANCE = 20.0
_RESOLUTIONS = (256, 512, 1024)
_SEAMLESS_CHOICES = ("on", "off")
_RGB = 2
MAPS = ("diffuse", "normal", "roughness", "specular")
_CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
_CLIP_STD = (0.26862954, 0.26130258, 0.27577711)
_CLIP_MAX_TOKENS = 77


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-mime", required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--clip-model", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--guidance-scale", type=float, required=True)
    parser.add_argument("--resolution", type=int, required=True, choices=_RESOLUTIONS)
    parser.add_argument("--seamless", required=True, choices=_SEAMLESS_CHOICES)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.output_mime != "image/png":
        raise SystemExit("MatFuse emits image/png only")
    if not 0 <= args.seed <= _MAX_SEED:
        raise SystemExit(f"seed must be 0..{_MAX_SEED}")
    if not 1 <= args.steps <= _MAX_STEPS:
        raise SystemExit(f"steps must be 1..{_MAX_STEPS}")
    if not _MIN_GUIDANCE <= args.guidance_scale <= _MAX_GUIDANCE:
        raise SystemExit(f"guidance-scale must be {_MIN_GUIDANCE}..{_MAX_GUIDANCE}")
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
        raise SystemExit("generation exceeded the declared job budget")


def _read_inputs() -> dict[str, Path]:
    """Verify the job manifest and return declared input paths keyed by slot."""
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
    if not manifest.files:
        raise SystemExit(
            "MatFuse requires at least one input: prompt, reference image, or sketch"
        )
    declared_names: set[str] = set()
    slots: dict[str, Path] = {}
    for item in manifest.files:
        if item.slot not in ("prompt", "image", "sketch"):
            raise SystemExit(f"unexpected input slot: {item.slot}")
        if item.slot in slots:
            raise SystemExit(f"at most one file is allowed in slot {item.slot}")
        if item.name in declared_names:
            raise SystemExit(f"duplicate input filename: {item.name}")
        declared_names.add(item.name)
        path = _INPUT_ROOT / item.name
        if path.is_symlink() or not path.is_file():
            raise SystemExit(f"input {item.name} must be a regular file")
        suffix = Path(item.name).suffix.lower()
        if item.slot == "prompt":
            if suffix != ".txt" or item.media_type != "text/plain":
                raise SystemExit("prompt input must be a .txt text/plain file")
            if not 1 <= item.size_bytes <= _MAX_PROMPT_BYTES:
                raise SystemExit("prompt input must hold 1 byte to 16 KiB")
        else:
            if suffix not in _IMAGE_FORMATS or item.media_type != _IMAGE_FORMATS[suffix][1]:
                raise SystemExit(
                    f"{item.slot} input must be a .png, .jpg or .jpeg file"
                )
            if not 1 <= item.size_bytes <= _MAX_IMAGE_BYTES:
                raise SystemExit(f"{item.slot} input must hold 1 byte to 16 MiB")
        if path.stat().st_size != item.size_bytes:
            raise SystemExit(f"input size does not match manifest for {item.name}")
        slots[item.slot] = path
    if {entry.name for entry in _INPUT_ROOT.iterdir()} != {
        *declared_names,
        "manifest.json",
    }:
        raise SystemExit("job input files do not match the manifest")
    return slots


def _read_prompt(path: Path) -> str:
    try:
        text = path.read_text(encoding="utf-8").strip()
    except (OSError, UnicodeDecodeError) as error:
        raise SystemExit(f"prompt input must be valid UTF-8 text: {error}") from error
    if not text:
        raise SystemExit("prompt input must not be empty")
    return text


def _read_image(path: Path, mode: str) -> Image.Image:
    expected = _IMAGE_FORMATS[path.suffix.lower()][0]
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
                    f"{_MAX_SIDE}x{_MAX_SIDE}"
                )
            return ImageOps.exif_transpose(source).convert(mode)
    except (OSError, ValueError, Image.DecompressionBombError) as error:
        raise SystemExit(f"the image input cannot be decoded: {error}") from error


def _enable_circular_padding(module: Any) -> None:
    """Enable circular Conv2d padding for seamless tileable denoising."""
    import torch.nn as nn

    for layer in module.modules():
        if isinstance(layer, nn.Conv2d) and layer.padding != (0, 0):
            layer.padding_mode = "circular"


def _make_offline_clip_encoders(clip_mount: Path) -> tuple[Any, Any]:
    """Build offline CLIP ViT-B/16 image and text encoders from mounted safetensors."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from transformers import CLIPModel, CLIPTokenizer

    clip_dir = clip_mount / "0_CLIPModel"
    if not clip_dir.is_dir():
        raise SystemExit(f"CLIP model directory is missing at {clip_dir}")

    clip_model = CLIPModel.from_pretrained(clip_dir, local_files_only=True)
    clip_model.eval()
    clip_tokenizer = CLIPTokenizer.from_pretrained(clip_dir, local_files_only=True)

    class OfflineCLIPImageEncoder(nn.Module):
        def __init__(self, model: CLIPModel) -> None:
            super().__init__()
            self.model = model
            self.register_buffer(
                "mean", torch.tensor(_CLIP_MEAN, dtype=torch.float32), persistent=False
            )
            self.register_buffer(
                "std", torch.tensor(_CLIP_STD, dtype=torch.float32), persistent=False
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            target_device = next(self.model.parameters()).device
            target_dtype = next(self.model.parameters()).dtype
            x = x.to(device=target_device, dtype=torch.float32)
            x = F.interpolate(
                x, size=(224, 224), mode="bicubic", align_corners=True, antialias=True
            )
            x = (x + 1.0) / 2.0
            mean = self.mean.to(device=target_device).view(1, 3, 1, 1)
            std = self.std.to(device=target_device).view(1, 3, 1, 1)
            x = ((x - mean) / std).to(dtype=target_dtype)
            with torch.no_grad():
                z = self.model.get_image_features(pixel_values=x).float().unsqueeze(1)
            return z / torch.linalg.norm(z, dim=2, keepdim=True)

    class OfflineCLIPTextEncoder(nn.Module):
        def __init__(self, model: CLIPModel, tokenizer: CLIPTokenizer) -> None:
            super().__init__()
            self.model = model
            self.tokenizer = tokenizer

        def forward(self, text: str | list[str]) -> torch.Tensor:
            if isinstance(text, str):
                text = [text]
            target_device = next(self.model.parameters()).device
            encoded = self.tokenizer(
                text,
                padding=True,
                truncation=True,
                max_length=_CLIP_MAX_TOKENS,
                return_tensors="pt",
            )
            encoded = {key: value.to(target_device) for key, value in encoded.items()}
            with torch.no_grad():
                return self.model.get_text_features(**encoded).float()

    return (
        OfflineCLIPImageEncoder(clip_model),
        OfflineCLIPTextEncoder(clip_model, clip_tokenizer),
    )


def _generator(seed: int) -> Any:
    import torch

    return torch.Generator(device="cuda").manual_seed(seed)


def _load_pipeline(model_mount: Path, clip_mount: Path, seamless: str) -> Any:
    import torch

    model_str = str(model_mount)
    if model_str not in sys.path:
        sys.path.insert(0, model_str)
    from pipeline_matfuse import MatFusePipeline

    pipeline = MatFusePipeline.from_pretrained(model_str, torch_dtype=torch.float16)
    if pipeline.condition_encoder is None:
        raise SystemExit("MatFuse condition_encoder is missing from the mounted Model")

    img_encoder, txt_encoder = _make_offline_clip_encoders(clip_mount)
    pipeline.condition_encoder.clip_image_encoder = img_encoder.to("cuda")
    pipeline.condition_encoder.clip_text_encoder = txt_encoder.to("cuda")
    if seamless == "on":
        _enable_circular_padding(pipeline.unet)
    pipeline.set_progress_bar_config(disable=True)
    return pipeline.to("cuda")


def _validate_png(path: Path, size: tuple[int, int]) -> None:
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
    if not args.clip_model.is_dir():
        raise SystemExit(f"the pinned CLIP Model is missing at {args.clip_model}")

    slots = _read_inputs()
    prompt = _read_prompt(slots["prompt"]) if "prompt" in slots else None
    ref_image = (
        _read_image(slots["image"], "RGB").resize(
            (args.resolution, args.resolution), Image.Resampling.BICUBIC
        )
        if "image" in slots
        else None
    )
    sketch = _read_image(slots["sketch"], "L") if "sketch" in slots else None

    _check_deadline(deadline)
    pipeline = _load_pipeline(args.model, args.clip_model, args.seamless)
    _check_deadline(deadline)

    result = pipeline(
        text=prompt,
        image=ref_image,
        sketch=sketch,
        height=args.resolution,
        width=args.resolution,
        num_inference_steps=args.steps,
        guidance_scale=args.guidance_scale,
        generator=_generator(args.seed),
    )

    maps: dict[str, Image.Image] = {}
    for name in MAPS:
        pictures = result.get(name) if isinstance(result, dict) else None
        if not pictures or not isinstance(pictures[0], Image.Image):
            raise SystemExit(f"MatFuse did not return expected map: {name}")
        maps[f"{name}.png"] = pictures[0].convert("RGB")

    contract = {f"{name}.png" for name in MAPS}
    if maps.keys() != contract:
        raise SystemExit(f"the job produced {sorted(maps)}, not {sorted(contract)}")

    _check_deadline(deadline)
    size = (args.resolution, args.resolution)
    scratch = args.output_dir / "tmp"
    scratch.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="vonk-matfuse-", dir=scratch) as staging:
        staged = Path(staging)
        for name, picture in maps.items():
            picture.save(staged / name, format="PNG")
            _validate_png(staged / name, size)
        _check_deadline(deadline)
        for name in contract:
            os.replace(staged / name, args.output_dir / name)


if __name__ == "__main__":
    main()

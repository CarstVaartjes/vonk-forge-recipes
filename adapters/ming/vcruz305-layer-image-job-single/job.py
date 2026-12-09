"""Ming-Image 0.2 Design Layer decomposition, as vcruz305's bridge runs it, for one Vonk job.

vcruz305's ming-layer-studio bridge (``bridge/ming_bridge.py --model layer``) imports Ming-Image's own
``infer.py`` unchanged and calls ``load_model_and_processor`` and ``run_generation`` with BF16 and eager
attention for ``task="layer-decompose"``; this does the same at the pinned commit. The job's one image
is the reference, the optional text slot is the layer prompt (the count line stands in when there is none), and ``--layers`` and ``--bucket``
come from the recipe's knobs. Steps and CFG are the checkpoint family's own defaults (12, 2.0). The
model returns the reconstructed composite first, then the layers front-most first and the background
last; the composite is dropped (infer.py's own ``_save_outputs`` does the same) and each layer is
written as ``layer_NN.png``.
"""

from __future__ import annotations

import argparse
import hashlib
import re
import sys
import tempfile
from pathlib import Path

from PIL import Image
from pydantic import ValidationError
from vonk_agent_protocol.job_inputs import RecipeJobInputManifest

MING_SOURCE = "/opt/ming"
sys.path.insert(0, MING_SOURCE)
import infer  # noqa: E402  Ming-Image's own CLI module, from the image
from inference_profile import load_checkpoint_capabilities  # noqa: E402

INPUT_ROOT = Path("/inputs")
MODEL_DIR = Path("/models")
MAX_PROMPT_BYTES = 16384
MAX_IMAGE_BYTES = 16 * 1024 * 1024
MAX_SIDE = 4096
IMAGE_FORMATS = {
    ".png": ("PNG", "image/png"),
    ".jpg": ("JPEG", "image/jpeg"),
    ".jpeg": ("JPEG", "image/jpeg"),
    ".webp": ("WEBP", "image/webp"),
}
BUCKETS = (512, 1024)


def _read_inputs() -> tuple[Path, str]:
    """The one declared image and the optional prompt text, each verified against the job manifest."""
    if not INPUT_ROOT.is_dir() or INPUT_ROOT.is_symlink():
        raise SystemExit("/inputs must be a directory containing the declared job inputs")
    manifest_path = INPUT_ROOT / "manifest.json"
    if manifest_path.is_symlink() or not manifest_path.is_file():
        raise SystemExit("a regular Vonk job input manifest is required")
    try:
        manifest = RecipeJobInputManifest.model_validate_json(manifest_path.read_bytes())
    except (OSError, ValidationError) as error:
        raise SystemExit(f"invalid Vonk job input manifest: {error}") from error
    declared = {item.name for item in manifest.files} | {"manifest.json"}
    if {entry.name for entry in INPUT_ROOT.iterdir()} != declared:
        raise SystemExit("job input files do not match the manifest")
    images = [item for item in manifest.files if item.slot == "image"]
    prompts = [item for item in manifest.files if item.slot == "prompt"]
    if len(images) != 1 or len(prompts) > 1 or len(images) + len(prompts) != len(manifest.files):
        raise SystemExit("exactly one image and at most one prompt file are required")
    image = images[0]
    image_format = IMAGE_FORMATS.get(Path(image.name).suffix.lower())
    if image_format is None or image.media_type != image_format[1]:
        raise SystemExit("the image must be a .png, .jpg, .jpeg or .webp file")
    image_path = INPUT_ROOT / image.name
    if image_path.is_symlink() or not image_path.is_file():
        raise SystemExit("the declared image must be a regular file")
    if not 1 <= image.size_bytes <= MAX_IMAGE_BYTES or image_path.stat().st_size != image.size_bytes:
        raise SystemExit("image size does not match the job manifest or exceeds 16 MiB")
    try:
        with Image.open(image_path) as source:
            if source.format != image_format[0]:
                raise SystemExit("the image content does not match its file extension")
            if max(source.size) > MAX_SIDE:
                raise SystemExit(f"the image is {source.width}x{source.height}; the limit is {MAX_SIDE} px a side")
    except (OSError, ValueError, Image.DecompressionBombError) as error:
        raise SystemExit(f"the image cannot be decoded: {error}") from error
    return image_path, _read_prompt(prompts[0]) if prompts else ""


def _read_prompt(item) -> str:
    path = INPUT_ROOT / item.name
    if item.media_type != "text/plain" or path.is_symlink() or not path.is_file():
        raise SystemExit("the declared prompt must be a regular text/plain file")
    payload = path.read_bytes()
    if len(payload) != item.size_bytes or not 1 <= len(payload) <= MAX_PROMPT_BYTES:
        raise SystemExit("prompt file size does not match the job manifest or exceeds 16384 bytes")
    if hashlib.sha256(payload).hexdigest() != item.sha256:
        raise SystemExit("prompt file digest does not match the job manifest")
    try:
        text = payload.decode("utf-8").strip()
    except UnicodeDecodeError as error:
        raise SystemExit("the prompt must be valid UTF-8") from error
    if "\x00" in text:
        raise SystemExit("the prompt must not contain NUL")
    return text


def _named_layer_count(text: str) -> int | None:
    """The layer count the prompt writes, by infer.parse_num_layers' rule, or None (the bridge's parse_layer_count)."""
    found = re.search(r"decompose this image into\s+(\d+)\s+layers?", text.lower())
    if found:
        return int(found.group(1))
    for line in text.splitlines():
        stripped = line.strip().lower()
        if stripped.startswith("number of layers:"):
            try:
                return int(stripped.split(":", 1)[1].strip())
            except ValueError:
                pass
    return None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pipeline", choices=["layer-decompose"], required=True)
    parser.add_argument("--output-mime", choices=["image/png"], required=True)
    parser.add_argument("--bucket", type=int, choices=BUCKETS, required=True)
    parser.add_argument("--layers", type=int, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    image_path, text = _read_inputs()
    # The bridge's rule (ming_bridge.py, layer branch): the text is the prompt as written, the count line
    # only stands in when there is none, and a count the text names must agree with the layers knob.
    named = _named_layer_count(text)
    if named is not None and named != args.layers:
        raise SystemExit(f"layers ({args.layers}) disagrees with the layer count in the prompt ({named})")
    prompt = text or f"Decompose this image into {args.layers} layers."

    # Ming's loader takes its CLI namespace: the CLI's defaults, with the device map "none" the creator's
    # bridge and serve_layer.py load with (ming_bridge.py, serve_layer.py).
    sys.argv = ["infer.py", "--model", str(MODEL_DIR), "--local-files-only", "--task", "layer-decompose",
                "--input-image", str(image_path), "--device-map", "none", "--output-dir", str(args.output_dir)]
    ming_args = infer.parse_args()
    profile = load_checkpoint_capabilities(MODEL_DIR)
    sampling = profile.resolve_sampling_parameters(steps=ming_args.steps, cfg=ming_args.cfg)
    resolution = infer.resolve_task_resolution("layer-decompose", args.bucket)
    model, processor = infer.load_model_and_processor(MODEL_DIR, ming_args)
    images = infer.run_generation(
        model, processor, profile, task="layer-decompose", prompt=prompt, input_image=image_path,
        resolution=resolution, sampling=sampling, seed=args.seed, num_layers=args.layers,
        dtype=infer._dtype(ming_args.dtype),
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="vonk-ming-") as scratch:
        for saved in infer._save_outputs(images, Path(scratch) / "layers", "layer-decompose"):
            Path(saved).replace(args.output_dir / Path(saved).name)


if __name__ == "__main__":
    main()

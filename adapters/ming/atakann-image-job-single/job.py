"""Ming-Image 0.2 Design text to image, as atakann's scripts/ming-image.py runs it, for one Vonk job.

The kit's script loads Ming-Image's own CLI module from the image, builds its namespace with the CLI's
defaults (BF16, eager attention, the checkpoint family's 12 steps and CFG 1.0), loads the model once and
runs text-to-image at the requested size. Here the prompt comes from the job's declared prompt slot and
the one image is staged under the platform scratch, then moved into the output directory.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import tempfile
from pathlib import Path

from pydantic import ValidationError
from vonk_agent_protocol.job_inputs import RecipeJobInputManifest

MING_SOURCE = "/opt/ming"
sys.path.insert(0, MING_SOURCE)
import infer  # noqa: E402  Ming-Image's own CLI module, from the image
from inference_profile import load_checkpoint_capabilities  # noqa: E402

INPUT_ROOT = Path("/inputs")
MODEL_DIR = Path("/models")
MAX_PROMPT_BYTES = 16384


def _load_prompt() -> str:
    if not INPUT_ROOT.is_dir() or INPUT_ROOT.is_symlink():
        raise SystemExit("/inputs must be a directory containing the declared job inputs")
    manifest_path = INPUT_ROOT / "manifest.json"
    if manifest_path.is_symlink() or not manifest_path.is_file():
        raise SystemExit("a regular Vonk job input manifest is required")
    try:
        manifest = RecipeJobInputManifest.model_validate_json(manifest_path.read_bytes())
    except (OSError, ValidationError) as error:
        raise SystemExit(f"invalid Vonk job input manifest: {error}") from error
    prompts = [item for item in manifest.files if item.slot == "prompt"]
    if len(prompts) != 1 or prompts[0].media_type != "text/plain":
        raise SystemExit("exactly one declared UTF-8 prompt file is required")
    declared = {item.name for item in manifest.files} | {"manifest.json"}
    if {entry.name for entry in INPUT_ROOT.iterdir()} != declared:
        raise SystemExit("job input files do not match the manifest")
    prompt_file = prompts[0]
    prompt_path = INPUT_ROOT / prompt_file.name
    if prompt_path.is_symlink() or not prompt_path.is_file():
        raise SystemExit("the declared prompt must be a regular file")
    payload = prompt_path.read_bytes()
    if len(payload) != prompt_file.size_bytes or not 1 <= len(payload) <= MAX_PROMPT_BYTES:
        raise SystemExit("prompt file size does not match the job manifest or exceeds 16384 bytes")
    if hashlib.sha256(payload).hexdigest() != prompt_file.sha256:
        raise SystemExit("prompt file digest does not match the job manifest")
    try:
        prompt = payload.decode("utf-8").strip()
    except UnicodeDecodeError as error:
        raise SystemExit("the prompt must be valid UTF-8") from error
    if not prompt or "\x00" in prompt:
        raise SystemExit("the prompt must contain nonblank, non-NUL text")
    return prompt


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pipeline", choices=["text-to-image"], required=True)
    parser.add_argument("--output-mime", choices=["image/png"], required=True)
    parser.add_argument("--width", type=int, default=2048)
    parser.add_argument("--height", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    prompt = _load_prompt()

    # Ming's loader takes its CLI namespace; build it with the CLI's own defaults, as the kit does.
    sys.argv = ["infer.py", "--model", str(MODEL_DIR), "--local-files-only", "--task", "text-to-image",
                "--prompt", "-", "--output-dir", str(args.output_dir)]
    ming_args = infer.parse_args()
    profile = load_checkpoint_capabilities(MODEL_DIR)
    sampling = profile.resolve_sampling_parameters(steps=ming_args.steps, cfg=ming_args.cfg)
    model, processor = infer.load_model_and_processor(MODEL_DIR, ming_args)
    _, _, resolution = infer.resolve_t2i_size("text-to-image", None, args.width, args.height)
    images = infer.run_generation(
        model, processor, profile, task="text-to-image", prompt=prompt, input_image=None,
        resolution=resolution, width=args.width, height=args.height, sampling=sampling,
        seed=args.seed, num_layers=1, dtype=infer._dtype(ming_args.dtype),
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="vonk-ming-") as scratch:
        saved = Path(infer._save_outputs(images, Path(scratch) / "images", "text-to-image")[0])
        saved.replace(args.output_dir / "image.png")


if __name__ == "__main__":
    main()

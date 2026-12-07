"""Qwen-Image 2.1 (base or Turbo) text to image, as atakann's scripts/qwen-image.py runs it, for one Vonk job.

The kit's script loads the local snapshot with ``QwenImage21Pipeline.from_pretrained`` in BF16, moves it
to the GPU and calls it with the prompt, a square size and a CUDA generator seeded with the seed, leaving
steps and guidance at each checkpoint's own defaults (base 40 steps, Turbo its saved 8). Here the prompt
comes from the job's declared prompt slot and the one image goes to the output directory.
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import torch
from diffusers import QwenImage21Pipeline
from pydantic import ValidationError
from vonk_agent_protocol.job_inputs import RecipeJobInputManifest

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
    parser.add_argument("--size", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=20260920)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    prompt = _load_prompt()

    pipe = QwenImage21Pipeline.from_pretrained(MODEL_DIR, dtype=torch.bfloat16).to("cuda")
    # no steps, no cfg: each checkpoint's own defaults, as the kit's script runs it
    image = pipe(
        prompt=prompt,
        width=args.size,
        height=args.size,
        generator=torch.Generator("cuda").manual_seed(args.seed),
    ).images[0]

    args.output_dir.mkdir(parents=True, exist_ok=True)
    image.save(args.output_dir / "image.png")


if __name__ == "__main__":
    main()

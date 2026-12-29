"""FastH3-QAD-v2 text to video with sound, as atakann's scripts/fasth3.py runs it, for one Vonk job.

The kit's script reads FastVideo's own DGX Spark config (basic_fasth3_spark_qad_v2_nvfp4.yaml), sets the
model, the prompt and its clip (seed, 1344x768, 243 frames at the config's 24 fps), writes the config
next to the output and runs ``fastvideo generate --config`` with the environment the config's header
lists plus the model card's AdaLN table. Here the prompt comes from the job's declared prompt slot, the
model is the mounted snapshot, seed and num-frames come from the job's knobs and the one MP4 goes to
the output directory.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import yaml
from pydantic import ValidationError
from vonk_agent_protocol.job_inputs import RecipeJobInputManifest

INPUT_ROOT = Path("/inputs")
MODEL_DIR = Path("/models")
MAX_PROMPT_BYTES = 16384
MIN_SEED = 0
MAX_SEED = 2**31 - 1
DEFAULT_SEED = 0
FASTVIDEO = Path("/opt/FastVideo")
CONFIG = FASTVIDEO / "examples/inference/basic/basic_fasth3_spark_qad_v2_nvfp4.yaml"
# the env vars the config's header lists: FP4 sparse attention, Triton VSA kernel, no FA4
ENV = {
    "FASTVIDEO_H3_VSA_FP4": "1",
    "FASTVIDEO_MINIMAX_H3_FUSIONS": "all",
    "FASTVIDEO_NVFP4_MM_BACKEND": "cudnn",
    "FASTVIDEO_NVFP4_MM_ROW_SPLIT": "table",
    "FASTVIDEO_H3_VAE_TILE_BATCH": "12",
    "FASTVIDEO_H3_VAE_INT8_OVERLAY": "0",
    "FASTVIDEO_VSA_TRITON": "1",
    "FASTVIDEO_VSA_PTX_BLACKWELL": "0",
    "FASTVIDEO_FA4": "0",
    "FASTVIDEO_ATTENTION_BACKEND": "VIDEO_SPARSE_ATTN_H3",
    "FASTVIDEO_STAGE_LOGGING": "1",
}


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
    try:
        prompt = payload.decode("utf-8").strip()
    except UnicodeDecodeError as error:
        raise SystemExit("the prompt must be valid UTF-8") from error
    if not prompt or "\x00" in prompt:
        raise SystemExit("the prompt must contain nonblank, non-NUL text")
    return prompt


def _seed(value: int) -> int:
    if not MIN_SEED <= value <= MAX_SEED:
        raise SystemExit(f"seed must be between {MIN_SEED} and {MAX_SEED}")
    return value


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-mime", choices=["video/mp4"], required=True)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--width", type=int, default=1344)
    parser.add_argument("--height", type=int, default=768)
    parser.add_argument("--num-frames", type=int, default=243)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    seed = _seed(args.seed)
    prompt = _load_prompt()

    cfg = yaml.safe_load(CONFIG.read_text())
    cfg["generator"]["model_path"] = str(MODEL_DIR)
    request = cfg["request"]
    request["prompt"] = prompt
    request["sampling"].update(
        seed=seed, height=args.height, width=args.width, num_frames=args.num_frames
    )
    env = os.environ | ENV | {
        # the model card's AdaLN table replaces 26 GB of BF16 timestep layers
        "FASTVIDEO_H3_ADALN_TABLE": str(MODEL_DIR / "transformer/adaln_tables.pt"),
    }
    with tempfile.TemporaryDirectory(prefix="vonk-fasth3-") as scratch:
        out = Path(scratch) / "out"
        out.mkdir()
        request["output"]["output_path"] = f"{out}/"
        config = Path(scratch) / "config.yaml"
        config.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True))
        subprocess.run(
            ["fastvideo", "generate", "--config", str(config)], check=True, env=env, cwd=scratch
        )
        videos = sorted(out.rglob("*.mp4"))
        if len(videos) != 1:
            raise SystemExit(f"FastVideo wrote {len(videos)} MP4 files, expected one")
        args.output_dir.mkdir(parents=True, exist_ok=True)
        shutil.move(videos[0], args.output_dir / "fasth3.mp4")


if __name__ == "__main__":
    main()

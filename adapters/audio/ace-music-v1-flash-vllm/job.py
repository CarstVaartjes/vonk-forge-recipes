"""ACE Music v1 Flash job: a caption and optional lyrics in, one 48 kHz stereo song out.

The job runs the creator's own command line, ``python -m acemusic.generate``, with the creator's
NVIDIA configuration for a GPU of 24 GB and more (src/crates/acemusic/src/plan.rs): the BF16
language model on vLLM, the DiT and the audio decoder on PyTorch, a 4 GiB KV cache and a 0.6
vLLM memory share, streamed windows, and every other choice left to the creator's defaults. It
checks the WAV the creator writes and publishes it as ``song.wav``.
"""

from __future__ import annotations

import argparse
import math
import os
import signal
import subprocess
import sys
import tempfile
import time
import wave
from pathlib import Path

from vonk_agent_protocol.job_inputs import RecipeJobInputManifest

INPUT_ROOT = Path("/inputs")
MODELS = Path("/models")
MODEL_FILES = (
    "lm/config.json",
    "lm/model.safetensors",
    "lm/loop/weights.safetensors",
    "dit/config.json",
    "dit/weights.safetensors",
    "decoder/config.json",
    "decoder/weights.safetensors",
)
OUTPUT_MIME = "audio/wav"
OUTPUT_NAME = "song.wav"
CREATOR_OUTPUT_NAME = "music.wav"
SLOTS = {"caption": (1, 1), "lyrics": (0, 1)}
MAX_MANIFEST_BYTES = 262144
MAX_TEXT_FILE_BYTES = 16384
# The creator's validate_options: caption and lyrics together hold at most 4096 characters.
MAX_TEXT_CHARACTERS = 4096
# The creator's MAX_DURATION_SECONDS; 0 leaves the length to the model, as an omitted duration does.
MAX_SECONDS = 600
MAX_SEED = 2**31 - 1
SAMPLE_RATE = 48000
KILL_GRACE_SECONDS = 10


def arguments(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-mime", required=True)
    parser.add_argument("--duration-seconds", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--kv-cache-memory-bytes", type=int, required=True)
    parser.add_argument("--gpu-memory-utilization", type=float, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.output_mime != OUTPUT_MIME:
        raise SystemExit(f"ACE Music v1 Flash emits {OUTPUT_MIME} only")
    if not 0 <= args.duration_seconds <= MAX_SECONDS:
        raise SystemExit(f"duration must be 0 (the model decides) to {MAX_SECONDS} seconds")
    if not -1 <= args.seed <= MAX_SEED:
        raise SystemExit(f"seed must be -1 (a new one each song) to {MAX_SEED}")
    if args.kv_cache_memory_bytes < 1:
        raise SystemExit("the KV cache budget must be positive")
    if not math.isfinite(args.gpu_memory_utilization) or not 0 < args.gpu_memory_utilization <= 1:
        raise SystemExit("the vLLM memory share must be in (0, 1]")
    return args


def read_text(path: Path, size_bytes: int) -> str:
    if path.is_symlink() or not path.is_file() or path.suffix.lower() != ".txt":
        raise SystemExit(f"{path.name} must be a regular .txt file")
    payload = path.read_bytes()
    if not 1 <= len(payload) <= MAX_TEXT_FILE_BYTES or len(payload) != size_bytes:
        raise SystemExit(f"{path.name} must match the manifest and hold 1..{MAX_TEXT_FILE_BYTES} bytes")
    try:
        text = payload.decode("utf-8")
    except UnicodeDecodeError as error:
        raise SystemExit(f"{path.name} is not UTF-8 text") from error
    if not text.strip() or "\x00" in text:
        raise SystemExit(f"{path.name} must hold non-blank text without NUL")
    return text.strip()


def read_inputs(root: Path) -> tuple[str, str]:
    """The caption and the optional lyrics, checked against the signed job input manifest."""
    if root.is_symlink() or not root.is_dir():
        raise SystemExit("/inputs must be a directory holding the declared inputs")
    manifest_path = root / "manifest.json"
    if (
        manifest_path.is_symlink()
        or not manifest_path.is_file()
        or manifest_path.stat().st_size > MAX_MANIFEST_BYTES
    ):
        raise SystemExit("a regular, bounded Vonk job input manifest is required")
    try:
        manifest = RecipeJobInputManifest.model_validate_json(manifest_path.read_bytes())
    except (OSError, ValueError) as error:
        raise SystemExit(f"invalid Vonk job input manifest: {error}") from error
    if {entry.name for entry in root.iterdir()} != {item.name for item in manifest.files} | {"manifest.json"}:
        raise SystemExit("job input files do not match the manifest")
    texts: dict[str, list[str]] = {slot: [] for slot in SLOTS}
    for item in manifest.files:
        if item.slot not in SLOTS:
            raise SystemExit(f"unknown input slot {item.slot}")
        texts[item.slot].append(read_text(root / item.name, item.size_bytes))
    for slot, (least, most) in SLOTS.items():
        if not least <= len(texts[slot]) <= most:
            raise SystemExit(f"the {slot} slot takes {least} to {most} files")
    caption, lyrics = texts["caption"][0], "".join(texts["lyrics"])
    if len(caption) + len(lyrics) > MAX_TEXT_CHARACTERS:
        raise SystemExit(f"caption and lyrics together must fit {MAX_TEXT_CHARACTERS} characters")
    return caption, lyrics


def check_model_files(root: Path = MODELS) -> None:
    """Fail now, naming the file, instead of deep inside a model process."""
    for name in MODEL_FILES:
        if not (root / name).is_file():
            raise SystemExit(f"model file is not mounted: {root / name}")


def generation_command(caption: str, lyrics: str, args: argparse.Namespace, out: Path) -> list[str]:
    command = [
        sys.executable,
        "-m",
        "acemusic.generate",
        "--models",
        str(MODELS),
        "--backend",
        "pytorch",
        "--lm-backend",
        "vllm",
        "--kv-cache-memory-bytes",
        str(args.kv_cache_memory_bytes),
        "--gpu-memory-utilization",
        str(args.gpu_memory_utilization),
        # The = form keeps text that starts with a dash a value, not an option.
        f"--caption={caption}",
        f"--lyrics={lyrics}",
        "--out",
        str(out),
    ]
    if args.duration_seconds:
        command += ["--duration", str(args.duration_seconds)]
    # The creator's command draws a seed when it is negative; 0 is a real seed.
    command += ["--seed", str(args.seed)]
    return command


def job_deadline() -> float:
    """The platform's job budget as one monotonic deadline."""
    try:
        seconds = int(os.environ["VONK_JOB_TIMEOUT_SECONDS"])
    except (KeyError, ValueError) as error:
        raise SystemExit("job must declare VONK_JOB_TIMEOUT_SECONDS") from error
    if seconds < 1:
        raise SystemExit("job timeout must be positive")
    return time.monotonic() + seconds


def _kill_group(process: subprocess.Popen[bytes]) -> None:
    with_group = True
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        with_group = False
    try:
        process.wait(timeout=KILL_GRACE_SECONDS)
    except subprocess.TimeoutExpired:
        if with_group:
            os.killpg(process.pid, signal.SIGKILL)
        process.wait()


def run_generation(command: list[str], scratch: Path, deadline: float) -> None:
    # Its own session: the creator's command starts two model processes, and vLLM its engine core.
    process = subprocess.Popen(command, cwd=scratch, start_new_session=True)
    try:
        code = process.wait(timeout=max(1.0, deadline - time.monotonic()))
    except subprocess.TimeoutExpired:
        _kill_group(process)
        raise SystemExit("song generation exceeded the job budget") from None
    except BaseException:
        _kill_group(process)
        raise
    if code != 0:
        raise SystemExit(f"song generation failed with exit status {code}")


def checked_song(out: Path) -> Path:
    """The one readable WAV the creator wrote, at most ten minutes."""
    songs = sorted(out.glob(f"*/{CREATOR_OUTPUT_NAME}"))
    if len(songs) != 1 or songs[0].is_symlink() or not songs[0].is_file():
        raise SystemExit(f"the creator's command must write exactly one {CREATOR_OUTPUT_NAME}")
    try:
        with wave.open(str(songs[0]), "rb") as song:
            frames = song.getnframes()
    except (wave.Error, EOFError) as error:
        raise SystemExit(f"the creator's command wrote an unreadable WAV: {error}") from error
    if not 0 < frames <= MAX_SECONDS * SAMPLE_RATE:
        raise SystemExit(f"the song has {frames} frames, outside 1..{MAX_SECONDS * SAMPLE_RATE}")
    return songs[0]


def main(argv: list[str] | None = None) -> None:
    args = arguments(argv)
    deadline = job_deadline()
    caption, lyrics = read_inputs(INPUT_ROOT)
    check_model_files()
    # tempfile's default directory is the platform's scratch (TMPDIR=/outputs/tmp).
    with tempfile.TemporaryDirectory(prefix="vonk-ace-music-") as name:
        scratch = Path(name)
        out = scratch / "sessions"
        out.mkdir()
        run_generation(generation_command(caption, lyrics, args, out), scratch, deadline)
        song = checked_song(out)
        # The creator writes through a temp file (0600); the agent reads as another uid.
        os.chmod(song, 0o644)
        os.replace(song, args.output_dir / OUTPUT_NAME)


if __name__ == "__main__":
    main()

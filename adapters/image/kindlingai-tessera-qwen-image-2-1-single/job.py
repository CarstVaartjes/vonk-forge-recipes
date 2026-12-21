"""Qwen-Image 2.1 EXLR8 K4 job, as KindlingAI's qwen-image-2.1 model definition serves its k4 variant.

The kit runs tesserax with that variant (task image, 1024 px, 40 steps) and answers
``POST /v1/images/generations`` with base64 PNGs. A job starts that server on loopback through the
tessera-serve wrapper, waits for ``/health``, sends one request and writes the PNG.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

from pydantic import ValidationError
from vonk_agent_protocol.job_inputs import RecipeJobInputManifest

INPUT_ROOT = Path("/inputs")
HOST = "127.0.0.1"
PORT = 8080
HEALTH_POLL_SECONDS = 5
STOP_GRACE_SECONDS = 30
MAX_SEED = 2**32 - 1
SERVE = [
    "/opt/vonk/bin/tessera-serve",
    "--recipe",
    "qwen-image-2-1-exlr8-gb10x1",
    "--variant",
    "k4",
    "--host",
    HOST,
    "--port",
    str(PORT),
]


def load_prompt() -> str:
    """The prompt text, from the declared manifest only."""
    manifest_path = INPUT_ROOT / "manifest.json"
    if manifest_path.is_symlink() or not manifest_path.is_file():
        raise SystemExit("a regular Vonk job input manifest is required")
    try:
        manifest = RecipeJobInputManifest.model_validate_json(
            manifest_path.read_bytes()
        )
    except (OSError, ValidationError) as error:
        raise SystemExit(f"invalid Vonk job input manifest: {error}") from error
    declared = {item.name for item in manifest.files} | {"manifest.json"}
    if {entry.name for entry in INPUT_ROOT.iterdir()} != declared:
        raise SystemExit("job input files do not match the manifest")
    prompts = [item for item in manifest.files if item.slot == "prompt"]
    return (INPUT_ROOT / prompts[0].name).read_bytes().decode("utf-8").strip()


def seed_value(text: str) -> int:
    """The server reads the seed as an unsigned 32-bit integer."""
    seed = int(text)
    if not 0 <= seed <= MAX_SEED:
        raise argparse.ArgumentTypeError(f"seed must be 0..{MAX_SEED}")
    return seed


def generation_request(prompt: str, seed: int) -> urllib.request.Request:
    """The kit's request: no model, no size (the recipe's 1024 px), base64 PNG back."""
    body = json.dumps(
        {"prompt": prompt, "seed": seed, "response_format": "b64_json"}
    ).encode()
    return urllib.request.Request(
        f"http://{HOST}:{PORT}/v1/images/generations",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )


def image_bytes(response_body: bytes) -> bytes:
    try:
        data = json.loads(response_body)["data"][0]["b64_json"]
        return base64.b64decode(data, validate=True)
    except (KeyError, IndexError, TypeError, ValueError) as error:
        raise SystemExit(f"the server returned no b64_json image: {error}") from error


def wait_healthy(server: subprocess.Popen[bytes], deadline: float) -> None:
    url = f"http://{HOST}:{PORT}/health"
    while time.monotonic() < deadline:
        if server.poll() is not None:
            raise SystemExit(f"the tessera server exited with {server.returncode}")
        try:
            with urllib.request.urlopen(url, timeout=HEALTH_POLL_SECONDS) as reply:
                if reply.status == 200:
                    return
        except (urllib.error.URLError, OSError):
            pass
        time.sleep(HEALTH_POLL_SECONDS)
    raise SystemExit("the tessera server did not become healthy before the deadline")


def stop(server: subprocess.Popen[bytes]) -> None:
    if server.poll() is not None:
        return
    for sig, wait in ((signal.SIGTERM, STOP_GRACE_SECONDS), (signal.SIGKILL, 10)):
        try:
            os.killpg(server.pid, sig)
            server.wait(timeout=wait)
            return
        except ProcessLookupError:
            return
        except subprocess.TimeoutExpired:
            continue


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-mime", choices=["image/png"], required=True)
    parser.add_argument("--seed", type=seed_value, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    try:
        seconds = int(os.environ["VONK_JOB_TIMEOUT_SECONDS"])
    except (KeyError, ValueError) as error:
        raise SystemExit("job must declare VONK_JOB_TIMEOUT_SECONDS") from error
    deadline = time.monotonic() + seconds
    request = generation_request(load_prompt(), args.seed)

    server = subprocess.Popen(SERVE, start_new_session=True)
    try:
        wait_healthy(server, deadline)
        remaining = max(1.0, deadline - time.monotonic())
        try:
            with urllib.request.urlopen(request, timeout=remaining) as reply:
                png = image_bytes(reply.read())
        except urllib.error.HTTPError as error:
            detail = error.read().decode(errors="replace")
            raise SystemExit(f"tessera answered {error.code}: {detail}") from error
    finally:
        stop(server)
    if not png.startswith(b"\x89PNG\r\n\x1a\n"):
        raise SystemExit("the server image is not a PNG")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="vonk-qwen-image-") as scratch:
        staged = Path(scratch) / "qwen-image-2-1.png"
        staged.write_bytes(png)
        os.replace(staged, args.output_dir / "qwen-image-2-1.png")


if __name__ == "__main__":
    sys.exit(main())

"""Nemotron-Labs-Image text to image, as ZackSample's nemotron-image-spark serves it, for one Vonk job.

The kit's server.py loads the generator (vLLM) and the pixel decoder, warms both up and answers
``POST /api/generate``. This job runs that file unchanged on loopback with the kit's defaults, sends the one
request, and puts the returned PNGs into the output directory. server.py keeps a copy of each picture in
``out/`` beside itself, so it runs from the job's scratch directory: the image is read-only.
"""

from __future__ import annotations

import argparse
import base64
import http.client
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from vonk_agent_protocol.job_inputs import RecipeJobInputManifest

INPUT_ROOT = Path("/inputs")
SERVER = Path("/opt/vonk/nemotron-image/server.py")
MODEL_DIR = "/models"
HOST, PORT = "127.0.0.1", 8470
# server.py cuts a longer prompt without saying so.
MAX_PROMPT_CHARACTERS = 4000
POLL_SECONDS = 1.0


def load_prompt() -> str:
    manifest = RecipeJobInputManifest.model_validate_json((INPUT_ROOT / "manifest.json").read_bytes())
    [declared] = [item for item in manifest.files if item.slot == "prompt"]
    prompt = (INPUT_ROOT / declared.name).read_text(encoding="utf-8").strip()
    if not prompt:
        raise SystemExit("the prompt is empty")
    if len(prompt) > MAX_PROMPT_CHARACTERS:
        raise SystemExit(f"the prompt has {len(prompt)} characters; the model's server reads {MAX_PROMPT_CHARACTERS}")
    return prompt


def call(method: str, path: str, timeout: float, body: dict[str, object] | None = None) -> tuple[int, bytes]:
    connection = http.client.HTTPConnection(HOST, PORT, timeout=timeout)
    try:
        connection.request(method, path, None if body is None else json.dumps(body))
        reply = connection.getresponse()
        return reply.status, reply.read()
    finally:
        connection.close()


def wait_ready(server: subprocess.Popen[bytes], deadline: float) -> None:
    while time.monotonic() < deadline:
        if server.poll() is not None:
            raise SystemExit(f"the image server exited with {server.returncode} before it was ready")
        try:
            if call("GET", "/api/health", POLL_SECONDS)[0] == 200:
                return
        except OSError:
            pass  # not listening yet
        time.sleep(POLL_SECONDS)
    raise SystemExit("the image server was not ready before the job's deadline")


def generate(request: dict[str, object], deadline: float) -> list[bytes]:
    try:
        status, body = call("POST", "/api/generate", max(1.0, deadline - time.monotonic()), request)
    except TimeoutError:
        raise SystemExit("the images were not finished before the job's deadline") from None
    except (OSError, http.client.HTTPException) as error:
        raise SystemExit(f"the image server ended during the request: {error!r}") from None
    if status != 200:
        raise SystemExit(f"the image server answered {status}: {body[:2000].decode(errors='replace')}")
    answer = json.loads(body)
    # The model draws a picture row by row; the server drops one whose grid came out incomplete.
    for problem in answer["errors"]:
        print(f"one image was dropped: {problem}", file=sys.stderr, flush=True)
    if not answer["images"]:
        raise SystemExit("the model drew no complete image; the prompt may be too long for this image size")
    return [base64.b64decode(image) for image in answer["images"]]


def stop(server: subprocess.Popen[bytes]) -> None:
    """End the server and vLLM's engine process, which share its process group."""
    try:
        os.killpg(server.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    server.wait()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pipeline", choices=["text-to-image"], required=True)
    parser.add_argument("--output-mime", choices=["image/png"], required=True)
    parser.add_argument("--size", required=True)
    parser.add_argument("--images", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    deadline = time.monotonic() + int(os.environ["VONK_JOB_TIMEOUT_SECONDS"])
    width, height = (int(side) for side in args.size.split("x"))
    request = {"prompt": load_prompt(), "width": width, "height": height, "n": args.images, "seed": args.seed}

    with tempfile.TemporaryDirectory(prefix="vonk-nemotron-image-") as scratch:
        script = shutil.copy(SERVER, scratch)
        server = subprocess.Popen(
            [sys.executable, script],
            cwd=scratch,
            env={**os.environ, "MODEL_DIR": MODEL_DIR, "HOST": HOST, "PORT": str(PORT)},
            start_new_session=True,
        )
        try:
            wait_ready(server, deadline)
            images = generate(request, deadline)
        finally:
            stop(server)
        for number, png in enumerate(images, start=1):
            staged = Path(scratch) / f"image_{number:02d}.png"
            staged.write_bytes(png)
            os.replace(staged, args.output_dir / staged.name)


if __name__ == "__main__":
    main()

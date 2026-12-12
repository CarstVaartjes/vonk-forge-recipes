"""LoopSeg-X (LoopDVR) next to YOLO26x-seg on one video, as atakann's scripts/loopdvr-seg.py runs it, for one Vonk job.

The kit's script runs both models on every frame of one video at 640x640 in FP16 with PyTorch eager, confidence
0.45 and up, times each model's preprocessing, forward pass and postprocessing (not the drawing) after 20
warm-up frames, and writes the two annotated frames side by side (LoopSeg-X left, YOLO26x-seg right) as
H.264 plus one result line. Here the video comes from the job's declared ``video`` slot, the two checkpoints are
the mounted Models, and the comparison video and the result line go to the output directory. A video of 20
frames or fewer is timed on all its frames, and ffmpeg pads an odd frame size to an even one for H.264.
Also different from the kit: the input manifest is read and checked, the job deadline is checked on every
frame, the ``--frames`` option is dropped, and the result line (no timestamp or source name) is written to
``result.txt`` instead of being appended to ``loopdvr-seg.txt``.
"""

from __future__ import annotations

import argparse
import os
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from pydantic import ValidationError
from ultralytics import YOLO
from vonk_agent_protocol.job_inputs import RecipeJobInputManifest

sys.path.insert(0, "/opt/loopdvr")
from loopdvr.build import build_model, load_config  # noqa: E402
from loopdvr.inference import predict_image  # noqa: E402
from loopdvr.visualization import draw_predictions  # noqa: E402

INPUT_ROOT = Path("/inputs")
LOOPDVR = Path("/opt/loopdvr")
LOOPSEG_WEIGHTS = Path("/models/loopseg/loopseg-x.pth")
YOLO_WEIGHTS = Path("/models/yolo26/yolo26x-seg.pt")
VIDEO_MEDIA_TYPES = frozenset({"video/mp4", "video/quicktime", "video/webm", "video/x-matroska"})
VIDEO_SUFFIXES = frozenset({".mkv", ".mov", ".mp4", ".webm"})
MAX_MANIFEST_BYTES = 262144
CONF = 0.45
WARMUP = 20  # frames before the clock starts: the first ones carry CUDA start-up
VIDEO_NAME = "comparison.mp4"
RESULT_NAME = "result.txt"


def _load_video() -> Path:
    """The one declared ``video`` file of the job input manifest."""
    manifest_path = INPUT_ROOT / "manifest.json"
    if not INPUT_ROOT.is_dir() or INPUT_ROOT.is_symlink():
        raise SystemExit("/inputs must be a directory containing the declared job inputs")
    if (
        manifest_path.is_symlink()
        or not manifest_path.is_file()
        or manifest_path.stat().st_size > MAX_MANIFEST_BYTES
    ):
        raise SystemExit("a regular, bounded Vonk job input manifest is required")
    try:
        manifest = RecipeJobInputManifest.model_validate_json(manifest_path.read_bytes())
    except (OSError, ValidationError) as error:
        raise SystemExit(f"invalid Vonk job input manifest: {error}") from error
    declared = [item for item in manifest.files if item.slot == "video"]
    if len(manifest.files) != 1 or len(declared) != 1:
        raise SystemExit("exactly one declared video file is required")
    item = declared[0]
    if item.media_type not in VIDEO_MEDIA_TYPES or Path(item.name).suffix.lower() not in VIDEO_SUFFIXES:
        raise SystemExit("the video must be an mp4, mov, webm or mkv file")
    if {entry.name for entry in INPUT_ROOT.iterdir()} != {item.name, "manifest.json"}:
        raise SystemExit("job input files do not match the manifest")
    path = INPUT_ROOT / item.name
    if path.is_symlink() or not path.is_file():
        raise SystemExit("the declared video must be a regular file")
    if path.stat().st_size != item.size_bytes or item.size_bytes < 1:
        raise SystemExit("video size does not match the job manifest")
    return path


def _job_deadline() -> float:
    try:
        seconds = int(os.environ["VONK_JOB_TIMEOUT_SECONDS"])
    except (KeyError, ValueError) as error:
        raise SystemExit("job must declare VONK_JOB_TIMEOUT_SECONDS") from error
    if not 1 <= seconds <= 3600:
        raise SystemExit("job timeout must be between 1 and 3600 seconds")
    return time.monotonic() + seconds


def timed(fn, *args, **kw):
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    out = fn(*args, **kw)
    torch.cuda.synchronize()
    return out, (time.perf_counter() - t0) * 1000


def label(img, text, sub):
    cv2.rectangle(img, (0, 0), (img.shape[1], 64), (20, 20, 20), -1)
    cv2.putText(img, text, (16, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (245, 245, 245), 2, cv2.LINE_AA)
    cv2.putText(img, sub, (16, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1, cv2.LINE_AA)
    return img


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-mime", choices=["video/mp4"], required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    deadline = _job_deadline()
    source = _load_video()
    for weights in (LOOPSEG_WEIGHTS, YOLO_WEIGHTS):
        if not weights.is_file():
            raise SystemExit(f"the pinned checkpoint {weights} is missing")

    cfg = load_config(LOOPDVR / "configs/loopseg/loopseg-x.yaml")
    loop = build_model(cfg, LOOPSEG_WEIGHTS, "cuda").eval()
    yolo = YOLO(str(YOLO_WEIGHTS))

    cap = cv2.VideoCapture(str(source))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    size = f"{int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="vonk-loopdvr-") as scratch_name:
        scratch = Path(scratch_name)
        raw, out = scratch / "raw.mp4", scratch / VIDEO_NAME
        writer = None
        t_loop, t_yolo, n = [], [], 0
        while True:
            if time.monotonic() >= deadline:
                raise SystemExit(f"the comparison exceeded the declared job budget after {n} frames")
            ok, frame = cap.read()
            if not ok:
                break
            pil = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            with torch.autocast("cuda", dtype=torch.float16):
                pred, ms_l = timed(predict_image, loop, cfg, pil, threshold=CONF)
            res, ms_y = timed(yolo.predict, frame, imgsz=640, conf=CONF, half=True, verbose=False)
            res = res[0]
            t_loop.append(ms_l)
            t_yolo.append(ms_y)
            left = cv2.cvtColor(np.asarray(draw_predictions(pil, pred, CONF).convert("RGB")), cv2.COLOR_RGB2BGR)
            right = res.plot()
            h, w = frame.shape[:2]
            half = (w // 2, h // 2)
            left = label(cv2.resize(left, half), "LoopSeg-X (LoopDVR)", f"{ms_l:.1f} ms per frame")
            right = label(cv2.resize(right, half), "YOLO26x-seg (Ultralytics)", f"{ms_y:.1f} ms per frame")
            both = np.hstack([left, right])
            if writer is None:
                writer = cv2.VideoWriter(str(raw), cv2.VideoWriter_fourcc(*"mp4v"), fps, both.shape[1::-1])
            writer.write(both)
            n += 1
        cap.release()
        if writer is None:
            raise SystemExit("the video has no decodable frames")
        writer.release()
        subprocess.run(
            ["ffmpeg", "-loglevel", "error", "-y", "-i", str(raw), "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
             "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", str(out)],
            check=True,
            cwd=scratch,
        )
        timed_loop = t_loop[WARMUP:] or t_loop
        timed_yolo = t_yolo[WARMUP:] or t_yolo
        ml, my = statistics.median(timed_loop), statistics.median(timed_yolo)
        line = (
            f"frames {n} ({size}): LoopSeg-X {ml:.1f} ms ({1000 / ml:.0f} FPS), YOLO26x-seg {my:.1f} ms "
            f"({1000 / my:.0f} FPS), median over {len(timed_loop)} frames after up to {WARMUP} warm-up frames; "
            f"peak GPU memory {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB; torch {torch.__version__}\n"
        )
        (scratch / RESULT_NAME).write_text(line)
        os.replace(out, args.output_dir / VIDEO_NAME)
        os.replace(scratch / RESULT_NAME, args.output_dir / RESULT_NAME)


if __name__ == "__main__":
    main()

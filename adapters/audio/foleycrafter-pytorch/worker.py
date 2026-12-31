"""FoleyCrafter inference worker: silent video (+ optional prompts) to mono 16 kHz WAV.

Follows ``inference.py`` and ``app.py`` using PyAV instead of ``moviepy``, reading all checkpoints
from the recipe's offline mounts with ``weights_only=True``. The onset detector checkpoint stores
an optimizer learning rate as a numpy float64 scalar; only those exact numpy/codecs globals are
allow-listed for loading it.
"""

from __future__ import annotations

import argparse
import codecs
import wave
from collections import OrderedDict
from pathlib import Path
from typing import Any

import av
import numpy as np
import torch
import torchvision
from diffusers import ControlNetModel, PNDMScheduler
from diffusers.models import AutoencoderKL
from foleycrafter.models.auffusion_unet import UNet2DConditionModel as AfUNet2DConditionModel
from foleycrafter.models.time_detector.model import VideoOnsetNet
from foleycrafter.pipelines.auffusion_pipeline import Generator, denormalize_spectrogram
from foleycrafter.pipelines.pipeline_controlnet import StableDiffusionControlNetPipeline
from transformers import (
    CLIPImageProcessor,
    CLIPTextModel,
    CLIPTokenizer,
    CLIPVisionModelWithProjection,
)

TARGET_ROOT = Path("/models/target")
AUFFUSION_ROOT = Path("/models/auffusion")
IMAGE_ENCODER_ROOT = Path("/models/ip-adapter-image-encoder/models/image_encoder")
DEVICE = "cuda"
MAX_FRAME_NUMS = 150
MAX_DURATION_SECONDS = 10.0
SAMPLING_RATE = 16000
MAX_SAMPLES = 160000
SAMPLE_WIDTH_BYTES = 2

VIDEO_TRANSFORM = torchvision.transforms.Compose(
    [
        torchvision.transforms.Resize((128, 128)),
        torchvision.transforms.CenterCrop((112, 112)),
        torchvision.transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]
)


def read_video_frames(video_path: Path, max_frames: int = MAX_FRAME_NUMS) -> tuple[np.ndarray, float]:
    """Decode RGB frames with PyAV and sample ``max_frames`` evenly spaced frames."""
    frames: list[np.ndarray] = []
    duration = 0.0
    with av.open(str(video_path)) as container:
        if not container.streams.video:
            raise SystemExit(f"video has no video stream: {video_path.name}")
        stream = container.streams.video[0]
        if container.duration is not None:
            duration = float(container.duration) / av.time_base
        elif stream.duration is not None and stream.time_base is not None:
            duration = float(stream.duration * stream.time_base)
        for frame in container.decode(video=0):
            if frame.time is not None and frame.time > MAX_DURATION_SECONDS:
                break
            frames.append(frame.to_ndarray(format="rgb24"))
    if not frames:
        raise SystemExit(f"video contains no decodable frames: {video_path.name}")
    if duration <= 0.0:
        duration = MAX_DURATION_SECONDS
    duration = min(duration, MAX_DURATION_SECONDS)
    indices = np.linspace(0, len(frames) - 1, max_frames, dtype=int)
    return np.stack([frames[i] for i in indices], axis=0), duration


def _strip_module_prefix(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    if not state_dict:
        return state_dict
    if any(k.startswith("module.") for k in state_dict):
        return OrderedDict((k[7:] if k.startswith("module.") else k, v) for k, v in state_dict.items())
    return state_dict


def _time_detector_checkpoint_globals() -> list[Any]:
    """Minimal ``safe_globals`` allowlist for ``timestamp_detector.pth.tar``.

    The checkpoint embeds optimizer ``param_groups[0]['lr']`` as a NumPy float64 scalar;
    PyTorch's WeightsUnpickler needs ``type(np.dtype("float64"))`` (``Float64DType``) for BUILD
    on the unpickled dtype, ``codecs.encode`` for protocol-2 byte payloads, and the callable
    returned by ``np.float64(0).__reduce__()[0]`` mapped to ``numpy.core.multiarray.scalar``
    so loading works warning-free on both NumPy 1.x and 2.x.
    """
    scalar_fn = np.float64(0).__reduce__()[0]
    return [
        (scalar_fn, "numpy.core.multiarray.scalar"),
        np.dtype,
        type(np.dtype("float64")),
        codecs.encode,
    ]


def load_time_detector(checkpoint_path: Path) -> VideoOnsetNet:
    """Load VideoOnsetNet with weights_only=True and the checkpoint's numpy scalar globals."""
    detector = VideoOnsetNet(False)
    with torch.serialization.safe_globals(_time_detector_checkpoint_globals()):
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    state_dict = _strip_module_prefix(checkpoint["state_dict"])
    detector.load_state_dict(state_dict, strict=True)
    return detector.to(DEVICE).eval()


def build_pipeline(semantic_scale: float) -> StableDiffusionControlNetPipeline:
    """Construct FoleyCrafter's Auffusion+ControlNet+IP-Adapter pipeline from local mounts."""
    auffusion = str(AUFFUSION_ROOT)
    vae = AutoencoderKL.from_pretrained(auffusion, subfolder="vae", local_files_only=True)
    unet = AfUNet2DConditionModel.from_pretrained(auffusion, subfolder="unet", local_files_only=True)
    scheduler = PNDMScheduler.from_pretrained(auffusion, subfolder="scheduler", local_files_only=True)
    tokenizer = CLIPTokenizer.from_pretrained(auffusion, subfolder="tokenizer", local_files_only=True)
    text_encoder = CLIPTextModel.from_pretrained(auffusion, subfolder="text_encoder", local_files_only=True)
    controlnet = ControlNetModel.from_unet(unet, conditioning_channels=1)

    temporal_ckpt = torch.load(TARGET_ROOT / "temporal_adapter.ckpt", map_location="cpu", weights_only=True)
    if "state_dict" in temporal_ckpt:
        temporal_ckpt = temporal_ckpt["state_dict"]
    controlnet.load_state_dict(_strip_module_prefix(temporal_ckpt), strict=False)

    pipe = StableDiffusionControlNetPipeline(
        vae=vae,
        controlnet=controlnet,
        unet=unet,
        scheduler=scheduler,
        tokenizer=tokenizer,
        text_encoder=text_encoder,
        feature_extractor=None,
        safety_checker=None,
        requires_safety_checker=False,
    ).to(DEVICE)

    pipe.load_ip_adapter(
        str(TARGET_ROOT / "semantic"),
        subfolder="",
        weight_name="semantic_adapter.bin",
        image_encoder_folder=None,
    )
    pipe.set_ip_adapter_scale(semantic_scale)
    return pipe


def write_wav(path: Path, samples: np.ndarray, sampling_rate: int = SAMPLING_RATE) -> None:
    """Write mono 16-bit PCM WAV from int16 samples emitted by FoleyCrafter's vocoder."""
    pcm = np.asarray(samples)
    if pcm.dtype != np.int16:
        if not np.isfinite(pcm).all():
            raise SystemExit("FoleyCrafter produced a non-finite sample")
        pcm = np.round(np.clip(pcm, -1.0, 1.0) * 32767.0).astype("<i2")
    else:
        pcm = pcm.astype("<i2", copy=False)
    with wave.open(str(path), "wb") as stream:
        stream.setnchannels(1)
        stream.setsampwidth(SAMPLE_WIDTH_BYTES)
        stream.setframerate(sampling_rate)
        stream.writeframes(pcm.tobytes())


def synthesize(
    *,
    video: Path,
    prompt: str,
    negative_prompt: str,
    seed: int,
    steps: int,
    guidance_scale: float,
    temporal_scale: float,
    semantic_scale: float,
) -> np.ndarray:
    frames, duration = read_video_frames(video, max_frames=MAX_FRAME_NUMS)
    vocoder = Generator.from_pretrained(str(TARGET_ROOT), subfolder="vocoder").to(DEVICE)
    time_detector = load_time_detector(TARGET_ROOT / "timestamp_detector.pth.tar")
    pipe = build_pipeline(semantic_scale)
    image_processor = CLIPImageProcessor()
    image_encoder = CLIPVisionModelWithProjection.from_pretrained(
        str(IMAGE_ENCODER_ROOT), local_files_only=True
    ).to(DEVICE).eval()

    generator = torch.Generator(device=DEVICE).manual_seed(seed)
    with torch.inference_mode():
        time_frames = torch.from_numpy(frames).float().permute(0, 3, 1, 2).to(DEVICE)
        time_frames = VIDEO_TRANSFORM(time_frames)
        preds = torch.sigmoid(time_detector({"frames": time_frames.unsqueeze(0).permute(0, 2, 1, 3, 4)}))

        window = max(1, min(1024, int(1024 / 10 * duration)))
        time_condition = [
            -1.0 if preds[0][min(MAX_FRAME_NUMS - 1, int(i / window * MAX_FRAME_NUMS))].item() < 0.5 else 1.0
            for i in range(window)
        ]
        time_condition += [-1.0] * (1024 - len(time_condition))
        time_tensor = (
            torch.tensor(time_condition, dtype=torch.float32, device=DEVICE)
            .unsqueeze(0)
            .unsqueeze(0)
            .unsqueeze(0)
            .repeat(1, 1, 256, 1)
        )

        # Match app.py: sample every 10th frame for CLIP semantic conditioning.
        clip_frames = list(frames[::10])
        images = image_processor(images=clip_frames, return_tensors="pt").to(DEVICE)
        image_embeddings = image_encoder(**images).image_embeds
        image_embeddings = torch.mean(image_embeddings, dim=0, keepdim=True).unsqueeze(0).unsqueeze(0)
        if guidance_scale > 1.0:
            neg_image_embeddings = torch.zeros_like(image_embeddings)
            image_embeddings = torch.cat([neg_image_embeddings, image_embeddings], dim=1)

        sample = pipe(
            prompt=prompt,
            negative_prompt=negative_prompt,
            ip_adapter_image_embeds=image_embeddings,
            image=time_tensor,
            controlnet_conditioning_scale=temporal_scale,
            num_inference_steps=steps,
            guidance_scale=guidance_scale,
            height=256,
            width=1024,
            output_type="pt",
            generator=generator,
        )
        audio_img = sample.images[0]
        audio_spec = denormalize_spectrogram(audio_img)
        audio = vocoder.inference(audio_spec, lengths=MAX_SAMPLES)[0]
        keep = max(1, int(duration * SAMPLING_RATE))
        return audio[:keep]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--prompt-file", type=Path)
    parser.add_argument("--negative-prompt-file", type=Path)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--guidance-scale", type=float, required=True)
    parser.add_argument("--temporal-scale", type=float, required=True)
    parser.add_argument("--semantic-scale", type=float, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prompt = args.prompt_file.read_text(encoding="utf-8") if args.prompt_file else ""
    negative_prompt = (
        args.negative_prompt_file.read_text(encoding="utf-8") if args.negative_prompt_file else ""
    )
    samples = synthesize(
        video=args.video,
        prompt=prompt,
        negative_prompt=negative_prompt,
        seed=args.seed,
        steps=args.steps,
        guidance_scale=args.guidance_scale,
        temporal_scale=args.temporal_scale,
        semantic_scale=args.semantic_scale,
    )
    write_wav(args.output, samples, SAMPLING_RATE)


if __name__ == "__main__":
    main()

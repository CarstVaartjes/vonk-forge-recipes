"""ThinkSound inference worker: feature extraction + rectified-flow sampling -> stereo 44.1 kHz WAV.

Runs in its own process group with ``PYTHONPATH=/opt/thinksound``. Follows ``extract_latents.py``
and ``predict.py`` using PyAV instead of ``torio``/``ffmpeg`` and loading ``thinksound.ckpt``
(a Lightning training checkpoint carrying ``diffusion.*`` keys) and ``vae.ckpt`` (``autoencoder.*``)
with ``weights_only=True``. Feature encoders are released before loading the diffusion model to
keep peak GPU memory low.
"""

from __future__ import annotations

import argparse
import gc
import json
import wave
from pathlib import Path

import av
import numpy as np
import torch
import torch.nn.functional as F
from data_utils.v2a_utils.feature_utils_224 import FeaturesUtils
from ThinkSound.inference.sampling import sample_discrete_euler
from ThinkSound.models import create_model_from_config
from torchvision.transforms import v2

MODEL_CONFIG = Path("/opt/thinksound/ThinkSound/configs/model_configs/thinksound.json")
CKPT_PATH = Path("/models/target/thinksound.ckpt")
VAE_PATH = Path("/models/target/vae.ckpt")
SYNCHFORMER_PATH = Path("/models/target/synchformer_state_dict.pth")
DEVICE = "cuda"
# Upstream defaults.ini trains with bf16-mixed. Bare autocast("cuda") defaults to float16, which
# overflows T5-v1.1-XL activations to Inf/NaN and underflows SnakeBeta's 1e-9 epsilon to 0.
AMP_DTYPE = torch.bfloat16
SAMPLE_RATE = 44100
CHANNELS = 2
SAMPLE_WIDTH_BYTES = 2
CLIP_FPS = 8.0
SYNC_FPS = 25.0
SYNC_SIZE = 224


def pad_to_square(video_tensor: torch.Tensor) -> torch.Tensor:
    """Pad (T, C, H, W) tensor to square with zeros, matching vggsound_224_no_audio.py."""
    _, _, h, w = video_tensor.shape
    max_side = max(h, w)
    pad_h = max_side - h
    pad_w = max_side - w
    padding = (pad_w // 2, pad_w - pad_w // 2, pad_h // 2, pad_h - pad_h // 2)
    return F.pad(video_tensor, pad=padding, mode="constant", value=0)


def _sample_video_frames(video_path: Path, max_duration: float) -> tuple[list[np.ndarray], float]:
    """Decode video frames with PyAV and return RGB uint8 arrays plus effective duration."""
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
        target_end = min(duration, max_duration) if duration > 0 else max_duration
        for frame in container.decode(video=0):
            if frame.time is not None and frame.time > target_end:
                break
            frames.append(frame.to_ndarray(format="rgb24"))
    if not frames:
        raise SystemExit(f"video contains no decodable frames: {video_path.name}")
    if duration <= 0:
        duration = max_duration
    return frames, min(duration, max_duration)


def _resample_frames(frames: list[np.ndarray], count: int) -> torch.Tensor:
    """Uniformly resample decoded frames to ``count`` frames as uint8 (T, C, H, W)."""
    indices = np.linspace(0, len(frames) - 1, max(1, count), dtype=int)
    stacked = np.stack([frames[i] for i in indices], axis=0)
    return torch.from_numpy(stacked).permute(0, 3, 1, 2).contiguous()


def write_wav(path: Path, samples: np.ndarray, sampling_rate: int = SAMPLE_RATE) -> None:
    """Write stereo (2, N) float samples as 16-bit PCM WAV, peak-normalized like predict.py."""
    if samples.ndim != 2 or samples.shape[0] != CHANNELS:
        raise SystemExit(f"ThinkSound produced audio shape {samples.shape}; expected (2, N)")
    if not np.isfinite(samples).all():
        raise SystemExit("ThinkSound produced a non-finite sample")
    peak = float(np.max(np.abs(samples)))
    if peak > 0.0:
        samples = samples / peak
    pcm = np.round(np.clip(samples.T, -1.0, 1.0) * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as stream:
        stream.setnchannels(CHANNELS)
        stream.setsampwidth(SAMPLE_WIDTH_BYTES)
        stream.setframerate(sampling_rate)
        stream.writeframes(pcm.tobytes())


def extract_features(
    *,
    prompt: str,
    cot_prompt: str,
    video: Path | None,
    duration: float,
) -> tuple[dict[str, torch.Tensor | bool], float]:
    """Extract MetaCLIP, Synchformer, and T5-v1.1-XL features, then free the encoders."""
    extractor = FeaturesUtils(
        vae_ckpt=None,
        vae_config=None,
        synchformer_ckpt=str(SYNCHFORMER_PATH) if video is not None else None,
        enable_conditions=True,
        need_vae_encoder=False,
    )
    extractor = extractor.to(DEVICE).eval()

    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=AMP_DTYPE):
        metaclip_global_text, metaclip_text = extractor.encode_text([prompt])
        t5_features = extractor.encode_t5_text([cot_prompt])
        if video is not None:
            frames, effective_duration = _sample_video_frames(video, duration)
            duration = max(1.0, effective_duration)
            clip_count = max(1, int(CLIP_FPS * duration))
            sync_count = max(16, int(SYNC_FPS * duration))
            clip_frames = pad_to_square(_resample_frames(frames, clip_count))
            clip_pixels = extractor.clip_processor(images=clip_frames, return_tensors="pt")[
                "pixel_values"
            ].unsqueeze(0).to(DEVICE)
            metaclip_features = extractor.encode_video_with_clip(clip_pixels)

            sync_transform = v2.Compose(
                [
                    v2.Resize(SYNC_SIZE, interpolation=v2.InterpolationMode.BICUBIC),
                    v2.CenterCrop(SYNC_SIZE),
                    v2.ToImage(),
                    v2.ToDtype(torch.float32, scale=True),
                    v2.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
                ]
            )
            sync_frames = sync_transform(_resample_frames(frames, sync_count)).unsqueeze(0).to(
                DEVICE
            )
            sync_features = extractor.encode_video_with_sync(sync_frames)
            video_exist = True
        else:
            metaclip_features = torch.zeros((1, max(1, int(CLIP_FPS * duration)), 1024))
            sync_features = torch.zeros((1, 24 * max(1, int(duration)), 768))
            video_exist = False

    meta: dict[str, torch.Tensor | bool] = {
        "metaclip_features": metaclip_features[0].float().cpu(),
        "sync_features": sync_features[0].float().cpu(),
        "metaclip_global_text_features": metaclip_global_text[0].float().cpu(),
        "metaclip_text_features": metaclip_text[0].float().cpu(),
        "t5_features": t5_features[0].float().cpu(),
        "video_exist": video_exist,
    }
    del extractor
    gc.collect()
    torch.cuda.empty_cache()
    return meta, duration


def synthesize(
    *,
    prompt: str,
    cot_prompt: str,
    video: Path | None,
    duration: float,
    steps: int,
    cfg_scale: float,
    seed: int,
) -> np.ndarray:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)

    meta, duration = extract_features(
        prompt=prompt, cot_prompt=cot_prompt, video=video, duration=duration
    )

    clip_seq_len = int(meta["metaclip_features"].shape[0])  # type: ignore[union-attr]
    sync_seq_len = int(meta["sync_features"].shape[0])  # type: ignore[union-attr]
    latent_seq_len = max(1, round(SAMPLE_RATE / 64 / 32 * duration))

    model_config = json.loads(MODEL_CONFIG.read_text(encoding="utf-8"))
    model_config["sample_size"] = duration * model_config["sample_rate"]
    model_config["model"]["diffusion"]["config"]["clip_seq_len"] = clip_seq_len
    model_config["model"]["diffusion"]["config"]["sync_seq_len"] = sync_seq_len
    model_config["model"]["diffusion"]["config"]["latent_seq_len"] = latent_seq_len

    diffusion = create_model_from_config(model_config)
    raw_ckpt = torch.load(CKPT_PATH, map_location="cpu", weights_only=True)
    state_dict = raw_ckpt["state_dict"] if "state_dict" in raw_ckpt else raw_ckpt
    if any(k.startswith("diffusion.") for k in state_dict):
        state_dict = {
            k[len("diffusion.") :]: v
            for k, v in state_dict.items()
            if k.startswith("diffusion.")
        }
    diffusion.load_state_dict(state_dict, strict=True)

    raw_vae = torch.load(VAE_PATH, map_location="cpu", weights_only=True)
    vae_dict = raw_vae["state_dict"] if "state_dict" in raw_vae else raw_vae
    vae_state = {
        k[len("autoencoder.") :]: v
        for k, v in vae_dict.items()
        if k.startswith("autoencoder.")
    }
    diffusion.pretransform.load_state_dict(vae_state, strict=True)
    diffusion.model.model.update_seq_lengths(latent_seq_len, clip_seq_len, sync_seq_len)
    diffusion = diffusion.to(DEVICE).eval()

    device_meta = {
        k: (v.to(DEVICE) if isinstance(v, torch.Tensor) else torch.tensor(v, device=DEVICE))
        for k, v in meta.items()
    }
    with torch.inference_mode():
        with torch.amp.autocast("cuda", dtype=AMP_DTYPE):
            conditioning = diffusion.conditioner([device_meta], DEVICE)
            if not bool(meta["video_exist"]):
                conditioning["metaclip_features"][:] = diffusion.model.model.empty_clip_feat
                conditioning["sync_features"][:] = diffusion.model.model.empty_sync_feat
            cond_inputs = diffusion.get_conditioning_inputs(conditioning)
            noise = torch.randn([1, diffusion.io_channels, latent_seq_len], device=DEVICE)
            fakes = sample_discrete_euler(
                diffusion.model, noise, steps, **cond_inputs, cfg_scale=cfg_scale, batch_cfg=True
            )
        if diffusion.pretransform is not None:
            # Decode outside autocast so the Oobleck autoencoder (SnakeBeta) runs in float32.
            fakes = diffusion.pretransform.decode(fakes.float())
        return fakes.float().cpu()[0].numpy()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompt-file", type=Path, required=True)
    parser.add_argument("--cot-prompt-file", type=Path)
    parser.add_argument("--video", type=Path)
    parser.add_argument("--duration-seconds", type=float, required=True)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--cfg-scale", type=float, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prompt = args.prompt_file.read_text(encoding="utf-8")
    cot_prompt = (
        args.cot_prompt_file.read_text(encoding="utf-8") if args.cot_prompt_file else prompt
    )
    samples = synthesize(
        prompt=prompt,
        cot_prompt=cot_prompt,
        video=args.video,
        duration=args.duration_seconds,
        steps=args.steps,
        cfg_scale=args.cfg_scale,
        seed=args.seed,
    )
    write_wav(args.output, samples, SAMPLE_RATE)


if __name__ == "__main__":
    main()

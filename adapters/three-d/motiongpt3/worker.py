"""MotionGPT3 text-to-motion runtime, executed once per job request.

``run.py`` launches this module in its own process group with ``PYTHONPATH`` pointing at
``/opt/vonk/motiongpt3`` (containing the pinned ``motGPT`` and ``mot_code`` packages).
It instantiates only ``MldVae`` and ``MLM`` with the exact HumanML3D configuration from
``configs/test.yaml`` and ``configs/default.yaml``, loads the ``motiongpt3.ckpt`` state dict
with ``weights_only=True``, runs deterministic text-to-motion generation on CUDA, recovers
22-joint XYZ positions with ``recover_from_ric``, and writes ``motion.npz``.
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np
import torch
from motGPT.archs.mld_vae import MldVae
from motGPT.archs.motgpt_lm import MLM
from motGPT.data.humanml.scripts.motion_process import recover_from_ric

FPS = 20
JOINTS = 22
NFEATS = 263
CODE_NUM = 512


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _build_models(mot_gpt2_dir: Path) -> tuple[MldVae, MLM]:
    ablation = {
        "MLP_DIST": False,
        "PE_TYPE": "mld",
        "DIFF_PE_TYPE": "mld",
        "SKIP_CONNECT": True,
    }
    vae = MldVae(
        ablation=ablation,
        nfeats=NFEATS,
        latent_dim=[1, 256],
        ff_size=1024,
        num_layers=9,
        num_heads=4,
        dropout=0.1,
        arch="encoder_decoder",
        normalize_before=False,
        activation="gelu",
        position_embedding="learned",
        datatype="humanml3d",
    )
    diffhead = {
        "target": "motGPT.diffusion.diffloss.DiffLoss",
        "params": {
            "width": 1024,
            "depth": 3,
            "multi_hidden": True,
            "num_sampling_steps": "100",
            "noise_schedule": "scaled_linear",
            "learn_sigma": False,
            "sigma_small": True,
            "grad_checkpointing": False,
        },
    }
    lm = MLM(
        model_path=str(mot_gpt2_dir),
        model_type="gpt2",
        stage="lm_pretrain",
        motion_codebook_size=CODE_NUM,
        mot_factor=1.0,
        attention_mode="all",
        ablation=ablation,
        diffhead=diffhead,
        diffusion_batch_mul=4,
        guidance_uncondp=0.1,
        predict_epsilon=True,
        guidance_scale=3.0,
        fake_latent_mode="learnable_zero",
        motion_holder_repeat=4,
        holder_num_in_input=4,
        motion_holder_seq_mode="withse",
        with_hid_norm=False,
        with_vae_latent_norm=True,
        vae_latent_channels=vae.latent_dim,
        vae_latent_size=vae.latent_size,
    )
    return vae, lm


def _load_weights(vae: MldVae, lm: MLM, checkpoint_path: Path) -> None:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    state_dict = checkpoint["state_dict"]
    vae_state = {
        key[len("vae.") :]: value
        for key, value in state_dict.items()
        if key.startswith("vae.")
    }
    lm_state = {
        key[len("lm.") :]: value
        for key, value in state_dict.items()
        if key.startswith("lm.")
    }
    if not vae_state or not lm_state:
        raise SystemExit("motiongpt3.ckpt is missing vae.* or lm.* weights")
    vae.load_state_dict(vae_state, strict=True)
    lm.load_state_dict(lm_state, strict=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--mot-gpt2-dir", type=Path, required=True)
    parser.add_argument("--mean", type=Path, required=True)
    parser.add_argument("--std", type=Path, required=True)
    parser.add_argument("--prompt-file", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--frames", type=int, required=True)
    parser.add_argument("--guidance-scale", type=float, required=True)
    parser.add_argument("--output-npz", type=Path, required=True)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("MotionGPT3 requires a CUDA device")

    prompt = args.prompt_file.read_text(encoding="utf-8").strip()
    mean_np = np.load(args.mean, allow_pickle=False).astype(np.float32)
    std_np = np.load(args.std, allow_pickle=False).astype(np.float32)
    if mean_np.shape != (NFEATS,) or std_np.shape != (NFEATS,):
        raise SystemExit(
            f"HumanML3D mean/std must have shape ({NFEATS},), got {mean_np.shape} and {std_np.shape}"
        )

    _seed_everything(args.seed)
    device = torch.device("cuda")
    vae, lm = _build_models(args.mot_gpt2_dir)
    _load_weights(vae, lm, args.checkpoint)
    vae = vae.to(device).eval()
    lm = lm.to(device).eval()

    mean = torch.from_numpy(mean_np).to(device)
    std = torch.from_numpy(std_np).to(device)
    lengths = [args.frames]

    with torch.no_grad():
        outputs = lm.generate_conditional(
            [prompt],
            lengths=lengths,
            stage="test",
            task="t2m",
        )
        sampled_latents, _ = lm.sample_tokens(
            outputs,
            device,
            temperature=1.0,
            cfg=args.guidance_scale,
            vae_mean_std_inv=vae.mean_std_inv,
        )
        sampled_latents = sampled_latents.reshape(
            len(lengths), vae.latent_size, -1
        ).permute(1, 0, 2)
        feats_norm = vae.decode(sampled_latents, lengths)
        feats = feats_norm * std + mean
        joints = recover_from_ric(feats.float(), JOINTS)

    joints_np = joints[0, : args.frames].detach().cpu().numpy().astype(np.float32)
    feats_np = feats[0, : args.frames].detach().cpu().numpy().astype(np.float32)
    if not (np.isfinite(joints_np).all() and np.isfinite(feats_np).all()):
        raise SystemExit("MotionGPT3 produced non-finite motion values")

    args.output_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output_npz,
        joints=joints_np,
        features=feats_np,
        fps=np.array(FPS, dtype=np.int32),
        frames=np.array(args.frames, dtype=np.int32),
        seed=np.array(args.seed, dtype=np.int64),
        prompt=np.array(prompt),
    )


if __name__ == "__main__":
    main()

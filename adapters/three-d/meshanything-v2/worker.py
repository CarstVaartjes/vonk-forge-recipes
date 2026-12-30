"""MeshAnything V2 worker: sample a surface point cloud with normals and run AMT retopology.

run.py starts this in its own process group with the creator's source on ``PYTHONPATH`` and a
working directory holding the ``MeshAnything/miche`` symlink its point-cloud encoder reads
``shapevae-256.yaml`` from. Weights are loaded directly from ``model.safetensors`` without any
Hugging Face Hub access.
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np
import torch
import trimesh
from safetensors.torch import load_file

from MeshAnything.models.meshanything_v2 import MeshAnythingV2

# Upstream main.py / mesh_to_pc.py sample count.
PC_NUM = 8192


def sample_normalized_pc_normal(mesh: trimesh.Trimesh, num_points: int = PC_NUM) -> np.ndarray:
    """Sample surface points with unit normals and normalise coordinates to [-0.9995, 0.9995]."""
    points, face_idx = mesh.sample(num_points, return_index=True)
    normals = np.asarray(mesh.face_normals[face_idx], dtype=np.float32)
    norms = np.linalg.norm(normals, axis=-1, keepdims=True)
    valid = norms[:, 0] > 1e-6
    if not np.all(valid):
        # Replace degenerate zero-normal samples with +Y to match upstream unit-normal assertion.
        normals = normals.copy()
        normals[~valid] = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        norms = np.linalg.norm(normals, axis=-1, keepdims=True)
    normals = normals / norms

    pc_coor = np.asarray(points, dtype=np.float32)
    bounds = np.array([pc_coor.min(axis=0), pc_coor.max(axis=0)])
    pc_coor = pc_coor - (bounds[0] + bounds[1])[None, :] / 2.0
    max_abs = float(np.abs(pc_coor).max())
    if not np.isfinite(max_abs) or max_abs <= 0.0:
        raise SystemExit("sampled point cloud has degenerate extent")
    pc_coor = pc_coor / max_abs * 0.9995
    return np.concatenate([pc_coor, normals], axis=-1).astype(np.float16)


# Upstream model.safetensors stores only transformer.lm_head.weight and records
# transformer.model.decoder.embed_tokens.weight -> transformer.lm_head.weight in its
# safetensors metadata because OPT ties input and output embeddings.
TIED_EMBED_WEIGHT = "transformer.model.decoder.embed_tokens.weight"
TIED_LM_HEAD_WEIGHT = "transformer.lm_head.weight"


def _load_checkpoint(model: MeshAnythingV2, state_dict: dict[str, torch.Tensor]) -> None:
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if unexpected:
        raise SystemExit(f"unexpected checkpoint keys: {unexpected[:8]}")
    if missing == [TIED_EMBED_WEIGHT] and TIED_LM_HEAD_WEIGHT in state_dict:
        embed_tokens = model.transformer.model.decoder.embed_tokens
        lm_head = model.transformer.lm_head
        if embed_tokens.weight.data_ptr() != lm_head.weight.data_ptr():
            embed_tokens.weight = lm_head.weight
        model.transformer.tie_weights()
        if (
            model.transformer.model.decoder.embed_tokens.weight.data_ptr()
            != model.transformer.lm_head.weight.data_ptr()
        ):
            raise SystemExit(
                f"tied checkpoint weights are not aliased: {TIED_EMBED_WEIGHT} != {TIED_LM_HEAD_WEIGHT}"
            )
        missing = []
    if missing:
        raise SystemExit(f"missing checkpoint keys: {missing[:8]}")


def build_model(config_path: Path, checkpoint_path: Path) -> MeshAnythingV2:
    model = MeshAnythingV2(config={"opt_config_path": str(config_path)})
    state_dict = load_file(str(checkpoint_path), device="cpu")
    _load_checkpoint(model, state_dict)
    return model.eval().half().cuda()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mesh", type=Path, required=True)
    parser.add_argument("--sampling", choices=("greedy", "sample"), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    mesh = trimesh.load(str(args.mesh), force="mesh")
    pc_normal = sample_normalized_pc_normal(mesh)
    model = build_model(args.config, args.checkpoint)
    input_tensor = torch.from_numpy(pc_normal).unsqueeze(0).cuda()

    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        outputs = model(input_tensor, sampling=(args.sampling == "sample"))

    recon_mesh = outputs[0]
    valid_mask = torch.all(~torch.isnan(recon_mesh.reshape((-1, 9))), dim=1)
    recon_mesh = recon_mesh[valid_mask]
    if recon_mesh.shape[0] == 0:
        raise SystemExit("MeshAnything V2 generated no valid triangles")

    vertices = recon_mesh.reshape(-1, 3).float().cpu().numpy()
    triangles = np.arange(len(vertices), dtype=np.int64).reshape(-1, 3)
    result = trimesh.Trimesh(vertices=vertices, faces=triangles, process=False)
    result.merge_vertices()
    result.update_faces(result.nondegenerate_faces())
    result.update_faces(result.unique_faces())
    result.remove_unreferenced_vertices()
    result.fix_normals()
    if len(result.vertices) == 0 or len(result.faces) == 0:
        raise SystemExit("MeshAnything V2 generated an empty mesh after cleanup")

    np.savez(args.output, vertices=result.vertices, faces=result.faces)


if __name__ == "__main__":
    main()

"""GPU worker for Hunyuan3D-Part (P3-SAM segmentation and X-Part part generation).

Installs the pure-PyTorch ``spconv.pytorch`` / ``torch_scatter`` shims before importing any
upstream ``partgen`` or ``P3-SAM`` module. Loads weights exclusively from safetensors under
``/models/target`` with zero Hugging Face network calls.
"""

from __future__ import annotations

import argparse
import colorsys
import gc
import json
import os
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import trimesh

SOURCE_ROOT = Path("/opt/hunyuan3d-part")
TAB20_RGB: tuple[tuple[int, int, int], ...] = (
    (31, 119, 180),
    (174, 199, 232),
    (255, 127, 14),
    (255, 187, 120),
    (44, 160, 44),
    (152, 223, 138),
    (214, 39, 40),
    (255, 152, 150),
    (148, 103, 189),
    (197, 176, 213),
    (140, 86, 75),
    (196, 156, 148),
    (227, 119, 194),
    (247, 182, 210),
    (127, 127, 127),
    (199, 199, 199),
    (188, 189, 34),
    (219, 219, 141),
    (23, 190, 207),
    (158, 218, 229),
)


def _palette(count: int) -> list[list[int]]:
    colors: list[list[int]] = []
    for idx in range(count):
        if idx < len(TAB20_RGB):
            colors.append(list(TAB20_RGB[idx]))
        else:
            hue = (idx * 0.618033988749895) % 1.0
            r, g, b = colorsys.hsv_to_rgb(hue, 0.72, 0.90)
            colors.append([int(round(r * 255)), int(round(g * 255)), int(round(b * 255))])
    return colors


def _seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


UNASSIGNED_RGB: tuple[int, int, int] = (128, 128, 128)


def _remap_face_labels(face_ids: np.ndarray) -> tuple[np.ndarray, list[int]]:
    """Remap non-negative part IDs to 0..K-1 while preserving unassigned faces as -1."""
    labels = np.asarray(face_ids, dtype=np.int64).reshape(-1)
    unique_ids = sorted(int(v) for v in np.unique(labels) if int(v) >= 0)
    remap = {old_id: idx for idx, old_id in enumerate(unique_ids)}
    remapped = np.array(
        [remap[int(v)] if int(v) >= 0 else -1 for v in labels],
        dtype=np.int64,
    )
    return remapped, unique_ids


def _build_segmented_glb(
    mesh: trimesh.Trimesh, face_ids: np.ndarray, palette: list[list[int]]
) -> trimesh.Trimesh:
    """Split vertices per face so glTF vertex colors render sharp part boundaries."""
    vertices = np.asarray(mesh.vertices, dtype=np.float32)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    split_vertices = vertices[faces.reshape(-1)]
    split_faces = np.arange(len(split_vertices), dtype=np.int64).reshape(-1, 3)
    labels = np.asarray(face_ids, dtype=np.int64).reshape(-1)
    palette_arr = np.asarray(palette, dtype=np.uint8)
    rgba = np.empty((len(labels), 4), dtype=np.uint8)
    assigned = labels >= 0
    if assigned.any():
        safe_idx = np.clip(labels[assigned], 0, max(len(palette_arr) - 1, 0))
        rgba[assigned, :3] = palette_arr[safe_idx]
    if (~assigned).any():
        rgba[~assigned, :3] = np.asarray(UNASSIGNED_RGB, dtype=np.uint8)
    rgba[:, 3] = 255
    vertex_colors = np.repeat(rgba, 3, axis=0)
    return trimesh.Trimesh(
        vertices=split_vertices,
        faces=split_faces,
        vertex_colors=vertex_colors,
        process=False,
    )


def _style_generated_scene(scene: trimesh.Scene, seed: int) -> tuple[trimesh.Scene, list[list[float]]]:
    """Attach deterministic per-part base-color PBR materials and collect part AABBs."""
    styled = trimesh.Scene()
    geometries = [
        (name, geom)
        for name, geom in scene.geometry.items()
        if isinstance(geom, trimesh.Trimesh) and len(geom.faces) > 0 and len(geom.vertices) > 0
    ]
    if not geometries:
        raise RuntimeError("X-Part generated zero non-empty part meshes")
    rng = random.Random(seed)
    palette = _palette(len(geometries))
    rng.shuffle(palette)
    bboxes: list[list[float]] = []
    for idx, (_name, geom) in enumerate(geometries):
        rgb = palette[idx]
        part = trimesh.Trimesh(
            vertices=np.asarray(geom.vertices, dtype=np.float32),
            faces=np.asarray(geom.faces, dtype=np.int64),
            process=False,
        )
        part.visual = trimesh.visual.TextureVisuals(
            material=trimesh.visual.material.PBRMaterial(
                baseColorFactor=[rgb[0], rgb[1], rgb[2], 255],
                metallicFactor=0.0,
                roughnessFactor=0.7,
            )
        )
        styled.add_geometry(part, node_name=f"part_{idx:02d}", geom_name=f"part_{idx:02d}")
        bounds = np.asarray(part.bounds, dtype=np.float64)
        bboxes.append([float(v) for v in (*bounds[0], *bounds[1])])
    return styled, bboxes


def _release_cuda_memory() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _predict_bboxes(
    mesh_path: Path,
    model_dir: Path,
    prompt_num: int,
    threshold: float,
    seed: int,
) -> np.ndarray:
    from partgen.bbox_estimator.auto_mask_api import AutoMask

    mesh = trimesh.load(str(mesh_path), force="mesh")
    if not isinstance(mesh, trimesh.Trimesh) or len(mesh.faces) == 0:
        raise RuntimeError("input mesh contains no triangle faces")
    auto_mask = AutoMask(
        ckpt_path=str(model_dir / "p3sam" / "p3sam.safetensors"),
        prompt_num=prompt_num,
        threshold=threshold,
        post_process=True,
    )
    try:
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            aabb, _face_ids, _out_mesh = auto_mask.predict_aabb(
                mesh,
                prompt_num=prompt_num,
                threshold=threshold,
                post_process=True,
                show_info=False,
                seed=seed,
            )
        bboxes = np.asarray(aabb, dtype=np.float64).copy()
    finally:
        del auto_mask
        _release_cuda_memory()
    if bboxes.size == 0:
        raise RuntimeError("P3-SAM predicted zero part bounding boxes")
    return bboxes


def _load_component(model_dir: Path, name: str) -> Any:
    from easydict import EasyDict
    from partgen.utils.misc import instantiate_from_config
    from safetensors.torch import load_file

    config_path = model_dir / name / "config.json"
    config = EasyDict(json.loads(config_path.read_text(encoding="utf-8")))
    module = instantiate_from_config(config)
    ckpt_path = model_dir / name / f"{name}.safetensors"
    state = load_file(str(ckpt_path), device="cpu")
    try:
        module.load_state_dict(state, assign=True)
    finally:
        del state
    gc.collect()
    module.to(device="cuda", dtype=torch.float32)
    return module


def _load_partformer_pipeline(model_dir: Path) -> Any:
    from easydict import EasyDict
    from partgen.partformer_pipeline import PartFormerPipeline
    from partgen.utils.misc import instantiate_from_config

    model = _load_component(model_dir, "model")
    conditioner = _load_component(model_dir, "conditioner")
    vae = _load_component(model_dir, "shapevae")
    scheduler_config = EasyDict(
        json.loads((model_dir / "scheduler" / "config.json").read_text(encoding="utf-8"))
    )
    scheduler = instantiate_from_config(scheduler_config)
    pipeline = PartFormerPipeline(
        vae=vae,
        model=model,
        scheduler=scheduler,
        conditioner=conditioner,
        bbox_predictor=None,
        verbose=False,
    )
    pipeline.to(device="cuda", dtype=torch.float32)
    _release_cuda_memory()
    return pipeline


def _run_segment(
    mesh_path: Path,
    model_dir: Path,
    prompt_num: int,
    threshold: float,
    seed: int,
    output_glb: Path,
    output_meta: Path,
) -> None:
    from partgen.bbox_estimator.auto_mask_api import AutoMask

    mesh = trimesh.load(str(mesh_path), force="mesh", process=False)
    if not isinstance(mesh, trimesh.Trimesh) or len(mesh.faces) == 0:
        raise RuntimeError("input mesh contains no triangle faces")
    auto_mask = AutoMask(
        ckpt_path=str(model_dir / "p3sam" / "p3sam.safetensors"),
        prompt_num=prompt_num,
        threshold=threshold,
        post_process=True,
    )
    try:
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            aabb, face_ids, out_mesh = auto_mask.predict_aabb(
                mesh,
                prompt_num=prompt_num,
                threshold=threshold,
                post_process=True,
                show_info=False,
                seed=seed,
            )
    finally:
        del auto_mask
        _release_cuda_memory()
    remapped, unique_ids = _remap_face_labels(face_ids)
    palette = _palette(max(len(unique_ids), 1))
    segmented = _build_segmented_glb(out_mesh, remapped, palette)
    segmented.export(str(output_glb), file_type="glb")
    bboxes = [
        [float(v) for v in np.asarray(box, dtype=np.float64).reshape(-1)]
        for box in np.asarray(aabb)
    ]
    payload: dict[str, Any] = {
        "mode": "segment",
        "part_count": len(unique_ids),
        "seed": seed,
        "prompt_num": prompt_num,
        "threshold": threshold,
        "bboxes": bboxes,
        "palette": palette,
        "face_labels": [int(v) for v in remapped.tolist()],
    }
    output_meta.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _run_generate(
    mesh_path: Path,
    model_dir: Path,
    num_inference_steps: int,
    guidance_scale: float,
    octree_resolution: int,
    prompt_num: int,
    threshold: float,
    seed: int,
    output_glb: Path,
    output_meta: Path,
) -> None:
    # Run P3-SAM and release it completely before loading X-Part so both models
    # never occupy unified memory simultaneously.
    aabb = _predict_bboxes(
        mesh_path=mesh_path,
        model_dir=model_dir,
        prompt_num=prompt_num,
        threshold=threshold,
        seed=seed,
    )
    pipeline = _load_partformer_pipeline(model_dir)
    try:
        generator = torch.Generator(device="cuda").manual_seed(seed)
        out_scene, _ = pipeline(
            mesh_path=str(mesh_path),
            aabb=aabb,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            octree_resolution=octree_resolution,
            generator=generator,
            seed=seed,
            output_type="trimesh",
            enable_pbar=False,
        )
    finally:
        del pipeline
        _release_cuda_memory()
    styled, bboxes = _style_generated_scene(out_scene, seed)
    styled.export(str(output_glb), file_type="glb")
    payload: dict[str, Any] = {
        "mode": "generate",
        "part_count": len(bboxes),
        "seed": seed,
        "num_inference_steps": num_inference_steps,
        "guidance_scale": guidance_scale,
        "octree_resolution": octree_resolution,
        "prompt_num": prompt_num,
        "threshold": threshold,
        "bboxes": bboxes,
    }
    output_meta.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mesh", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--mode", choices=("generate", "segment"), required=True)
    parser.add_argument("--num-inference-steps", type=int, required=True)
    parser.add_argument("--guidance-scale", type=float, required=True)
    parser.add_argument("--octree-resolution", type=int, required=True)
    parser.add_argument("--prompt-num", type=int, required=True)
    parser.add_argument("--threshold", type=float, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output-glb", type=Path, required=True)
    parser.add_argument("--output-meta", type=Path, required=True)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    sys.path[:0] = [
        str(Path(__file__).resolve().parent),
        str(SOURCE_ROOT / "XPart"),
        str(SOURCE_ROOT / "P3-SAM"),
    ]
    import sonata_compat

    sonata_compat.install()
    _seed_all(args.seed)
    if args.mode == "segment":
        _run_segment(
            mesh_path=args.mesh,
            model_dir=args.model_dir,
            prompt_num=args.prompt_num,
            threshold=args.threshold,
            seed=args.seed,
            output_glb=args.output_glb,
            output_meta=args.output_meta,
        )
    else:
        _run_generate(
            mesh_path=args.mesh,
            model_dir=args.model_dir,
            num_inference_steps=args.num_inference_steps,
            guidance_scale=args.guidance_scale,
            octree_resolution=args.octree_resolution,
            prompt_num=args.prompt_num,
            threshold=args.threshold,
            seed=args.seed,
            output_glb=args.output_glb,
            output_meta=args.output_meta,
        )


if __name__ == "__main__":
    main()

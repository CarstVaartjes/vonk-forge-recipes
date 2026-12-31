"""Build-time import and CPU smoke test for the Material Anything image (no GPU, no weights)."""

from __future__ import annotations

import tempfile
from pathlib import Path

import iopath  # noqa: F401
import numpy as np
import torch
import trimesh
import xatlas  # noqa: F401
from diffusers import (  # noqa: F401
    ControlNetModel,
    DDIMScheduler,
    StableDiffusionControlNetInpaintPipeline,
)
from export_pbr_glb import bump_to_normal_image, write_pbr_glb
from glb_validation import normalize_glb_json_padding, validate_mesh_glb
from lib.voronoi import voronoi_solve
from models.scheduling_ddpm import DDPMScheduler as MaterialDDPMScheduler  # noqa: F401
from models.unet_2d_condition_share import UNet2DConditionModelPBR  # noqa: F401
from PIL import Image
from pipelines.pipeline_stable_diffusion_switcher import (
    StableDiffusionPipeline as MVDiffusionAlbedoPipeline,  # noqa: F401
)
from pipelines.pipeline_stable_diffusion_uv import (
    StableDiffusionPipeline as UVDiffusionPipeline,  # noqa: F401
)
from pytorch3d import _C  # noqa: F401
from vonk_agent_protocol.job_inputs import RecipeJobInputManifest  # noqa: F401

import run  # noqa: F401
import worker  # noqa: F401

# Verify exact Voronoi propagation on CPU.
tex = torch.zeros((4, 4, 3), dtype=torch.float32)
tex[0, 0] = torch.tensor([1.0, 0.25, 0.5])
mask = torch.zeros((4, 4), dtype=torch.float32)
mask[0, 0] = 1.0
filled = voronoi_solve(tex, mask, device="cpu")
assert torch.allclose(filled[3, 3], tex[0, 0])

# Verify flat bump -> flat tangent-space normal and PBR GLB round-trip validation.
with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    mesh = trimesh.creation.box()
    verts, faces = np.asarray(mesh.vertices), np.asarray(mesh.faces)
    vmapping, indices, uvs = xatlas.parametrize(verts, faces)
    obj_path = root / "box.obj"
    lines = [f"v {v[0]} {v[1]} {v[2]}" for v in verts[vmapping]]
    lines += [f"vt {vt[0]} {vt[1]}" for vt in uvs]
    lines += [f"f {a+1}/{a+1} {b+1}/{b+1} {c+1}/{c+1}" for a, b, c in indices]
    obj_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    albedo = root / "a.png"
    metallic = root / "m.png"
    roughness = root / "r.png"
    bump = root / "b.png"
    Image.new("RGB", (8, 8), (180, 90, 60)).save(albedo)
    Image.new("L", (8, 8), 32).save(metallic)
    Image.new("L", (8, 8), 160).save(roughness)
    Image.new("L", (8, 8), 128).save(bump)
    normal = bump_to_normal_image(Image.open(bump))
    assert normal.getpixel((4, 4)) == (128, 128, 255)
    glb_path = root / "out.glb"
    write_pbr_glb(obj_path, albedo, metallic, roughness, glb_path, bump_path=bump)
    normalize_glb_json_padding(glb_path)
    meta = validate_mesh_glb(glb_path, profile="textured-pbr")
    assert meta["image_count"] == 3 and meta["texture_count"] == 3

print("material-anything build smoke passed")

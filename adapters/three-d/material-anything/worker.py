"""Material Anything GPU worker: multi-view PBR material estimation and UV refinement.

Executes upstream 3DTopia/MaterialAnything's ``material_estimator`` and ``material_refiner``
safetensors pipelines with three clean platform substitutions:

1. ``kaolin.render.mesh.rasterize`` -> ``pytorch3d`` orthographic UV-space rasterization.
2. Legacy pickled LDM ``control_sd15_depth.pth`` (only needed for untextured meshes) -> diffusers
   ``StableDiffusionControlNetPipeline`` with safetensors ``lllyasviel/sd-controlnet-depth`` and
   ``stable-diffusion-v1-5/stable-diffusion-v1-5`` (fp16). Textured meshes skip ControlNet entirely.
3. ``cupy`` Voronoi JFA -> exact Euclidean ``scipy.ndimage.distance_transform_edt`` (via
   ``prepare_upstream.py`` patching ``lib/voronoi.py``).

Dead upstream branches requiring ``bpy`` (video rendering) or the removed
``stabilityai/stable-diffusion-2-inpainting`` checkpoint (``--update_steps > 0 --post_process``)
are not called.
"""

from __future__ import annotations

import argparse
import gc
from pathlib import Path

import cv2
import numpy as np
import torch
import trimesh
import xatlas
from diffusers import (
    ControlNetModel,
    DDIMScheduler,
    StableDiffusionControlNetInpaintPipeline,
)
from export_pbr_glb import write_pbr_glb
from lib.camera_helper import init_viewpoints
from lib.mesh_helper import init_mesh_with_uv
from lib.projection_helper import (
    backproject_from_image,
    bake_texture,
    build_similarity_texture_cache_for_all_views,
    render_one_view_and_build_masks_materials,
)
from lib.voronoi import voronoi_solve
from models.scheduling_ddpm import DDPMScheduler as MaterialDDPMScheduler
from PIL import Image, ImageFilter
from pipelines.pipeline_stable_diffusion_switcher import (
    StableDiffusionPipeline as MVDiffusionAlbedoPipeline,
)
from pipelines.pipeline_stable_diffusion_uv import (
    StableDiffusionPipeline as UVDiffusionPipeline,
)
from pytorch3d.ops import interpolate_face_attributes
from pytorch3d.renderer import (
    MeshRasterizer,
    OrthographicCameras,
    RasterizationSettings,
    TexturesUV,
)
from pytorch3d.structures import Meshes
from torchvision import transforms

ESTIMATOR_ROOT = Path("/models/material-estimator")
REFINER_ROOT = Path("/models/material-refiner")
CONTROLNET_ROOT = Path("/models/controlnet-depth")
SD15_ROOT = Path("/models/sd-v1-5")

DEFAULT_PROMPT = "a detailed 3d object, realistic material"
NEGATIVE_PROMPT = (
    "deformed, extra digit, fewer digits, cropped, worst quality, low quality, blurry"
)
NUM_PRINCIPLE = 10
IMAGE_SIZE = 768
UV_SIZE = 1024
RENDER_SIMPLE_FACTOR = 4
FRAGMENT_K = 1
CAMERA_DIST = 1.2
VIEW_THRESHOLD = 0.1


def extract_mesh_and_texture(
    mesh_path: Path, obj_out: Path, texture_out: Path
) -> bool:
    """Load ``mesh_path``, preserve UVs/baseColorTexture if present (else xatlas unwrap), write OBJ.

    Returns True when the input mesh supplied an albedo texture image.
    """
    loaded = trimesh.load(str(mesh_path), force="scene")
    if isinstance(loaded, trimesh.Scene):
        geoms = loaded.dump()
        if not geoms:
            raise ValueError("input mesh contains no geometry")
        mesh = trimesh.util.concatenate(geoms)
    else:
        mesh = loaded
    if not isinstance(mesh, trimesh.Trimesh) or len(mesh.faces) == 0:
        raise ValueError("input is not a non-empty triangle mesh")
    if not np.isfinite(mesh.vertices).all():
        raise ValueError("input mesh contains non-finite vertices")

    has_texture = False
    albedo_img: Image.Image | None = None
    visual = mesh.visual
    if hasattr(visual, "material") and visual.material is not None:
        mat = visual.material
        candidate = getattr(mat, "baseColorTexture", None)
        if candidate is None:
            candidate = getattr(mat, "image", None)
        if isinstance(candidate, Image.Image):
            albedo_img = candidate.convert("RGB")
            has_texture = True

    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    uv = getattr(visual, "uv", None)
    if (
        uv is not None
        and len(uv) == len(vertices)
        and np.isfinite(uv).all()
        and np.ptp(uv) > 1e-6
    ):
        uvs = np.asarray(uv, dtype=np.float64)
        out_verts = vertices
        out_faces = faces
    else:
        has_texture = False
        albedo_img = None
        vmapping, indices, uvs = xatlas.parametrize(vertices, faces)
        out_verts = vertices[vmapping]
        out_faces = indices

    lines: list[str] = []
    for v in out_verts:
        lines.append(f"v {v[0]:.8f} {v[1]:.8f} {v[2]:.8f}")
    for vt in uvs:
        lines.append(f"vt {vt[0]:.8f} {vt[1]:.8f}")
    for f in out_faces:
        a, b, c = int(f[0]) + 1, int(f[1]) + 1, int(f[2]) + 1
        lines.append(f"f {a}/{a} {b}/{b} {c}/{c}")
    obj_out.write_text("\n".join(lines) + "\n", encoding="utf-8")

    if albedo_img is not None:
        albedo_img.resize((UV_SIZE, UV_SIZE)).save(texture_out)
    else:
        Image.new("RGB", (UV_SIZE, UV_SIZE), color=(192, 192, 192)).save(texture_out)
    return has_texture


def uv_to_3d_position_map(
    mesh: Meshes, uv_size: int, device: torch.device
) -> torch.Tensor:
    """Rasterize world-space 3D vertex positions into UV space using PyTorch3D (replaces kaolin).

    Returns a float tensor of shape ``(1, uv_size, uv_size, 3)`` in ``[0, 1]`` with white (1.0)
    background matching upstream ``uv_to_3d``.
    """
    textures = mesh.textures
    if not isinstance(textures, TexturesUV):
        raise ValueError("mesh must carry TexturesUV coordinates")
    verts_uvs = textures.verts_uvs_padded()[0]  # (V_uv, 2) in [0, 1]
    faces_uvs = textures.faces_uvs_padded()[0]  # (F, 3)
    verts = mesh.verts_padded()[0]  # (V, 3) normalized to [-0.5, 0.5]
    faces = mesh.faces_padded()[0]  # (F, 3)

    face_uv = verts_uvs[faces_uvs]  # (F, 3, 2)
    face_world = verts[faces]  # (F, 3, 3)

    # PyTorch3D OrthographicCameras default looks down +Z with +X left and +Y up.
    ndc_x = 1.0 - 2.0 * face_uv[..., 0]
    ndc_y = 2.0 * face_uv[..., 1] - 1.0
    ndc_z = torch.ones_like(ndc_x)
    uv_verts = torch.stack((ndc_x, ndc_y, ndc_z), dim=-1).reshape(-1, 3)
    num_faces = faces.shape[0]
    uv_faces = torch.arange(num_faces * 3, device=device, dtype=torch.int64).reshape(
        num_faces, 3
    )
    uv_mesh = Meshes(verts=[uv_verts], faces=[uv_faces])
    cameras = OrthographicCameras(device=device)
    rasterizer = MeshRasterizer(
        cameras=cameras,
        raster_settings=RasterizationSettings(
            image_size=uv_size, blur_radius=0.0, faces_per_pixel=1
        ),
    )
    fragments = rasterizer(uv_mesh)
    pix_to_face = fragments.pix_to_face  # (1, H, W, 1)
    position = interpolate_face_attributes(
        pix_to_face, fragments.bary_coords, face_world
    ).squeeze(-2)  # (1, H, W, 3)

    position = torch.clamp(position, -1.0, 1.0) + 0.5
    position = torch.clamp(position, 0.0, 1.0)
    empty = (pix_to_face.squeeze(-1) == -1).unsqueeze(-1).expand_as(position)
    position = torch.where(empty, torch.ones_like(position), position)
    return position


def build_dilated_ccm(
    uv_position: torch.Tensor,
) -> tuple[Image.Image, Image.Image]:
    """Dilate the UV canonical coordinate map by 5 pixels and return ``(ccm_pil, mask_pil)``."""
    uv_array = (uv_position[0].detach().cpu().numpy() * 255.0).astype(np.uint8)
    raw_mask = (
        np.any(uv_array != [255, 255, 255], axis=-1)[:, :, None]
        .repeat(3, axis=2)
        .astype(np.uint8)
        * 255
    )
    kernel = np.ones((3, 3), np.uint8)
    dilated_mask = cv2.dilate(raw_mask, kernel, iterations=5)
    masked_uv = uv_array.copy()
    masked_uv[np.all(masked_uv == [255, 255, 255], axis=-1)] = 0
    dilated_uv = cv2.dilate(masked_uv, kernel, iterations=5)
    final_uv = np.where(dilated_mask == 255, dilated_uv, uv_array)
    ccm_pil = Image.fromarray(final_uv.astype(np.uint8))
    uv_mask = np.any(final_uv != [255, 255, 255], axis=-1)
    mask_pil = Image.fromarray(uv_mask.astype(np.uint8) * 255)
    return ccm_pil, mask_pil


def _generate_coarse_views(
    mesh: Meshes,
    faces: object,
    verts_uvs: torch.Tensor,
    pre_dist: list[float],
    pre_elev: list[float],
    pre_azim: list[float],
    pre_sector: list[str],
    view_punishments: list[float],
    sim_cache: list[torch.Tensor],
    exist_texture: torch.Tensor,
    init_texture: Image.Image,
    prompt: str,
    seed: int,
    num_steps: int,
    device: torch.device,
    scratch: Path,
) -> Image.Image:
    """Paint coarse RGB views onto an untextured mesh via safetensors SD 1.5 ControlNet Depth inpainting.

    View 0 generates cleanly across the full frame; views 1..N condition on ``init_image`` and
    inpaint the dilated unseen ``generate_mask_image`` region so painted views stay consistent.
    """
    controlnet = ControlNetModel.from_pretrained(
        str(CONTROLNET_ROOT),
        torch_dtype=torch.float16,
        use_safetensors=True,
        local_files_only=True,
    )
    pipe = StableDiffusionControlNetInpaintPipeline.from_pretrained(
        str(SD15_ROOT),
        controlnet=controlnet,
        torch_dtype=torch.float16,
        variant="fp16",
        use_safetensors=True,
        safety_checker=None,
        requires_safety_checker=False,
        local_files_only=True,
    ).to(device)
    pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)

    tmp_dir = scratch / "coarse"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    dummy = Image.new("RGB", (UV_SIZE, UV_SIZE), color=(255, 255, 255))

    for view_idx in range(NUM_PRINCIPLE):
        (
            _score,
            _renderer,
            cameras,
            _fragments,
            init_image,
            _init_materials,
            _normal_map,
            depth_map,
            _init_images_t,
            _normal_maps_t,
            _depth_maps_t,
            _sim_t,
            _keep_mask,
            _update_mask,
            generate_mask_image,
            _keep_t,
            _update_t,
            _gen_t,
            _all_t,
            _quad_t,
            valid_mask_tensor,
        ) = render_one_view_and_build_masks_materials(
            pre_dist[view_idx],
            pre_elev[view_idx],
            pre_azim[view_idx],
            view_idx,
            view_idx,
            view_punishments,
            sim_cache,
            exist_texture,
            dummy,
            dummy,
            dummy,
            mesh,
            faces,
            verts_uvs,
            IMAGE_SIZE,
            FRAGMENT_K,
            str(tmp_dir),
            str(tmp_dir),
            str(tmp_dir),
            str(tmp_dir),
            str(tmp_dir),
            device,
            save_intermediate=False,
            smooth_mask=False,
            view_threshold=VIEW_THRESHOLD,
        )
        view_prompt = f"the {pre_sector[view_idx]} view of {prompt}"
        init_rgb = init_image.convert("RGB").resize((512, 512))
        depth_rgb = depth_map.convert("RGB").resize((512, 512))
        if view_idx == 0:
            inpaint_mask = Image.new("L", (512, 512), color=255)
        else:
            mask_np = np.array(generate_mask_image.convert("L"), dtype=np.uint8)
            dilated = cv2.dilate(mask_np, np.ones((5, 5), np.uint8), iterations=2)
            inpaint_mask = Image.fromarray(dilated, mode="L").resize(
                (512, 512), resample=Image.NEAREST
            )
        gen = torch.Generator(device=device).manual_seed(seed + view_idx)
        generated = pipe(
            prompt=view_prompt,
            negative_prompt=NEGATIVE_PROMPT,
            image=init_rgb,
            mask_image=inpaint_mask,
            control_image=depth_rgb,
            strength=1.0,
            controlnet_conditioning_scale=1.0,
            num_inference_steps=num_steps,
            guidance_scale=7.5,
            generator=gen,
        ).images[0].resize((IMAGE_SIZE, IMAGE_SIZE))
        gen_np = np.array(generated)
        gen_np[valid_mask_tensor.cpu().numpy() == 0] = 255
        gen_pil = Image.fromarray(gen_np)

        init_texture, _proj_mask, exist_texture = backproject_from_image(
            mesh,
            faces,
            verts_uvs,
            cameras,
            gen_pil,
            generate_mask_image,
            generate_mask_image,
            init_texture,
            exist_texture,
            IMAGE_SIZE * RENDER_SIMPLE_FACTOR,
            UV_SIZE,
            FRAGMENT_K,
            device,
            blending_weights=0.0,
        )
        mesh.textures = TexturesUV(
            maps=transforms.ToTensor()(init_texture)[None, ...].permute(0, 2, 3, 1).to(device),
            faces_uvs=faces.textures_idx[None, ...],
            verts_uvs=verts_uvs[None, ...],
        )

    del pipe, controlnet
    gc.collect()
    torch.cuda.empty_cache()
    return init_texture


def _free_pipeline(obj: object) -> None:
    del obj
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def run_material_anything(
    mesh_path: Path,
    scratch: Path,
    output_path: Path,
    *,
    prompt: str,
    seed: int,
    num_steps: int,
    uv_refine: bool,
) -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("Material Anything requires a CUDA GPU")
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    torch.manual_seed(seed)
    np.random.seed(seed % (2**32 - 1))

    obj_in = scratch / "input_mesh.obj"
    obj_cached = scratch / "cached_mesh.obj"
    tex_in = scratch / "texture_kd.png"
    has_texture = extract_mesh_and_texture(mesh_path, obj_in, tex_in)

    mesh, _verts, faces, aux, principle_directions, _center, _scale = init_mesh_with_uv(
        str(obj_in), str(obj_cached), device
    )
    verts_uvs = aux.verts_uvs
    init_texture = Image.open(tex_in).convert("RGB").resize((UV_SIZE, UV_SIZE))
    mesh.textures = TexturesUV(
        maps=transforms.ToTensor()(init_texture)[None, ...].permute(0, 2, 3, 1).to(device),
        faces_uvs=faces.textures_idx[None, ...],
        verts_uvs=verts_uvs[None, ...],
    )

    dist_list, elev_list, azim_list, sector_list, view_punishments = init_viewpoints(
        "predefined",
        36,
        CAMERA_DIST,
        0.0,
        principle_directions,
        use_principle=True,
        use_shapenet=False,
        use_objaverse=True,
    )
    pre_dist = dist_list[:NUM_PRINCIPLE]
    pre_elev = elev_list[:NUM_PRINCIPLE]
    pre_azim = azim_list[:NUM_PRINCIPLE]
    pre_sector = sector_list[:NUM_PRINCIPLE]
    pre_punish = view_punishments[:NUM_PRINCIPLE]

    sim_cache = build_similarity_texture_cache_for_all_views(
        mesh,
        faces,
        verts_uvs,
        pre_dist,
        pre_elev,
        pre_azim,
        IMAGE_SIZE,
        IMAGE_SIZE * RENDER_SIMPLE_FACTOR,
        UV_SIZE,
        FRAGMENT_K,
        device,
    )

    exist_texture = torch.zeros((UV_SIZE, UV_SIZE), dtype=torch.float32, device=device)
    if not has_texture:
        init_texture = _generate_coarse_views(
            mesh,
            faces,
            verts_uvs,
            pre_dist,
            pre_elev,
            pre_azim,
            pre_sector,
            view_punishments,
            sim_cache,
            exist_texture,
            init_texture,
            prompt,
            seed,
            num_steps,
            device,
            scratch,
        )
        exist_texture = torch.zeros((UV_SIZE, UV_SIZE), dtype=torch.float32, device=device)

    uv_position = uv_to_3d_position_map(mesh, UV_SIZE, device)
    ccm_pil, uv_mask_pil = build_dilated_ccm(uv_position)

    material_sd = MVDiffusionAlbedoPipeline.from_pretrained(
        str(ESTIMATOR_ROOT),
        torch_dtype=torch.float16,
        use_safetensors=True,
        local_files_only=True,
    ).to(device)
    material_sd.scheduler = MaterialDDPMScheduler.from_pretrained(
        str(ESTIMATOR_ROOT), subfolder="scheduler", local_files_only=True
    )

    init_albedo = Image.new("RGB", (UV_SIZE, UV_SIZE), color=(255, 255, 255))
    init_rm = Image.new("RGB", (UV_SIZE, UV_SIZE), color=(255, 255, 255))
    init_bump = Image.new("RGB", (UV_SIZE, UV_SIZE), color=(255, 255, 255))
    init_mask = Image.new("RGB", (UV_SIZE, UV_SIZE), color=(0, 0, 0))
    exist_albedo = torch.zeros((UV_SIZE, UV_SIZE), dtype=torch.float32, device=device)
    exist_rm = torch.zeros((UV_SIZE, UV_SIZE), dtype=torch.float32, device=device)
    exist_bump = torch.zeros((UV_SIZE, UV_SIZE), dtype=torch.float32, device=device)
    exist_mask = torch.zeros((UV_SIZE, UV_SIZE), dtype=torch.float32, device=device)

    albedo_views: list[Image.Image] = []
    rm_views: list[Image.Image] = []
    bump_views: list[Image.Image] = []
    mask_views: list[Image.Image] = []
    tmp_dir = scratch / "views"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    for view_idx in range(NUM_PRINCIPLE):
        (
            _score,
            _renderer,
            cameras,
            _fragments,
            init_image,
            init_materials,
            normal_map,
            _depth_map,
            _init_images_t,
            _normal_maps_t,
            _depth_maps_t,
            _sim_t,
            _keep_mask,
            update_mask_image,
            generate_mask_image,
            _keep_t,
            _update_t,
            generate_mask_tensor,
            all_mask_tensor,
            _quad_t,
            valid_mask_tensor,
        ) = render_one_view_and_build_masks_materials(
            pre_dist[view_idx],
            pre_elev[view_idx],
            pre_azim[view_idx],
            view_idx,
            view_idx,
            pre_punish,
            sim_cache,
            exist_texture,
            init_albedo,
            init_rm,
            init_bump,
            mesh,
            faces,
            verts_uvs,
            IMAGE_SIZE,
            FRAGMENT_K,
            str(tmp_dir),
            str(tmp_dir),
            str(tmp_dir),
            str(tmp_dir),
            str(tmp_dir),
            device,
            save_intermediate=False,
            smooth_mask=False,
            view_threshold=VIEW_THRESHOLD,
        )

        # Match upstream: white background on rendered texture view.
        view_np = np.array(init_image)
        view_np[valid_mask_tensor.cpu().numpy() == 0] = 255
        view_pil = Image.fromarray(view_np)

        _, _, exist_texture = backproject_from_image(
            mesh,
            faces,
            verts_uvs,
            cameras,
            view_pil,
            generate_mask_image,
            generate_mask_image,
            init_texture,
            exist_texture,
            IMAGE_SIZE * RENDER_SIMPLE_FACTOR,
            UV_SIZE,
            FRAGMENT_K,
            device,
            blending_weights=0.0,
        )

        init_materials_mask = 1 - generate_mask_tensor
        gen = torch.Generator(device=device).manual_seed(seed + view_idx)
        with torch.no_grad():
            out_images = material_sd(
                prompt=[""],
                cond_image=[view_pil],
                normal_image=[normal_map],
                init_materials=init_materials,
                masks=init_materials_mask,
                num_inference_steps=num_steps,
                guidance_scale=1.0,
                generator=gen,
                height=IMAGE_SIZE,
                width=IMAGE_SIZE,
            ).images
        albedo_img = out_images[0].resize((IMAGE_SIZE, IMAGE_SIZE))
        rm_img = out_images[1].resize((IMAGE_SIZE, IMAGE_SIZE))
        bump_img = out_images[2].resize((IMAGE_SIZE, IMAGE_SIZE))

        albedo_views.append(albedo_img)
        rm_views.append(rm_img)
        bump_views.append(bump_img)

        init_albedo, _, exist_albedo = backproject_from_image(
            mesh,
            faces,
            verts_uvs,
            cameras,
            albedo_img,
            generate_mask_image,
            generate_mask_image,
            init_albedo,
            exist_albedo,
            IMAGE_SIZE * RENDER_SIMPLE_FACTOR,
            UV_SIZE,
            FRAGMENT_K,
            device,
            blending_weights=0.0,
        )
        init_rm, _, exist_rm = backproject_from_image(
            mesh,
            faces,
            verts_uvs,
            cameras,
            rm_img,
            generate_mask_image,
            generate_mask_image,
            init_rm,
            exist_rm,
            IMAGE_SIZE * RENDER_SIMPLE_FACTOR,
            UV_SIZE,
            FRAGMENT_K,
            device,
            blending_weights=0.0,
        )
        init_bump, _, exist_bump = backproject_from_image(
            mesh,
            faces,
            verts_uvs,
            cameras,
            bump_img,
            generate_mask_image,
            generate_mask_image,
            init_bump,
            exist_bump,
            IMAGE_SIZE * RENDER_SIMPLE_FACTOR,
            UV_SIZE,
            FRAGMENT_K,
            device,
            blending_weights=0.0,
        )
        init_mask, _, exist_mask = backproject_from_image(
            mesh,
            faces,
            verts_uvs,
            cameras,
            update_mask_image.convert("RGB"),
            update_mask_image,
            update_mask_image,
            init_mask,
            exist_mask,
            IMAGE_SIZE * RENDER_SIMPLE_FACTOR,
            UV_SIZE,
            FRAGMENT_K,
            device,
            blending_weights=1.0,
        )
        all_mask_img = Image.fromarray(
            (all_mask_tensor[0].cpu().numpy() * 255).astype(np.uint8)
        )
        view_uv_mask = Image.new("RGB", (UV_SIZE, UV_SIZE), color=(0, 0, 0))
        view_uv_mask, _, _ = backproject_from_image(
            mesh,
            faces,
            verts_uvs,
            cameras,
            all_mask_img.convert("RGB"),
            all_mask_img,
            all_mask_img,
            view_uv_mask,
            torch.zeros_like(exist_mask),
            IMAGE_SIZE * RENDER_SIMPLE_FACTOR,
            UV_SIZE,
            FRAGMENT_K,
            device,
            blending_weights=1.0,
        )
        mask_views.append(view_uv_mask)

    _free_pipeline(material_sd)

    for i in range(len(sim_cache)):
        mask_l = mask_views[i].convert("L")
        mask_t = (transforms.ToTensor()(mask_l).to(device) > 0).float()
        sim_cache[i] = sim_cache[i] * mask_t

    final_albedo = bake_texture(
        albedo_views,
        mesh,
        pre_dist,
        pre_elev,
        pre_azim,
        sim_cache,
        image_size=IMAGE_SIZE,
        uv_size=UV_SIZE,
        device=device,
    )
    final_rm = bake_texture(
        rm_views,
        mesh,
        pre_dist,
        pre_elev,
        pre_azim,
        sim_cache,
        image_size=IMAGE_SIZE,
        uv_size=UV_SIZE,
        device=device,
    )
    final_bump = bake_texture(
        bump_views,
        mesh,
        pre_dist,
        pre_elev,
        pre_azim,
        sim_cache,
        image_size=IMAGE_SIZE,
        uv_size=UV_SIZE,
        exp=6,
        device=device,
    )

    if uv_refine:
        uv_refiner = UVDiffusionPipeline.from_pretrained(
            str(REFINER_ROOT),
            torch_dtype=torch.float16,
            use_safetensors=True,
            local_files_only=True,
        ).to(device)
        gen = torch.Generator(device=device).manual_seed(seed)
        with torch.no_grad():
            edge_mask = init_mask.filter(ImageFilter.FIND_EDGES)
            for _ in range(4):
                edge_mask = edge_mask.filter(ImageFilter.MaxFilter(5))
            edge_mask = Image.composite(
                edge_mask,
                Image.new("RGB", (UV_SIZE, UV_SIZE), color=(0, 0, 0)),
                uv_mask_pil,
            )
            blurred = final_albedo.filter(ImageFilter.GaussianBlur(15))
            blended_albedo = Image.composite(
                blurred, final_albedo, edge_mask.convert("L")
            )
            refined_albedo, refined_rm, refined_bump = uv_refiner(
                prompt="",
                ccm_image=[ccm_pil],
                albedo_image=[blended_albedo],
                rm_image=[final_rm],
                bump_image=[final_bump],
                num_inference_steps=num_steps,
                guidance_scale=1.0,
                generator=gen,
                height=UV_SIZE,
                width=UV_SIZE,
            ).images
        _free_pipeline(uv_refiner)
        final_albedo, final_rm, final_bump = refined_albedo, refined_rm, refined_bump

    # Exact Euclidean Voronoi gutter dilation over valid UV texels.
    uv_mask_t = transforms.ToTensor()(uv_mask_pil).to(device)
    with torch.no_grad():
        albedo_t = voronoi_solve(
            transforms.ToTensor()(final_albedo).to(device).permute(1, 2, 0),
            uv_mask_t[0],
            device,
        )
        rm_t = voronoi_solve(
            transforms.ToTensor()(final_rm).to(device).permute(1, 2, 0),
            uv_mask_t[0],
            device,
        )
        bump_t = voronoi_solve(
            transforms.ToTensor()(final_bump).to(device).permute(1, 2, 0),
            uv_mask_t[0],
            device,
        )

    out_albedo = Image.fromarray(
        np.clip(albedo_t.cpu().numpy() * 255.0, 0, 255).astype(np.uint8)
    ).convert("RGB")
    out_rm = Image.fromarray(
        np.clip(rm_t.cpu().numpy() * 255.0, 0, 255).astype(np.uint8)
    ).convert("RGB")
    out_bump = Image.fromarray(
        np.clip(bump_t.cpu().numpy() * 255.0, 0, 255).astype(np.uint8)
    ).convert("RGB")

    albedo_path = scratch / "final_albedo.png"
    roughness_path = scratch / "final_roughness.png"
    metallic_path = scratch / "final_metallic.png"
    bump_path = scratch / "final_bump.png"
    out_albedo.save(albedo_path)
    _, out_r, out_m = out_rm.split()
    out_r.save(roughness_path)
    out_m.save(metallic_path)
    out_bump.save(bump_path)

    write_pbr_glb(
        obj_in,
        albedo_path,
        metallic_path,
        roughness_path,
        output_path,
        bump_path=bump_path,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mesh", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prompt-file", type=Path, default=None)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--num-steps", type=int, required=True)
    parser.add_argument("--uv-refine", choices=("on", "off"), required=True)
    args = parser.parse_args()

    prompt = DEFAULT_PROMPT
    if args.prompt_file is not None:
        raw = args.prompt_file.read_text(encoding="utf-8").strip()
        if raw:
            prompt = raw

    args.scratch.mkdir(parents=True, exist_ok=True)
    run_material_anything(
        args.mesh,
        args.scratch,
        args.output,
        prompt=prompt,
        seed=args.seed,
        num_steps=args.num_steps,
        uv_refine=args.uv_refine == "on",
    )


if __name__ == "__main__":
    main()

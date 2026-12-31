"""Write Material Anything's OBJ and PBR texture maps as one self-contained glTF 2.0 GLB.

Matches ``hunyuan3d-2-1/export_pbr_glb.py`` conventions so outputs pass
``glb_validation.validate_mesh_glb(..., profile="textured-pbr")``:

* ``baseColorTexture``: RGB albedo PNG
* ``metallicRoughnessTexture``: RGB PNG with R = 255, G = roughness, B = metallic (glTF 2.0 order)
* ``normalTexture``: RGB tangent-space OpenGL normal map PNG derived from Material Anything's bump map
"""

from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image
from trimesh.visual.material import PBRMaterial
from trimesh.visual.texture import TextureVisuals

# A PNG ends with its IEND chunk (length 0, type, CRC); trimesh follows it with 0..3 alignment spaces.
_PNG_END = b"\x00\x00\x00\x00IEND\xaeB`\x82"


def metallic_roughness_image(
    metallic: Image.Image, roughness: Image.Image
) -> Image.Image:
    """Pack grayscale metallic and roughness into glTF metallic-roughness RGB (R=255, G=R, B=M)."""
    metallic_l = metallic.convert("L")
    roughness_l = roughness.convert("L")
    if roughness_l.size != metallic_l.size:
        roughness_l = roughness_l.resize(metallic_l.size)
    combined = np.zeros((metallic_l.height, metallic_l.width, 3), dtype=np.uint8)
    combined[:, :, 0] = 255
    combined[:, :, 1] = np.asarray(roughness_l)
    combined[:, :, 2] = np.asarray(metallic_l)
    return Image.fromarray(combined)


def bump_to_normal_image(bump: Image.Image, *, strength: float = 1.0) -> Image.Image:
    """Convert a grayscale bump/height map into a tangent-space OpenGL normal map (RGB)."""
    height = np.asarray(bump.convert("L"), dtype=np.float32) / 255.0
    if height.shape[0] < 2 or height.shape[1] < 2:
        flat = np.zeros((height.shape[0], height.shape[1], 3), dtype=np.uint8)
        flat[:, :, 0] = 128
        flat[:, :, 1] = 128
        flat[:, :, 2] = 255
        return Image.fromarray(flat)
    dy, dx = np.gradient(height)
    nx = -dx * float(strength)
    ny = dy * float(strength)
    nz = np.ones_like(height, dtype=np.float32)
    norm = np.sqrt(nx * nx + ny * ny + nz * nz)
    norm = np.where(norm > 1e-8, norm, 1.0)
    normal = np.stack((nx / norm, ny / norm, nz / norm), axis=-1)
    encoded = np.clip(np.round((normal * 0.5 + 0.5) * 255.0), 0.0, 255.0).astype(
        np.uint8
    )
    return Image.fromarray(encoded)


def exclude_image_alignment(glb: bytes) -> bytes:
    """Trim trimesh's trailing 0..3 alignment spaces from each embedded PNG bufferView length."""
    json_length = struct.unpack_from("<I", glb, 12)[0]
    document = json.loads(glb[20 : 20 + json_length])
    binary_chunk = glb[20 + json_length :]
    binary = binary_chunk[8:]
    for image in document.get("images", []):
        view = document["bufferViews"][image["bufferView"]]
        start, length = view.get("byteOffset", 0), view["byteLength"]
        payload = binary[start : start + length]
        for padding in range(1, 4):
            if payload.endswith(_PNG_END + b" " * padding):
                view["byteLength"] = length - padding
                break
    encoded = json.dumps(document, separators=(",", ":")).encode("utf-8")
    encoded += b" " * (-len(encoded) % 4)
    return (
        struct.pack("<4sII", b"glTF", 2, 20 + len(encoded) + len(binary_chunk))
        + struct.pack("<I4s", len(encoded), b"JSON")
        + encoded
        + binary_chunk
    )


def write_pbr_glb(
    obj_path: Path,
    albedo_path: Path,
    metallic_path: Path,
    roughness_path: Path,
    output_path: Path,
    *,
    bump_path: Path | None = None,
    normal_strength: float = 1.0,
) -> None:
    """Export ``obj_path`` with embedded PBR PNG textures as a validated GLB 2.0 byte stream."""
    mesh = trimesh.load(obj_path, process=False, force="mesh")
    uv = getattr(mesh.visual, "uv", None)
    if uv is None or len(uv) != len(mesh.vertices):
        raise ValueError("the textured mesh has no per-vertex UV coordinates")
    with (
        Image.open(albedo_path) as albedo,
        Image.open(metallic_path) as metallic,
        Image.open(roughness_path) as roughness,
    ):
        normal_texture = None
        if bump_path is not None:
            with Image.open(bump_path) as bump:
                normal_texture = bump_to_normal_image(bump, strength=normal_strength)
        material = PBRMaterial(
            name="MaterialAnything_PBR",
            baseColorTexture=albedo.convert("RGB"),
            metallicRoughnessTexture=metallic_roughness_image(metallic, roughness),
            normalTexture=normal_texture,
            metallicFactor=1.0,
            roughnessFactor=1.0,
        )
    mesh.visual = TextureVisuals(uv=uv, material=material)
    output_path.write_bytes(exclude_image_alignment(mesh.export(file_type="glb")))

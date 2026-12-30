"""Pack unwrapped UV charts into a single [0, 1] atlas with Blender headless."""

from __future__ import annotations

import argparse
import os
import sys

import bpy  # type: ignore[import-not-found]


def parse_args() -> argparse.Namespace:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    parser = argparse.ArgumentParser(description="Blender UV Packing Script")
    parser.add_argument("--mesh_folder", type=str, required=True)
    parser.add_argument("--margin", type=float, default=0.001)
    return parser.parse_args(argv)


def pack_blender(mesh_folder: str, margin: float = 0.001) -> None:
    if bpy.ops.object.mode_set.poll():
        bpy.ops.object.mode_set(mode="OBJECT")
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete()

    in_path = os.path.join(mesh_folder, "final_components.obj")
    out_path = os.path.join(mesh_folder, "final_packed.obj")
    if not os.path.isfile(in_path):
        raise SystemExit(f"missing unwrapped OBJ to pack: {in_path}")

    bpy.ops.wm.obj_import(filepath=in_path)
    if not bpy.context.selected_objects:
        raise SystemExit(f"Blender imported no objects from {in_path}")

    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.select_all(action="SELECT")
    bpy.ops.uv.pack_islands(margin=margin)
    bpy.ops.object.mode_set(mode="OBJECT")
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.wm.obj_export(
        filepath=out_path,
        export_selected_objects=True,
        export_materials=False,
        export_normals=False,
        export_triangulated_mesh=True,
    )
    if not os.path.isfile(out_path) or os.path.getsize(out_path) == 0:
        raise SystemExit(f"Blender did not write {out_path}")


if __name__ == "__main__":
    args = parse_args()
    pack_blender(args.mesh_folder, margin=args.margin)

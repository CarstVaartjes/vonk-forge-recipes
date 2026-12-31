"""Patch Hunyuan3D-Part upstream sources for offline, pure-PyTorch execution on Spark.

Each replacement requires an exact match count so an upstream commit move fails the Docker build
instead of silently running unpatched code:

1. ``P3-SAM/model.py``: construct Sonata with ``sonata.load_by_config(...)`` instead of
   downloading ``facebook/sonata`` to ``/root/sonata``. All 453 Sonata keys are already stored
   inside ``p3sam/p3sam.safetensors`` and loaded immediately after.
2. ``XPart/partgen/config/sonata.json``: disable ``flash_attn`` (``"enable_flash": false``) so
   Sonata uses its built-in pure-PyTorch serialized attention path.
3. ``XPart/partgen/bbox_estimator/auto_mask_api.py``:
   - resolve ``../P3-SAM`` relative to ``__file__`` instead of the process working directory;
   - drop the hardcoded ``point_num = 100000`` / ``prompt_num = 400`` overrides inside
     ``mesh_sam`` so caller-provided controls take effect (defaults remain 100000 / 400);
   - lower the prompt batch size ``bs = 64`` to ``bs = 8`` so P3-SAM's ``YSAM.forward``
     (which promotes concatenated ``[100000, bs, ...]`` tensors to fp32) stays well within
     the container memory budget;
   - use ceiling division ``(prompt_num + bs - 1) // bs`` so multiples of ``bs`` do not issue
     an empty prompt batch.
4. ``XPart/partgen/partformer_pipeline.py``: normalize caller-supplied ``aabb`` in ``float64``
   (``.double()``) instead of ``float32`` so boundary comparisons against ``trimesh``'s
   ``float64`` vertices inside ``sample_bbox_points_from_trimesh`` do not drop faces at the
   mesh bounds. Line 615 still casts ``aabb`` to the pipeline ``dtype`` before denoising.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path, PurePosixPath

P3SAM_MODEL = PurePosixPath("P3-SAM/model.py")
SONATA_CONFIG = PurePosixPath("XPart/partgen/config/sonata.json")
AUTO_MASK_API = PurePosixPath("XPart/partgen/bbox_estimator/auto_mask_api.py")
PARTFORMER_PIPELINE = PurePosixPath("XPart/partgen/partformer_pipeline.py")


def replace_exact(path: Path, old: str, new: str, expected: int = 1) -> None:
    text = path.read_text(encoding="utf-8")
    count = text.count(old)
    if count != expected:
        raise SystemExit(
            f"unexpected Hunyuan3D-Part layout in {path.name}: expected {expected} match(es) for {old!r}, found {count}"
        )
    path.write_text(text.replace(old, new), encoding="utf-8")


def patch_p3sam_model(root: Path) -> None:
    path = root.joinpath(*P3SAM_MODEL.parts)
    replace_exact(
        path,
        '    self.sonata = sonata.load("sonata", repo_id="facebook/sonata", download_root=\'/root/sonata\')',
        "    self.sonata = sonata.load_by_config(os.path.join(os.path.dirname(__file__), '..', 'XPart', 'partgen', 'config', 'sonata.json'))",
    )


def patch_sonata_config(root: Path) -> None:
    path = root.joinpath(*SONATA_CONFIG.parts)
    config = json.loads(path.read_text(encoding="utf-8"))
    if config.get("enable_flash") is not True:
        raise SystemExit(
            f"unexpected Sonata config layout in {path.name}: expected enable_flash=true"
        )
    config["enable_flash"] = False
    path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")


def patch_auto_mask_api(root: Path) -> None:
    path = root.joinpath(*AUTO_MASK_API.parts)
    replace_exact(
        path,
        'sys.path.append("../P3-SAM")',
        'sys.path.append(str(Path(__file__).resolve().parents[3] / "P3-SAM"))',
    )
    replace_exact(
        path,
        "    point_num = 100000\n    prompt_num = 400\n",
        "    # point_num and prompt_num come from mesh_sam arguments.\n",
    )
    replace_exact(
        path,
        "        bs = 64\n",
        "        bs = 8\n",
    )
    replace_exact(
        path,
        "        step_num = prompt_num // bs + 1",
        "        step_num = (prompt_num + bs - 1) // bs",
    )


def patch_partformer_pipeline(root: Path) -> None:
    path = root.joinpath(*PARTFORMER_PIPELINE.parts)
    replace_exact(
        path,
        "            aabb = aabb.float()\n"
        "            aabb = (aabb - torch.from_numpy(center).float()) / scale\n",
        "            aabb = aabb.double()\n"
        "            aabb = (aabb - torch.from_numpy(center).double()) / scale\n",
    )


def main(argv: list[str]) -> None:
    if len(argv) != 2:
        raise SystemExit("usage: prepare_upstream.py <hunyuan3d-part-root>")
    root = Path(argv[1])
    patch_p3sam_model(root)
    patch_sonata_config(root)
    patch_auto_mask_api(root)
    patch_partformer_pipeline(root)


if __name__ == "__main__":
    main(sys.argv)

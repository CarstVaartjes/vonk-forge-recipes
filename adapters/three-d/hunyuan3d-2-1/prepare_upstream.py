"""Apply fail-closed ARM64 offline patches to the pinned Hunyuan3D 2.1 source."""

from __future__ import annotations

import os
from pathlib import Path


def replace_exact(path: Path, old: str, new: str, expected: int = 1) -> None:
    value = path.read_text(encoding="utf-8")
    if value.count(old) != expected:
        raise SystemExit(f"unexpected Hunyuan3D 2.1 source layout: {path.name}: {old}")
    path.write_text(value.replace(old, new), encoding="utf-8")


def patch_multiview_download(root: Path) -> None:
    """Read the mounted paint checkpoint instead of calling snapshot_download."""

    replace_exact(
        root / "hy3dpaint/utils/multiview_utils.py",
        "        model_path = huggingface_hub.snapshot_download(\n"
        "            repo_id=config.multiview_pretrained_path,\n"
        '            allow_patterns=["hunyuan3d-paintpbr-v2-1/*"],\n'
        "        )\n",
        "        model_path = config.multiview_pretrained_path\n",
    )


def prepare(root: Path) -> None:
    patch_multiview_download(root)


def main() -> None:
    prepare(Path(os.environ.get("HUNYUAN3D_SOURCE_ROOT", "/opt/hunyuan3d")))


if __name__ == "__main__":
    main()

"""Apply fail-closed offline and weights_only patches to the pinned FoleyCrafter source."""

from __future__ import annotations

import os
from pathlib import Path


def replace_exact(path: Path, old: str, new: str, expected: int = 1) -> None:
    value = path.read_text(encoding="utf-8")
    if value.count(old) != expected:
        raise SystemExit(f"unexpected FoleyCrafter source layout: {path.name}: {old}")
    path.write_text(value.replace(old, new), encoding="utf-8")


def prepare(root: Path) -> None:
    """Use weights_only=True for pure-tensor checkpoints in FoleyCrafter loaders."""

    replace_exact(
        root / "foleycrafter/pipelines/auffusion_pipeline.py",
        "state_dict_g = torch.load(ckpt_path)",
        'state_dict_g = torch.load(ckpt_path, map_location="cpu", weights_only=True)',
    )
    replace_exact(
        root / "foleycrafter/models/auffusion/loaders/ip_adapter.py",
        'state_dict = torch.load(model_file, map_location="cpu")',
        'state_dict = torch.load(model_file, map_location="cpu", weights_only=True)',
        expected=2,
    )


def main() -> None:
    prepare(Path(os.environ.get("FOLEYCRAFTER_SOURCE_ROOT", "/opt/foleycrafter")))


if __name__ == "__main__":
    main()

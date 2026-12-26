#!/usr/bin/env python3
"""Patch FlashInfer's SM120 sparse MLA sources if applicable and rebuild for SM121."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path


def apply_if_needed(pkg_dir: Path, patch_dir: Path) -> None:
    for patch in sorted(patch_dir.glob("*.patch")):
        check = subprocess.run(
            ["git", "apply", "--check", str(patch)],
            cwd=pkg_dir,
            capture_output=True,
        )
        if check.returncode == 0:
            subprocess.run(["git", "apply", str(patch)], cwd=pkg_dir, check=True)
            print(f"applied FlashInfer patch {patch.name}", flush=True)
            continue
        reverse = subprocess.run(
            ["git", "apply", "-R", "--check", str(patch)],
            cwd=pkg_dir,
            capture_output=True,
        )
        if reverse.returncode == 0:
            print(f"FlashInfer patch already present: {patch.name}", flush=True)
        else:
            print(
                f"skipping {patch.name}: installed FlashInfer differs; rebuilding stock source for 12.1a",
                flush=True,
            )


def main(argv: list[str]) -> None:
    if len(argv) != 3:
        raise SystemExit("usage: build-flashinfer.py <patch_dir> <record_path>")
    patch_dir, record_path = Path(argv[1]), Path(argv[2])

    import flashinfer
    from flashinfer.jit.mla import gen_sparse_mla_sm120_module

    pkg_dir = Path(flashinfer.__file__).resolve().parent
    apply_if_needed(pkg_dir, patch_dir)

    spec = gen_sparse_mla_sm120_module()
    spec.build(verbose=False)
    built = Path(spec.jit_library_path)
    if not built.is_file():
        raise RuntimeError(f"built library missing: {built}")

    fallback = record_path.parent / "sparse_mla_sm120.so"
    destination = (
        Path(spec.aot_path)
        if spec.aot_path is not None and Path(spec.aot_path).parent.is_dir()
        else fallback
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(built, destination)
    destination.chmod(0o755)

    record_path.parent.mkdir(parents=True, exist_ok=True)
    record_path.write_text(f"{destination}\n", encoding="utf-8")
    print(f"installed SM121 FlashInfer sparse MLA library at {destination}", flush=True)


if __name__ == "__main__":
    main(sys.argv)

#!/usr/bin/env python3
"""Download, SHA-256-verify, unpack and patch pinned GitHub source archives."""

from __future__ import annotations

import hashlib
import shutil
import subprocess
import tempfile
import urllib.request
from pathlib import Path

WORK = Path("/work")

# (url, expected_sha256, destination paths to unpack into)
ARCHIVES: tuple[tuple[str, str, tuple[Path, ...]], ...] = (
    (
        "https://codeload.github.com/lastingchild/spark-hy41/tar.gz/eebf9683b70d4590af64c2ae78bf6f4f76f86a3c",
        "33c8efa646e4a56cae3f72c64a40dce92b00340283beb1ad01d4139946bc2d38",
        (WORK / "kit",),
    ),
    (
        "https://codeload.github.com/tile-ai/tilelang/tar.gz/640fdcae3cd93620e5fcf98d36ee0ef7e17ae1f1",
        "68f56d652aa300b5f5597964fdf4645a856c6f1829f51c2a0b755ae1fe36ec92",
        (WORK / "tilelang",),
    ),
    (
        "https://codeload.github.com/tile-ai/tvm/tar.gz/de131ae4dc0186e9046ff3619289212ee1556937",
        "ea18a31f160ce39b3eab1e736478e5a3bb13cb7a611d9e26c48b6beb42886883",
        (WORK / "tilelang/3rdparty/tvm",),
    ),
    (
        "https://codeload.github.com/NVIDIA/cutlass/tar.gz/b2dd65dc864e09688245b316ac46c4a6cd07e15c",
        "b1ed11b7004d7e4c104574bdddeb3b5af7238486eaff718c40c36e7f8f4b2ca9",
        (
            WORK / "tilelang/3rdparty/cutlass",
            WORK / "tilelang/3rdparty/tvm/3rdparty/cutlass",
        ),
    ),
    (
        "https://codeload.github.com/apache/tvm-ffi/tar.gz/3c35034fd1026011736e19a4e0e1ed0f22058c42",
        "b2c1947d91c0b7e8092d38d31c60f0ea5ad34bc45a05b315224774bdd0dd86a7",
        (WORK / "tilelang/3rdparty/tvm/3rdparty/tvm-ffi",),
    ),
    (
        "https://codeload.github.com/dmlc/dlpack/tar.gz/84d107bf416c6bab9ae68ad285876600d230490d",
        "9978ddb7f533fcee7e0c0ab81a978257d3f8dc475eb83319a5e632738cafb271",
        (WORK / "tilelang/3rdparty/tvm/3rdparty/tvm-ffi/3rdparty/dlpack",),
    ),
    (
        "https://codeload.github.com/ianlancetaylor/libbacktrace/tar.gz/793921876c981ce49759114d7bb89bb89b2d3a2d",
        "858b1225351052234f7e71f0f36622fc9ad33aac947db7816d0b443ae0dd33ce",
        (WORK / "tilelang/3rdparty/tvm/3rdparty/tvm-ffi/3rdparty/libbacktrace",),
    ),
    (
        "https://codeload.github.com/deepseek-ai/TileKernels/tar.gz/66258df6175d2f630ffecb04c5ab66bff8a2ae6a",
        "40bad8cc30817874e03005e4f146642e1a417f84ea126fabff70a1ce778b8bef",
        (WORK / "tile_kernels",),
    ),
    (
        "https://codeload.github.com/christopherowen/dgx-spark-networking/tar.gz/6838c9b796f3ad38044fdf71eb7baf6b8021b04f",
        "70dc6b302484e05c5827776e6ae855b4ad8665473e6123dc011cec6bf3fcb84f",
        (WORK / "sparknet",),
    ),
)

TILELANG_COMMIT = "640fdcae3cd93620e5fcf98d36ee0ef7e17ae1f1"


def fetch_and_verify(url: str, expected_sha: str, archive_path: Path) -> None:
    last_error: Exception | None = None
    for _ in range(4):
        try:
            digest = hashlib.sha256()
            with urllib.request.urlopen(url, timeout=120) as resp, archive_path.open("wb") as out:
                while chunk := resp.read(1 << 20):
                    digest.update(chunk)
                    out.write(chunk)
            actual = digest.hexdigest()
            if actual != expected_sha:
                raise ValueError(f"{url}: sha256 {actual} != {expected_sha}")
            return
        except Exception as exc:  # noqa: BLE001
            last_error = exc
    raise RuntimeError(f"failed to download {url}") from last_error


def unpack(archive_path: Path, dest: Path) -> None:
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["tar", "-xzf", str(archive_path), "-C", str(dest), "--strip-components=1"],
        check=True,
    )


def apply_patches(target_dir: Path, patch_files: list[Path]) -> None:
    if not patch_files:
        raise RuntimeError(f"no patches found for {target_dir}")
    for patch in patch_files:
        subprocess.run(
            ["git", "apply", "--check", str(patch)],
            cwd=target_dir,
            check=True,
        )
        subprocess.run(["git", "apply", str(patch)], cwd=target_dir, check=True)


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="archives-") as tmp:
        archive_file = Path(tmp) / "archive.tar.gz"
        for url, sha, targets in ARCHIVES:
            fetch_and_verify(url, sha, archive_file)
            for target in targets:
                unpack(archive_file, target)
            archive_file.unlink()
            print(f"verified {url} ({sha[:12]})", flush=True)

    (WORK / "tilelang/.git_commit.txt").write_text(f"{TILELANG_COMMIT}\n", encoding="utf-8")

    apply_patches(
        WORK / "tilelang",
        sorted((WORK / "kit/patches/tilelang").glob("*.patch")),
    )
    apply_patches(
        WORK / "tile_kernels",
        sorted((WORK / "kit/patches/tile_kernels").glob("*.patch")),
    )
    apply_patches(
        WORK / "sparknet",
        [WORK / "kit/patches/sparknet-v0.9.4-multicta.patch"],
    )


if __name__ == "__main__":
    main()

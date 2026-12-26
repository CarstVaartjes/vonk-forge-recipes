#!/usr/bin/env python3
"""Fetch, verify, install and wire CUDA 13.5 SBSA Debian packages."""

from __future__ import annotations

import concurrent.futures
import hashlib
import os
import re
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

CUDA_REPO = "https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/sbsa/"
CUDA_ROOT = Path("/usr/local/cuda-13.5")
CUDA_SYMLINKS = (
    Path("/usr/local/cuda"),
    Path("/usr/local/cuda-13"),
    Path("/etc/alternatives/cuda"),
    Path("/etc/alternatives/cuda-13"),
)
PY_CU13_DIR = Path("/usr/local/lib/python3.12/dist-packages/nvidia/cu13")


def parse_manifest(manifest: Path) -> list[tuple[str, int, str]]:
    records: list[tuple[str, int, str]] = []
    for raw in manifest.read_text(encoding="utf-8").splitlines():
        body = raw.split("#", 1)[0].strip()
        if not body:
            continue
        fields = body.split()
        if len(fields) != 4 or not fields[3].startswith("sha256:"):
            raise ValueError(f"unexpected manifest line: {raw!r}")
        records.append((fields[1], int(fields[2]), fields[3].removeprefix("sha256:")))
    if not records:
        raise ValueError(f"empty manifest: {manifest}")
    return records


def download_deb(item: tuple[str, int, str], out_dir: Path) -> str:
    filename, expected_size, expected_sha = item
    target = out_dir / filename
    url = CUDA_REPO + filename
    last_error: Exception | None = None
    for _ in range(4):
        try:
            digest = hashlib.sha256()
            size = 0
            with urllib.request.urlopen(url, timeout=120) as resp, target.open("wb") as fh:
                while chunk := resp.read(1 << 20):
                    digest.update(chunk)
                    size += len(chunk)
                    fh.write(chunk)
            if size != expected_size:
                raise ValueError(f"{filename}: size {size} != {expected_size}")
            if digest.hexdigest() != expected_sha:
                raise ValueError(f"{filename}: sha256 {digest.hexdigest()} != {expected_sha}")
            return filename
        except Exception as exc:  # noqa: BLE001
            last_error = exc
    raise RuntimeError(f"failed downloading {filename}") from last_error


def replace_symlink(link: Path, target: Path) -> None:
    if link.is_symlink() or link.is_file():
        link.unlink()
    elif link.is_dir():
        shutil.rmtree(link)
    link.parent.mkdir(parents=True, exist_ok=True)
    os.symlink(target, link)


def cmd_fetch(manifest_path: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    items = parse_manifest(manifest_path)
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(download_deb, item, out_dir) for item in items]
        for fut in concurrent.futures.as_completed(futures):
            print(f"verified {fut.result()}", flush=True)


def cmd_install(deb_dir: Path) -> None:
    debs = sorted(deb_dir.glob("*.deb"))
    if not debs:
        raise RuntimeError(f"no .deb files in {deb_dir}")
    env = {**os.environ, "DEBIAN_FRONTEND": "noninteractive"}
    subprocess.run(["dpkg", "-i", *(str(p) for p in debs)], env=env, check=True)
    audit = subprocess.run(["dpkg", "--audit"], capture_output=True, text=True, check=True)
    if audit.stdout.strip():
        raise RuntimeError(f"dpkg --audit reported issues:\n{audit.stdout}")

    for link in CUDA_SYMLINKS:
        replace_symlink(link, CUDA_ROOT)

    profile = CUDA_ROOT / "bin/nvcc.profile"
    updated = re.sub(
        r"(?m)^TOP[ \t]*=.*$",
        f"TOP = {CUDA_ROOT}",
        profile.read_text(encoding="utf-8"),
    )
    profile.write_text(updated, encoding="utf-8")

    if PY_CU13_DIR.is_dir():
        replace_symlink(PY_CU13_DIR / "bin", CUDA_ROOT / "bin")
        replace_symlink(PY_CU13_DIR / "nvvm", CUDA_ROOT / "nvvm")
        sbsa_lib = CUDA_ROOT / "targets/sbsa-linux/lib"
        cu13_lib = PY_CU13_DIR / "lib"
        if cu13_lib.is_dir():
            for stale in cu13_lib.glob("libnvrtc-builtins.so.13.*"):
                if stale.name != "libnvrtc-builtins.so.13.5":
                    stale.unlink()
            for candidate in sorted(sbsa_lib.iterdir()):
                if candidate.is_dir():
                    continue
                if candidate.name.startswith("lib") and (
                    ".so." in candidate.name or candidate.name.endswith(".a")
                ):
                    replace_symlink(cu13_lib / candidate.name, candidate)
            nvvm_so = CUDA_ROOT / "nvvm/lib64/libnvvm.so.4.0.0"
            if nvvm_so.exists():
                replace_symlink(cu13_lib / "libnvvm.so.4", nvvm_so)

    subprocess.run(["ldconfig"], check=True)


def main(argv: list[str]) -> None:
    if len(argv) == 4 and argv[1] == "fetch":
        cmd_fetch(Path(argv[2]), Path(argv[3]))
    elif len(argv) == 3 and argv[1] == "install":
        cmd_install(Path(argv[2]))
    else:
        raise SystemExit("usage: cuda-13-5.py fetch <manifest> <out_dir> | install <deb_dir>")


if __name__ == "__main__":
    main(sys.argv)

#!/usr/bin/env python3
"""Patch Keys L10-35 attn.wo_b into a COPY of a dsgb10 rank .dsw file.

Never opens the stock rank file for write. Sidecar is native FP8 (5120, 8192)
+ UE8M0 scales (160, 256). Rank file stores column slices: weight 5120x2048 L1,
scale 160x64 natural. Updates per-tensor CRC32C and header toc_crc32c.
"""
from __future__ import annotations

import argparse
import os
import struct
import subprocess
import sys
from pathlib import Path

import torch
from safetensors import safe_open

HDR = struct.Struct("<8sIIIIII QQQQ II 64s256s32s")
ENT = struct.Struct("<128s128s96s II 4Q QQ IIII II 4Q")
LAYERS = range(10, 36)


def cstr(b: bytes) -> str:
    return b.split(b"\0", 1)[0].decode()


def crc32c_bytes(data: bytes, helper: Path) -> int:
    p = subprocess.run([str(helper)], input=data, capture_output=True, check=True)
    return int(p.stdout.strip(), 16)


def tile_l1(buf: bytes, n: int, k: int) -> bytes:
    """Natural [N,K] uint8 -> L1 [N/8][K/64][8][64]."""
    if n % 8 or k % 64:
        raise SystemExit(f"L1 shape {n}x{k} not aligned")
    if len(buf) != n * k:
        raise SystemExit(f"weight bytes {len(buf)} != {n}*{k}")
    src = memoryview(buf)
    out = bytearray(n * k)
    k64 = k // 64
    for row in range(n):
        r8, r = divmod(row, 8)
        row_base = r8 * k64 * 512 + r * 64
        src_row = row * k
        for kb in range(k64):
            s = src_row + kb * 64
            d = row_base + kb * 512
            out[d : d + 64] = src[s : s + 64]
    return bytes(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dsw", type=Path, required=True, help="ablit COPY of rankN.dsw (writable)")
    ap.add_argument("--sidecar", type=Path, required=True)
    ap.add_argument("--rank", type=int, required=True)
    ap.add_argument("--world", type=int, default=4)
    ap.add_argument("--crc", type=Path, required=True, help="crc32c_stdin binary")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    if args.dsw.resolve().as_posix().endswith("/ds41f-1214/rank0.dsw") or "/ds41f-1214/rank" in str(args.dsw):
        # extra belt: refuse stock subdir even if user passes it
        if "ds41f-1214-ablit" not in str(args.dsw):
            raise SystemExit(f"refuse to write stock dsw {args.dsw}")

    with args.dsw.open("rb") as f:
        raw_hdr = f.read(HDR.size)
        h = HDR.unpack(raw_hdr)
    magic, version, rank, world, n = h[0], h[1], h[3], h[4], h[5]
    toc_off, data_off = h[7], h[8]
    if magic != b"DSGB10W1":
        raise SystemExit(f"bad magic {magic!r}")
    if rank != args.rank or world != args.world:
        raise SystemExit(f"file rank {rank}/{world} != {args.rank}/{args.world}")
    print(f"dsw version={version} rank={rank}/{world} n={n} toc_off={toc_off}", flush=True)

    with args.dsw.open("rb") as f:
        f.seek(toc_off)
        toc = bytearray(f.read(n * 512))

    wanted = {}
    for lid in LAYERS:
        wanted[f"layers.{lid}.attn.wo_b.weight"] = lid
        wanted[f"layers.{lid}.attn.wo_b.scale"] = lid
    found = {}
    for i in range(n):
        e = ENT.unpack(toc[i * 512 : i * 512 + ENT.size])
        name = cstr(e[0])
        if name in wanted:
            found[name] = (i, e)
    missing = sorted(set(wanted) - set(found))
    if missing:
        raise SystemExit(f"dsw missing {missing[:5]}...")

    col_w = 8192 // args.world
    col_s = 256 // args.world
    c0w = args.rank * col_w
    c0s = args.rank * col_s

    patched = 0
    with safe_open(str(args.sidecar), framework="pt") as sf, args.dsw.open("r+b") as f:
        for name, (idx, e) in sorted(found.items()):
            dtype, ndim = e[3], e[4]
            shape = e[5 : 5 + ndim]
            offset, nbytes, kind, crc_old, layout = e[9], e[10], e[11], e[14], e[16]
            t = sf.get_tensor(name)
            u8 = t.view(torch.uint8).contiguous().cpu()
            if name.endswith(".weight"):
                if tuple(t.shape) != (5120, 8192):
                    raise SystemExit(f"{name} sidecar {tuple(t.shape)}")
                sl = u8[:, c0w : c0w + col_w].contiguous().numpy().tobytes()
                payload = tile_l1(sl, 5120, col_w)
                expect_shape = (5120, col_w)
                expect_layout = 1
            else:
                if tuple(t.shape) != (160, 256):
                    raise SystemExit(f"{name} sidecar scale {tuple(t.shape)}")
                payload = u8[:, c0s : c0s + col_s].contiguous().numpy().tobytes()
                expect_shape = (160, col_s)
                expect_layout = 0
            if tuple(shape[:ndim]) != expect_shape:
                raise SystemExit(f"{name} dsw shape {shape[:ndim]} != {expect_shape}")
            if layout != expect_layout:
                raise SystemExit(f"{name} layout {layout} != {expect_layout}")
            if kind != 3:
                raise SystemExit(f"{name} kind {kind} != cols")
            if len(payload) != nbytes:
                raise SystemExit(f"{name} bytes {len(payload)} != toc {nbytes}")
            crc = crc32c_bytes(payload, args.crc)
            print(
                f"  {name} off={offset} n={nbytes} crc {crc_old:08x} -> {crc:08x} "
                f"{'DRY' if args.dry_run else 'WRITE'}",
                flush=True,
            )
            if not args.dry_run:
                f.seek(offset)
                f.write(payload)
                # patch crc in TOC copy
                # crc32c is e[14], field after kind,nstack,nseg
                rec = bytearray(toc[idx * 512 : idx * 512 + ENT.size])
                rec_unpacked = list(ENT.unpack(rec))
                rec_unpacked[14] = crc
                new_rec = ENT.pack(*rec_unpacked)
                toc[idx * 512 : idx * 512 + ENT.size] = new_rec
            patched += 1

        if not args.dry_run:
            toc_crc = crc32c_bytes(bytes(toc), args.crc)
            f.seek(toc_off)
            f.write(toc)
            # header toc_crc32c is h[12], offset 68
            f.seek(68)
            f.write(struct.pack("<I", toc_crc))
            f.flush()
            os.fsync(f.fileno())
            print(f"wrote {patched} tensors toc_crc32c={toc_crc:08x}", flush=True)
        else:
            print(f"dry-run {patched} tensors", flush=True)


if __name__ == "__main__":
    main()

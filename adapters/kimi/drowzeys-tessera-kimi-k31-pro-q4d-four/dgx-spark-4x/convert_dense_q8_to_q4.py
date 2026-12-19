#!/usr/bin/env python3
"""
Convert EXLR8 v4 dense shards (`exlr8-dense-*.safetensors`) from `int8 g32` (`q8`/`s8`)
to native Tessera `int4 g32` (`q4`/`s4`, `block::INT4_G32` symmetric Nibble layout),
creating a shadow model directory with relative symlinks to the untouched `experts/`,
`manifests/`, `hashes/`, `exlr8-vocab.safetensors`, and tokenizer/config files.

Usage:
    python3 convert_dense_q8_to_q4.py /path/to/kimi-k3.1-pro-exlr8 /path/to/kimi-k3.1-pro-exlr8-q4d

On a 20-core NVIDIA Grace CPU (DGX Spark), converts all 577 dense matrices across 93 shards
(48.20 GB -> 28.30 GB) in ~100 seconds using OpenMP.
"""
import ctypes
import glob
import json
import os
import struct
import subprocess
import sys
import tempfile
import time

CPP_SRC = r"""
#include <cstdint>
#include <cmath>
#include <cstring>
#include <omp.h>

static inline float fp16_to_f32(uint16_t h) {
    uint32_t s = (uint32_t)(h & 0x8000u) << 16;
    uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x3FFu;
    uint32_t u;
    if (e == 0) {
        if (m == 0) u = s;
        else {
            float v = ldexpf((float)m, -24);
            return (h & 0x8000u) ? -v : v;
        }
    } else if (e == 31) {
        u = s | 0x7F800000u | (m << 13);
    } else {
        u = s | ((e + 112u) << 23) | (m << 13);
    }
    float f;
    memcpy(&f, &u, 4);
    return f;
}

static inline uint16_t f32_to_fp16(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    uint32_t s = (u >> 16) & 0x8000u;
    int32_t e = (int32_t)((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t m = u & 0x7FFFFFu;
    if (e <= 0) {
        if (e < -10) return (uint16_t)s;
        m = (m | 0x800000u) >> (1 - e);
        return (uint16_t)(s | ((m + 0x1000u) >> 13));
    } else if (e >= 31) {
        return (uint16_t)(s | 0x7BFFu);
    }
    uint32_t r = (m + 0x1000u);
    if (r & 0x800000u) { r = 0; e++; if (e >= 31) return (uint16_t)(s | 0x7BFFu); }
    return (uint16_t)(s | ((uint32_t)e << 10) | (r >> 13));
}

// Matches Tessera `block::INT4_G32` (`block::Nibble`, HALVES=false, B=32):
// decode(q) = (q - 8) * scale; low nibble = even index, high nibble = odd index.
extern "C" void convert_q8_to_q4(const int8_t* q8, const uint16_t* s8, uint8_t* q4, uint16_t* s4, int64_t ngroups) {
    #pragma omp parallel for schedule(static)
    for (int64_t g = 0; g < ngroups; g++) {
        float sc8 = fp16_to_f32(s8[g]);
        const int8_t* src = q8 + g * 32;
        float x[32];
        float hi = 0.0f, lo = 0.0f;
        for (int k = 0; k < 32; k++) {
            float v = (float)src[k] * sc8;
            x[k] = v;
            if (v > hi) hi = v;
            if (v < lo) lo = v;
        }
        float neg = -lo;
        float top = 0.0f;
        if (hi > neg) top = hi;
        else if (neg > hi) top = lo;
        else if (hi > 0.0f) {
            for (int k = 0; k < 32; k++) {
                if (fabsf(x[k]) == hi) { top = x[k]; break; }
            }
        }
        uint16_t sh = f32_to_fp16(top / -8.0f);
        s4[g] = sh;
        float sc4 = fp16_to_f32(sh);
        float inv = (sc4 != 0.0f) ? (1.0f / sc4) : 0.0f;
        uint8_t* dst = q4 + g * 16;
        for (int j = 0; j < 16; j++) {
            float a = floorf(x[2*j] * inv + 8.5f);
            float b = floorf(x[2*j+1] * inv + 8.5f);
            int qa = a < 0.0f ? 0 : (a > 15.0f ? 15 : (int)a);
            int qb = b < 0.0f ? 0 : (b > 15.0f ? 15 : (int)b);
            dst[j] = (uint8_t)(qa | (qb << 4));
        }
    }
}
"""


def compile_helper(tmpdir: str):
    cpp_path = os.path.join(tmpdir, "q8q4.cpp")
    so_path = os.path.join(tmpdir, "libq8q4.so")
    with open(cpp_path, "w") as f:
        f.write(CPP_SRC)
    subprocess.run(["g++", "-O3", "-fopenmp", "-shared", "-fPIC", cpp_path, "-o", so_path], check=True)
    lib = ctypes.CDLL(so_path)
    lib.convert_q8_to_q4.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64
    ]
    return lib


def main():
    if len(sys.argv) != 3:
        print(f"Usage: {sys.argv[0]} <src_exlr8_dir> <dst_q4d_dir>")
        sys.exit(1)

    src_root = os.path.abspath(sys.argv[1])
    dst_root = os.path.abspath(sys.argv[2])
    os.makedirs(os.path.join(dst_root, "dense"), exist_ok=True)

    # Create relative symlinks so NFS/sshfs mounts resolve cleanly on worker nodes.
    rel_top = os.path.relpath(src_root, dst_root)
    for item in [
        "experts", "manifests", "hashes", "config.json", "generation_config.json",
        "tokenizer.json", "tokenizer_config.json", "tiktoken.model", "README.md", "LICENSE",
    ]:
        if os.path.exists(os.path.join(src_root, item)):
            link_path = os.path.join(dst_root, item)
            if os.path.islink(link_path) or os.path.exists(link_path):
                os.unlink(link_path)
            os.symlink(os.path.join(rel_top, item), link_path)

    rel_vocab = os.path.relpath(
        os.path.join(src_root, "dense", "exlr8-vocab.safetensors"),
        os.path.join(dst_root, "dense"),
    )
    vocab_link = os.path.join(dst_root, "dense", "exlr8-vocab.safetensors")
    if os.path.islink(vocab_link) or os.path.exists(vocab_link):
        os.unlink(vocab_link)
    os.symlink(rel_vocab, vocab_link)

    with tempfile.TemporaryDirectory() as tmpdir:
        lib = compile_helper(tmpdir)
        files = sorted(glob.glob(os.path.join(src_root, "dense", "exlr8-dense-*.safetensors")))
        print(f"Converting {len(files)} dense shards from int8 g32 -> int4 g32...", flush=True)
        t0 = time.time()
        total_in = 0
        total_out = 0
        n_conv = 0

        for idx, path in enumerate(files):
            fn = os.path.basename(path)
            out_path = os.path.join(dst_root, "dense", fn)
            with open(path, "rb") as f:
                hlen = struct.unpack("<Q", f.read(8))[0]
                hdr = json.loads(f.read(hlen))
                raw = f.read()
            total_in += len(raw)

            meta = dict(hdr.get("__metadata__", {}))
            mats = json.loads(meta.get("matrices", "{}"))
            i8_stems = set()
            for m, info in mats.items():
                if info.get("format") == "int8 g32":
                    info["format"] = "int4 g32"
                    i8_stems.add(m)
                    n_conv += 1
            meta["matrices"] = json.dumps(mats, separators=(",", ":"))

            new_hdr = {"__metadata__": meta}
            chunks = []
            cur = 0

            def add_tensor(name, dtype, shape, buf):
                nonlocal cur
                n = len(buf)
                new_hdr[name] = {"dtype": dtype, "shape": shape, "data_offsets": [cur, cur + n]}
                chunks.append(buf)
                cur += n

            keys = [k for k in hdr.keys() if k != "__metadata__" and not k.startswith("__pad.")]
            done_stems = set()
            for k in keys:
                stem = None
                if k.endswith(".q8"):
                    stem = k[:-3]
                elif k.endswith(".s8"):
                    stem = k[:-3]
                elif k.endswith(".record"):
                    stem = k[:-7]

                if stem in i8_stems:
                    if k.endswith(".record"):
                        b0, b1 = hdr[k]["data_offsets"]
                        rec = list(struct.unpack("<8q", raw[b0:b1]))
                        rec[0] = 2  # INT4 in Tessera exlr8/format.rs
                        add_tensor(k, "I64", [8], struct.pack("<8q", *rec))
                    elif k.endswith(".q8") and stem not in done_stems:
                        done_stems.add(stem)
                        q8_info = hdr[stem + ".q8"]
                        s8_info = hdr[stem + ".s8"]
                        out_d, in_d = q8_info["shape"]
                        assert in_d % 32 == 0
                        ng = out_d * (in_d // 32)
                        q8_b = memoryview(raw)[q8_info["data_offsets"][0]:q8_info["data_offsets"][1]]
                        s8_b = memoryview(raw)[s8_info["data_offsets"][0]:s8_info["data_offsets"][1]]
                        q8_buf = (ctypes.c_char * len(q8_b)).from_buffer_copy(q8_b)
                        s8_buf = (ctypes.c_char * len(s8_b)).from_buffer_copy(s8_b)
                        q4_buf = (ctypes.c_char * (ng * 16))()
                        s4_buf = (ctypes.c_char * (ng * 2))()
                        lib.convert_q8_to_q4(
                            ctypes.addressof(q8_buf), ctypes.addressof(s8_buf),
                            ctypes.addressof(q4_buf), ctypes.addressof(s4_buf), ng,
                        )
                        add_tensor(stem + ".q4", "U8", [out_d, in_d // 2], bytes(q4_buf))
                        add_tensor(stem + ".s4", "F16", [out_d, in_d // 32], bytes(s4_buf))
                    elif k.endswith(".s8"):
                        continue
                else:
                    info = hdr[k]
                    b0, b1 = info["data_offsets"]
                    add_tensor(k, info["dtype"], info["shape"], raw[b0:b1])

            hdr_bytes = json.dumps(new_hdr, separators=(",", ":")).encode("utf-8")
            pad = (-len(hdr_bytes)) % 8
            if pad:
                hdr_bytes += b" " * pad
            tmp_path = out_path + ".tmp"
            with open(tmp_path, "wb") as f:
                f.write(struct.pack("<Q", len(hdr_bytes)))
                f.write(hdr_bytes)
                for c in chunks:
                    f.write(c)
            os.replace(tmp_path, out_path)
            total_out += cur
            if (idx + 1) % 15 == 0 or idx + 1 == len(files):
                print(
                    f"  [{idx+1}/{len(files)}] {time.time()-t0:.1f}s "
                    f"in={total_in/1e9:.2f}GB out={total_out/1e9:.2f}GB",
                    flush=True,
                )

        print(
            f"DONE: {n_conv} matrices converted in {time.time()-t0:.1f}s "
            f"({total_in/1e9:.2f}GB -> {total_out/1e9:.2f}GB)"
        )


if __name__ == "__main__":
    main()

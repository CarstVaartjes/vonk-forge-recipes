# SPDX-License-Identifier: Apache-2.0
"""Disk-backed Hy4/Hy4.1 Flash Engram rows AND row scales. Zero RAM table, zero RAM scales."""
import ctypes
import os

import numpy as np
import torch

_LIB = ctypes.CDLL(os.path.join(os.path.dirname(__file__), "rowread.so"))
_LIB.read_rows.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int, ctypes.c_void_p]
_LIB.read_rows_pair.argtypes = [
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_int64, ctypes.c_int, ctypes.c_int,
    ctypes.c_void_p, ctypes.c_void_p,
]

# Cache opened fds per file path so weight and scale reuse the same fd.
_FD_CACHE: dict[str, int] = {}


def _locate(tensor):
    """(fd, byte offset) of a CPU safetensors view inside its memory-mapped file."""
    ptr, size = tensor.data_ptr(), tensor.numel() * tensor.element_size()
    with open("/proc/self/maps") as maps:
        for line in maps:
            f = line.rstrip("\n").split(maxsplit=5)
            lo, hi = (int(x, 16) for x in f[0].split("-"))
            if lo <= ptr and ptr + size <= hi:
                if len(f) == 6 and f[5].endswith(".safetensors"):
                    path = f[5]
                    fd = _FD_CACHE.get(path)
                    if fd is None:
                        fd = os.open(path, os.O_RDONLY)
                        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_RANDOM)
                        _FD_CACHE[path] = fd
                    return fd, ptr - lo + int(f[2], 16)
                break
    raise ValueError("Engram disk offload needs lazy, file-backed safetensors")


class FlashDiskTable:
    def __init__(self):
        self.fd = self.offset = None
        self.dtype = self.dim = self.row_bytes = None
        self.scale_fd = self.scale_offset = None
        self.scale_dtype = self.scale_bytes = None
        self.scale = None  # stays None when scales are disk-offloaded

    def bind(self, is_weight, tensor):
        if is_weight:
            self.fd, self.offset = _locate(tensor)
            self.dtype, self.dim = tensor.dtype, tensor.shape[1]
            self.row_bytes = self.dim * tensor.element_size()
        else:
            if os.environ.get("HY41_ENGRAM_SCALE_DISK", "1") == "1":
                self.scale_fd, self.scale_offset = _locate(tensor)
                self.scale_dtype = tensor.dtype
                self.scale_bytes = tensor.element_size()
                self.scale = None
            else:
                self.scale = tensor.clone()


def fetch(tables, hashes, starts, ends):
    """Read distinct rows (and disk-offloaded scales) for several layers in one pooled pass."""
    parts, fds, offs, soffs = [], [], [], []
    use_disk_scale = any(t.scale_offset is not None for t in tables)
    for t, h, lo, hi in zip(tables, hashes, starts, ends):
        live = (h >= lo) & (h < hi)
        ids, inv = np.unique(h[live].astype(np.int64) - lo, return_inverse=True)
        compact = np.full(h.shape, -1, dtype=np.int32)
        compact[live] = inv.reshape(-1)
        parts.append((t, ids, compact))
        fds.append(np.full(len(ids), t.fd, dtype=np.int32))
        offs.append(t.offset + ids * t.row_bytes)
        if use_disk_scale:
            soffs.append(t.scale_offset + ids * t.scale_bytes)
    fds = np.concatenate(fds)
    offs = np.concatenate(offs).astype(np.int64)
    rb = tables[0].row_bytes
    buf = torch.empty((max(len(fds), 1), rb), dtype=torch.uint8)
    sbuf = None
    if len(fds):
        if use_disk_scale:
            soffs = np.concatenate(soffs).astype(np.int64)
            sb = tables[0].scale_bytes
            sbuf = torch.empty((len(fds), sb), dtype=torch.uint8)
            if _LIB.read_rows_pair(fds.ctypes.data, offs.ctypes.data, soffs.ctypes.data, len(fds), rb, sb, buf.data_ptr(), sbuf.data_ptr()):
                raise OSError("Engram table+scale read failed")
        else:
            if _LIB.read_rows(fds.ctypes.data, offs.ctypes.data, len(fds), rb, buf.data_ptr()):
                raise OSError("Engram table read failed")
    result, at = [], 0
    for t, ids, compact in parts:
        k = len(ids)
        rows = buf[at : at + k] if k else torch.zeros((1, rb), dtype=torch.uint8)
        scales = None
        if t.scale_offset is not None:
            if k:
                scales = sbuf[at : at + k].contiguous().view(t.scale_dtype).squeeze(-1)
            else:
                scales = torch.ones(1, dtype=t.scale_dtype)
        elif t.scale is not None:
            scales = t.scale[torch.from_numpy(ids)] if k else torch.ones(1, dtype=t.scale.dtype)
        result.append((rows.contiguous().view(t.dtype), scales, torch.from_numpy(compact)))
        at += k
    return result

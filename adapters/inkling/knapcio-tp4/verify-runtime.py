"""Fail the image build unless our Inkling 2 Mini four-Spark packaging is complete."""

from __future__ import annotations

import os
from pathlib import Path


def main() -> None:
    launcher = Path("/opt/vonk/bin/sglang-serve")
    if not launcher.is_file() or not os.access(launcher, os.X_OK):
        raise SystemExit("Vonk SGLang launcher is missing or not executable")
    nccl = Path("/opt/vonk/lib/libnccl.so.2")
    if not nccl.is_file():
        raise SystemExit("the pinned NCCL 2.30.7 runtime is missing")
    for root, relative in (
        ("/opt/inkling-overlay", "sitecustomize.py"),
        ("/opt/inkling-overlay", "inkling_vcap/policies/df-SLDF2x.json"),
        ("/opt/inkling-overlay", "inkling_draftbytes/hotvocab/inkling2-mini-hot-r2.json"),
        ("/opt/inkling-tp4", "sitecustomize.py"),
        ("/opt/inkling-tp4", "inkling_sgl_roce.py"),
        ("/opt/inkling-roce", "inkling_roce/adapter.py"),
        ("/opt/inkling-roce-proxy", ""),
    ):
        target = Path(root) / relative
        if not target.exists():
            raise SystemExit(f"packaged file is missing: {target}")
    if not any(Path("/opt/inkling-roce-proxy").glob("roce_proxy-*.so")):
        raise SystemExit("the RoCEnante RDMA proxy was not built into the image")


if __name__ == "__main__":
    main()

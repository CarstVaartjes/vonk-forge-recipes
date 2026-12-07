"""Verify the atakann vllm-ernie image packaging at build time."""

from __future__ import annotations

import importlib
import os
import shutil
from pathlib import Path

PATCHED = Path(
    "/usr/local/lib/python3.12/dist-packages/vllm_ernie/models/ernie5_5/nvidia/attention.py"
)


def main() -> None:
    if not PATCHED.is_file():
        raise SystemExit(f"the GB10 ERNIE attention file is missing: {PATCHED}")
    if not os.access("/opt/vonk/bin/vllm", os.X_OK):
        raise SystemExit("the Vonk vLLM launcher is not executable")
    if shutil.which("vllm") is None:
        raise SystemExit("vllm is not on PATH in the base image")
    importlib.import_module("vllm_ernie")
    importlib.import_module("vllm_ernie.models.ernie5_5.nvidia.attention")


if __name__ == "__main__":
    main()

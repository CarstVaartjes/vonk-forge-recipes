"""Verify the atakann vllm-mimo-nvfp4 image packaging at build time."""

from __future__ import annotations

import importlib
import os
import shutil
from pathlib import Path

SITE = Path("/usr/local/lib/python3.14/dist-packages/vllm")
PATCHED = (
    SITE / "model_executor/models/mimo_v2.py",
    SITE / "model_executor/models/mimo_v2_mtp.py",
)
MODULES = (
    "vllm.model_executor.models.mimo_v2",
    "vllm.model_executor.models.mimo_v2_mtp",
)


def main() -> None:
    for path in PATCHED:
        if not path.is_file():
            raise SystemExit(f"required MiMo model file is missing: {path}")
    if not os.access("/opt/vonk/bin/vllm", os.X_OK):
        raise SystemExit("the Vonk vLLM launcher is not executable")
    if shutil.which("vllm") is None:
        raise SystemExit("vllm is not on PATH in the base image")
    for module in MODULES:
        importlib.import_module(module)


if __name__ == "__main__":
    main()

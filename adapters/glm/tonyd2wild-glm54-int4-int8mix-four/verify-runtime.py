"""Fail the adapter build unless the image carries the pieces the GLM 5.4 launch needs."""

from __future__ import annotations

import ctypes
import os

HELPER = "/opt/flash-syslib/libroce_1shot_verbs.so"


def main() -> None:
    for path in ("/usr/local/bin/vllm", "/opt/vonk/bin/vllm"):
        if not os.access(path, os.X_OK):
            raise SystemExit(f"required executable is missing: {path}")
    helper = ctypes.CDLL(HELPER)
    for symbol in ("roce_ar_create", "roce_ar_get_local_info", "roce_ar_connect_and_start"):
        getattr(helper, symbol)


if __name__ == "__main__":
    main()

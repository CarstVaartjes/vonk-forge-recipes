#!/usr/bin/env python3
"""Refuse local files as image sources in ALDRISE's server_ipc.py (security edge).

At the pinned engine commit the server's image loader opens any ``file://`` URI or any
existing path an image part of a request names, so an API client could make the server
read files inside the workload. This removes both branches: a ``data:`` URI, plain base64
and an ``http(s)`` URL still load, as in the platform's vLLM recipes, which read local media
only from an allow-listed directory. A request naming a local path now fails as invalid
base64, like any other undecodable image. The patch fails the build if the source moved.
"""

import sys
from pathlib import Path

FILE_URI = """        if s.startswith("file://"):
            with open(s[7:], "rb") as f:
                return f.read()
"""
LOCAL_PATH = """        if os.path.isfile(s):
            with open(s, "rb") as f:
                return f.read()
"""


def main(path: Path) -> None:
    text = path.read_text()
    for block in (FILE_URI, LOCAL_PATH):
        if text.count(block) != 1:
            sys.exit(f"{path}: the image loader no longer matches the patch")
        text = text.replace(block, "")
    path.write_text(text)


if __name__ == "__main__":
    main(Path(sys.argv[1]))

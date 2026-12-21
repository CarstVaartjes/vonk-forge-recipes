#!/usr/bin/env python3
"""Refuse local files as image sources in qwenfront's vision.rs (security edge).

At the pinned commit the front end's image loader reads any ``file://`` URI or any other
string an image part of a request names as a local path, and its error echoes the path,
so an API client could make the workload read its own files. This removes the ``file://``
branch and turns the bare-path branch into a fixed error, which the server answers with
400 like any other bad image. A ``data:`` URI still loads; the creator's http(s) refusal is
untouched. The patch fails the build if the source moved.
"""

import sys
from pathlib import Path

FILE_URI = """    } else if let Some(path) = spec.strip_prefix("file://") {
        std::fs::read(path).map_err(|e| format!("cannot read image {path}: {e}"))
"""
LOCAL_PATH = """        std::fs::read(spec).map_err(|e| format!("cannot read image {spec}: {e}"))
"""
REFUSED = """        Err("local image sources are disabled; pass data:image/...;base64,...".to_string())
"""


def main(path: Path) -> None:
    text = path.read_text()
    for block, replacement in ((FILE_URI, ""), (LOCAL_PATH, REFUSED)):
        if text.count(block) != 1:
            sys.exit(f"{path}: the image loader no longer matches the patch")
        text = text.replace(block, replacement)
    if "std::fs" in text:
        sys.exit(f"{path}: the image loader still reads local files")
    path.write_text(text)


if __name__ == "__main__":
    main(Path(sys.argv[1]))

#!/usr/bin/env python3
"""Build the kit's index_topk 2044 sibling of the checkpoint (oneshot.sh step 3/4) as a view of the read-only Model.

Usage: topk-view.py <checkpoint directory> <view directory>

The B12X sparse kernel is specialised at a top-k of 2048 while the indexer widens its buffer by the always-selected tail
of 3, so the kit serves a sibling whose config.json carries index_topk 2044 (511 pools x 4 + tail 3 = 2047, padded to
2048). The kit hard-links the weights; the Model is a read-only mount, so every file but config.json is a symlink to it.
A rerun refreshes the links and rewrites config.json, so a half-built view heals on the next start.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path


def build(source: Path, view: Path) -> None:
    config = json.loads((source / "config.json").read_text(encoding="utf-8"))
    config.setdefault("text_config", config)["index_topk"] = 2044
    view.mkdir(parents=True, exist_ok=True)
    for path in source.iterdir():
        if path.name == "config.json":
            continue
        link = view / path.name
        link.unlink(missing_ok=True)
        link.symlink_to(path)
    temporary = view / ".config.json.tmp"
    temporary.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    temporary.replace(view / "config.json")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("usage: topk-view.py <checkpoint directory> <view directory>")
    build(Path(sys.argv[1]), Path(sys.argv[2]))

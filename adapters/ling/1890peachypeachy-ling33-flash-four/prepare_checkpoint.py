"""Build the creator's hybrid Ling 3.3 Flash checkpoint once on this Spark.

The kit's ``merge_fp8_trunk.py`` joins two downloads into a third directory: it hard-links Xylolabs' NVFP4 expert shards,
rewrites inclusionAI's two block-FP8 trunk shards without the routed experts they hold, and writes the index and
``config.json`` that go with them. It runs here unchanged but for two things the platform needs: its fixed directory
(``/var/tmp/models/``) becomes one in the installation's cache, and ``os.link`` makes symlinks, because the Models are
read-only mounts on another filesystem.

``FINAL`` records both Model revisions and the script's own digest, and is reused only while they match. It is built in a
staging directory, synced and renamed into place, so an interrupted start leaves nothing a later one would trust.
"""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import sys
import time
from pathlib import Path

MERGE = Path("/opt/vonk/kit/merge_fp8_trunk.py")
ROOT_LINE = 'M = "/var/tmp/models/"\n'
# The names the script gives its two inputs and its output, under that directory.
EXPERTS = "Ling-3.3-flash-NVFP4"
TRUNK = "Ling-3.3-flash-fp8trunk"
MERGED = "Ling-3.3-flash-NVFP4-FP8T"
FINAL = "checkpoint"
IDENTITY = "identity"


def log(message: str) -> None:
    print(f"ling33 checkpoint: {message}", file=sys.stderr, flush=True)


def merge_source(script: Path, directory: Path) -> str:
    """The creator's script, reading and writing under ``directory``."""
    source = script.read_text(encoding="utf-8")
    if source.count(ROOT_LINE) != 1:
        raise SystemExit(f"{script} does not set its directory as {ROOT_LINE.strip()}")
    return source.replace(ROOT_LINE, f"M = {f'{directory}/'!r}\n")


def identity(script: Path) -> str:
    revisions = [
        os.environ.get(name, "")
        for name in ("VONK_MODEL_REVISION", "VONK_TRUNK_REVISION")
    ]
    if not all(re.fullmatch(r"[0-9a-f]{40}", revision) for revision in revisions):
        raise SystemExit(
            "VONK_MODEL_REVISION and VONK_TRUNK_REVISION must be 40-hex commits"
        )
    return "\n".join([*revisions, hashlib.sha256(script.read_bytes()).hexdigest()])


def prepare(experts: Path, trunk: Path, cache: Path, script: Path = MERGE) -> Path:
    """The merged checkpoint's directory under ``cache``, built when it is not there."""
    wanted, final = identity(script), cache / FINAL
    recorded = final / IDENTITY
    if not recorded.is_file() or recorded.read_text(encoding="utf-8") != wanted:
        shutil.rmtree(cache, ignore_errors=True)
        stage = cache / f"{FINAL}.partial"
        stage.mkdir(parents=True)
        (stage / EXPERTS).symlink_to(experts.resolve(strict=True))
        (stage / TRUNK).symlink_to(trunk.resolve(strict=True))
        log(
            "writing the FP8 trunk shards (about 19 GB) beside links to the NVFP4 experts"
        )
        started = time.monotonic()
        os.link = lambda source, link: os.symlink(os.path.realpath(source), link)
        code = compile(merge_source(script, stage), str(script), "exec")
        exec(code, {"__name__": "__main__"})  # noqa: S102  the image's copy of the kit's script
        (stage / IDENTITY).write_text(wanted, encoding="utf-8")
        os.sync()  # a crash after the rename must not leave a truncated shard behind
        stage.rename(final)
        log(f"ready after {time.monotonic() - started:.0f} s")
    return final / MERGED


if __name__ == "__main__":
    prepare(*map(Path, sys.argv[1:4]))

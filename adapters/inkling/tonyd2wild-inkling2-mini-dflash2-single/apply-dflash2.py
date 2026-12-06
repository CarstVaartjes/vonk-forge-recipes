"""Bake tonyd2wild's four DFlash2 vLLM patches into the image's own vLLM files at build time.

The creator's prepare_dflash2.sh copies the four stock files out of the image, checks their
sha256, applies dflash2/patches/*.diff and checks the result, then bind-mounts the patched
files over the image. This does the same on the installed package in place: every stock file
must match the creator's SHA256SUMS before patching and every patched file after, or the
build fails.
"""

from __future__ import annotations

import hashlib
import importlib.util
import re
import sys
from pathlib import Path

# in-image path under the vllm package : name in dflash2/SHA256SUMS
FILES = {
    "model_executor/models/qwen3_dflash.py": "qwen3_dflash.py",
    "model_executor/models/qwen3_dflash2.py": "qwen3_dflash2.py",
    "v1/worker/gpu/spec_decode/dflash2/speculator.py": "dflash2_speculator.py",
    "v1/worker/gpu/spec_decode/eagle/eagle3_utils.py": "eagle3_utils.py",
}
HUNK = re.compile(r"^@@ -(\d+)(?:,\d+)? \+\d+(?:,\d+)? @@")


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sums(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        digest, name = line.split()
        out[name] = digest
    return out


def apply_diff(text: str, diff: str) -> str:
    """Apply one single-file unified diff; every context and removed line must match exactly."""
    lines = text.split("\n")
    hunks: list[tuple[int, list[str], list[str]]] = []
    for raw in diff.split("\n"):
        header = HUNK.match(raw)
        if header:
            hunks.append((int(header.group(1)), [], []))
        elif hunks and raw[:1] in (" ", "-", "+"):
            _, old, new = hunks[-1]
            if raw[0] != "+":
                old.append(raw[1:])
            if raw[0] != "-":
                new.append(raw[1:])
    shift = 0
    for start, old, new in hunks:
        at = start - 1 + shift
        if lines[at : at + len(old)] != old:
            raise SystemExit(f"hunk at line {start} does not match the file")
        lines[at : at + len(old)] = new
        shift += len(new) - len(old)
    return "\n".join(lines)


def main() -> None:
    root = Path(sys.argv[1])
    spec = importlib.util.find_spec("vllm")
    if spec is None or spec.origin is None:
        raise SystemExit("the vllm package is not importable")
    package = Path(spec.origin).parent
    expected = sums(root / "SHA256SUMS")
    for rel, name in FILES.items():
        target = package / rel
        stock = target.read_bytes()
        if sha256(stock) != expected[f"stock/{name}"]:
            raise SystemExit(
                f"{rel} in this image is not the file the patches were made against"
            )
        diffs = [p for p in sorted((root / "patches").glob("*.diff")) if f"b/vllm/{rel}\n" in p.read_text(encoding="utf-8")]
        if len(diffs) != 1:
            raise SystemExit(f"{rel}: expected one patch, found {len(diffs)}")
        patched = apply_diff(stock.decode("utf-8"), diffs[0].read_text(encoding="utf-8"))
        if sha256(patched.encode("utf-8")) != expected[name]:
            raise SystemExit(f"{rel}: the patched file differs from the creator's")
        target.write_text(patched, encoding="utf-8")
        print(f"patched {rel}")


main()

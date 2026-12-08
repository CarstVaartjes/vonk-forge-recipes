"""Apply the kit's three vLLM patches to the vLLM in the base image, with sha256 checks.

tonyd2wild's patches/prepare.sh does this on the host and the launcher mounts the results read-only
over site-packages; here the same checks and the same diffs run once at image build time, so the
patched files are part of the image.
"""

from __future__ import annotations

import hashlib
import importlib.util
import os
import re
from pathlib import Path

PATCH_DIR = Path(__file__).resolve().parent / "patches"
# path inside site-packages | patch file | sha256 of the stock file | sha256 after the patch
# (the FILES table of the kit's patches/prepare.sh)
FILES = (
    (
        "vllm/model_executor/layers/quantization/fp8.py",
        "fp8_nvfp4a16.patch",
        "8c7b521d69537ffa88f54fca75accc9de4dad4c4c9afed47d3585068dfe1ac13",
        "fceb32ba9998759ef89d346138fd034cd697234edd4ee0a58d950076411318e5",
    ),
    (
        "vllm/v1/attention/ops/triton_decode_attention.py",
        "triton_decode_attention.patch",
        "cfcceec1d5dc64bca60474fb237f678e1634f7d238a029c20354f11b00ffe420",
        "125242fa5c2fac6de525fccf99369c976f78888a22837d930aac815f9b85227f",
    ),
    (
        "vllm/v1/worker/extensible_kv_cache.py",
        "extensible_kv_cache.patch",
        "9769fda3c812896f10515deacf0f45f62a62fc6e48c6acddf868d14e43cf634a",
        "8992be16fdf8b8cd5569a23686112a7cc34775136ff2783490155d9a48f1385d",
    ),
)
HUNK = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def apply_unified(source: list[str], patch: str) -> list[str]:
    """Apply a single-file unified diff; every hunk must match its context exactly."""
    out: list[str] = []
    pos = 0
    lines = patch.splitlines(keepends=True)
    i = 0
    while i < len(lines) and not lines[i].startswith("@@"):
        i += 1
    while i < len(lines):
        match = HUNK.match(lines[i])
        if match is None:
            raise SystemExit(f"unexpected patch line: {lines[i]!r}")
        start = int(match.group(1)) - 1 if int(match.group(2) or 1) else int(match.group(1))
        i += 1
        if start < pos:
            raise SystemExit("hunks overlap or are out of order")
        out.extend(source[pos:start])
        pos = start
        while i < len(lines) and not lines[i].startswith("@@"):
            tag, text = lines[i][:1], lines[i][1:]
            if tag in (" ", "-"):
                if pos >= len(source) or source[pos] != text:
                    raise SystemExit(f"patch context does not match line {pos + 1}: {text!r}")
                pos += 1
                if tag == " ":
                    out.append(text)
            elif tag == "+":
                out.append(text)
            elif tag != "\\":
                raise SystemExit(f"unexpected hunk line: {lines[i]!r}")
            i += 1
    out.extend(source[pos:])
    return out


def main() -> None:
    spec = importlib.util.find_spec("vllm")
    if spec is None or spec.origin is None:
        raise SystemExit("the vllm package is not importable in the base image")
    site = Path(spec.origin).parent.parent
    for rel, patch_name, want_stock, want_patched in FILES:
        target = site / rel
        stock = target.read_bytes()
        if sha256(stock) != want_stock:
            raise SystemExit(f"stock {rel} is not the version the patch was made for ({sha256(stock)})")
        patch = (PATCH_DIR / patch_name).read_text(encoding="utf-8")
        patched = "".join(apply_unified(stock.decode("utf-8").splitlines(keepends=True), patch)).encode("utf-8")
        if sha256(patched) != want_patched:
            raise SystemExit(f"patched {rel} has an unexpected sha256 ({sha256(patched)})")
        temporary = target.with_name(target.name + ".new")
        temporary.write_bytes(patched)
        os.chmod(temporary, 0o644)
        os.replace(temporary, target)
        print(f"patched {rel}")


if __name__ == "__main__":
    main()

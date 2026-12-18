# SPDX-License-Identifier: AGPL-3.0-only
"""Validate inline images before passing them to the checkpoint's Tekken processor."""

import base64
import io
from pathlib import Path

from PIL import Image

MIMES = {"PNG": "image/png", "JPEG": "image/jpeg", "WEBP": "image/webp"}
BUDGET = 6 << 20


def mime(data):
    try:
        with Image.open(io.BytesIO(data), formats=list(MIMES)) as img:
            if img.width * img.height > 16_000_000 or getattr(img, "is_animated", False):
                raise ValueError("Expected one frame, up to 16 MP")
            kind = MIMES[img.format]
            img.verify()
    except Exception as exc:
        raise ValueError("Invalid, animated or oversized image") from exc
    return kind


def prompt(text, paths):
    if not paths:
        return text
    chunks = []
    for path in paths:
        with Path(path).open("rb") as f:
            raw = f.read(BUDGET + 1)
        if len(raw) > BUDGET:
            raise ValueError("Image exceeds 6 MiB")
        url = f"data:{mime(raw)};base64," + base64.b64encode(raw).decode("ascii")
        chunks.append({"type": "image_url", "image_url": {"url": url}})
    return [*chunks, {"type": "text", "text": text}]


def validate(messages, enabled=True):
    if not isinstance(messages, list) or not messages:
        raise ValueError("Expected messages")
    count = total = 0
    for m in messages:
        if not isinstance(m, dict) or m.get("role") not in ("system", "user", "assistant"):
            raise ValueError("Invalid message")
        content = m.get("content")
        if isinstance(content, str):
            continue
        if not isinstance(content, list) or not content or m["role"] != "user":
            raise ValueError("Only user messages support content parts")
        for part in content:
            if not isinstance(part, dict):
                raise TypeError("Invalid message part")
            if part.get("type") == "text" and isinstance(part.get("text"), str):
                continue
            value = part.get("image_url")
            if part.get("type") != "image_url" or not enabled:
                raise ValueError("Unsupported message part")
            if not isinstance(value, dict) or not isinstance(value.get("url"), str):
                raise TypeError("Expected image_url.url")
            header, _, payload = value["url"].partition(",")
            count += 1
            if count > 4 or header not in {f"data:{kind};base64" for kind in MIMES.values()}:
                raise ValueError("Send 1 to 4 inline PNG, JPEG or WebP images")
            raw = base64.b64decode(payload, validate=True)
            total += len(raw)
            if total > BUDGET or header != f"data:{mime(raw)};base64":
                raise ValueError("Invalid image type or combined size exceeds 6 MiB")
    return count


def pack(image):
    import numpy as np

    c, h, w = image.shape
    if c != 3 or h % 28 or w % 28 or not 28 <= min(h, w) <= max(h, w) <= 1540:
        raise ValueError("Unsupported patch grid")
    rows, cols = h // 14, w // 14
    patches = image.reshape(3, rows, 14, cols, 14).transpose(1, 3, 0, 2, 4)
    bits = np.ascontiguousarray(patches, dtype="<f4").view("<u4")
    # Round to nearest, ties to even, before the patch projection.
    bf16 = ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16).astype("<u2")
    return {"rows": rows, "cols": cols, "patches": bf16.tobytes().hex()}

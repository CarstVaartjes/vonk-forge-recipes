# SPDX-License-Identifier: AGPL-3.0-only
"""Validate, pack, and cache inline images before passing them to Atlas."""

import base64
import contextlib
import hashlib
import io
import struct
import threading
from collections import OrderedDict
from pathlib import Path
from types import SimpleNamespace

from PIL import Image

MIMES = {"PNG": "image/png", "JPEG": "image/jpeg", "WEBP": "image/webp"}
MAX_IMAGES = 64
MAX_IMAGE_BYTES = 12 << 20
BUDGET = 64 << 20

_VALIDATED_LOCK = threading.Lock()
_VALIDATED: OrderedDict[bytes, int] = OrderedDict()
_VALIDATED_MAX = 512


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
    total = 0
    for path in paths:
        with Path(path).open("rb") as f:
            raw = f.read(MAX_IMAGE_BYTES + 1)
        if len(raw) > MAX_IMAGE_BYTES:
            raise ValueError(f"Image exceeds {MAX_IMAGE_BYTES >> 20} MiB")
        total += len(raw)
        if total > BUDGET:
            raise ValueError(f"Combined images exceed {BUDGET >> 20} MiB")
        url = f"data:{mime(raw)};base64," + base64.b64encode(raw).decode("ascii")
        chunks.append({"type": "image_url", "image_url": {"url": url}})
    return [*chunks, {"type": "text", "text": text}]


def validate_parts(role, content, enabled=True, *, count=0, total=0):
    if not isinstance(content, list) or not content:
        raise ValueError("Expected nonempty message parts")
    valid_headers = {f"data:{kind};base64" for kind in MIMES.values()}
    for part in content:
        if not isinstance(part, dict):
            raise TypeError("Invalid message part")
        if part.get("type") == "text" and isinstance(part.get("text"), str):
            continue
        value = part.get("image_url")
        if part.get("type") != "image_url" or not enabled or role != "user":
            raise ValueError("Unsupported message part")
        if not isinstance(value, dict) or not isinstance(value.get("url"), str):
            raise TypeError("Expected image_url.url")
        url = value["url"]
        header, _, payload = url.partition(",")
        count += 1
        if count > MAX_IMAGES or header not in valid_headers:
            raise ValueError(
                f"Send 1 to {MAX_IMAGES} inline PNG, JPEG or WebP images"
            )
        url_key = hashlib.sha256(url.encode("utf-8", errors="surrogatepass")).digest()
        with _VALIDATED_LOCK:
            cached_len = _VALIDATED.get(url_key)
            if cached_len is not None:
                _VALIDATED.move_to_end(url_key)
        if cached_len is not None:
            total += cached_len
            if total > BUDGET:
                raise ValueError(
                    f"Invalid image type or combined size exceeds {BUDGET >> 20} MiB"
                )
            continue
        raw = base64.b64decode(payload, validate=True)
        if len(raw) > MAX_IMAGE_BYTES:
            raise ValueError(f"Image exceeds {MAX_IMAGE_BYTES >> 20} MiB")
        total += len(raw)
        if total > BUDGET or header != f"data:{mime(raw)};base64":
            raise ValueError(
                f"Invalid image type or combined size exceeds {BUDGET >> 20} MiB"
            )
        with _VALIDATED_LOCK:
            _VALIDATED[url_key] = len(raw)
            _VALIDATED.move_to_end(url_key)
            while len(_VALIDATED) > _VALIDATED_MAX:
                _VALIDATED.popitem(last=False)
    return count, total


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
        if not isinstance(content, list) or not content:
            raise ValueError("Only user messages support content parts")
        count, total = validate_parts(
            m["role"], content, enabled, count=count, total=total
        )
    return count


def _pack_bf16(image):
    import numpy as np

    c, h, w = image.shape
    if c != 3 or h % 28 or w % 28 or not 28 <= min(h, w) <= max(h, w) <= 1540:
        raise ValueError("Unsupported patch grid")
    rows, cols = h // 14, w // 14
    patches = image.reshape(3, rows, 14, cols, 14).transpose(1, 3, 0, 2, 4)
    bits = np.ascontiguousarray(patches, dtype="<f4").view("<u4")
    # Round to nearest, ties to even, before the patch projection.
    bf16 = ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16).astype("<u2")
    return rows, cols, bf16.tobytes()


def pack(image):
    rows, cols, raw = _pack_bf16(image)
    return {"rows": rows, "cols": cols, "patches": raw.hex()}


def pack_b64(image):
    rows, cols, raw = _pack_bf16(image)
    digest = hashlib.sha256(struct.pack("<QQ", rows, cols) + raw).hexdigest()
    return {
        "rows": rows,
        "cols": cols,
        "hash": digest,
        "patches_b64": base64.b64encode(raw).decode("ascii"),
    }


class ImageEncoderCache:
    """Thread-safe LRU cache wrapping mistral_common's ImageEncoder.

    Avoids repeated PIL decode, OpenCV cubic resize, float32->BF16 packing,
    and base64 serialization when multi-turn histories re-send prior images.
    """

    def __init__(self, inner, *, max_entries=256, max_bytes=512 << 20):
        import numpy as np

        self._inner = inner
        self._max_entries = max_entries
        self._max_bytes = max_bytes
        self._lock = threading.Lock()
        self._entries: OrderedDict[bytes, tuple[tuple[int, ...], dict, int]] = OrderedDict()
        self._used = 0
        self._tls = threading.local()
        self._dummy = np.zeros((1,), dtype=np.uint8)
        try:
            from mistral_common.tokens.tokenizers.image import ImageEncoding

            self._encoding_cls = ImageEncoding
        except ImportError:
            self._encoding_cls = SimpleNamespace

    def __getattr__(self, name):
        return getattr(self._inner, name)

    @contextlib.contextmanager
    def capture(self):
        prev = getattr(self._tls, "items", None)
        items = []
        self._tls.items = items
        try:
            yield items
        finally:
            self._tls.items = prev

    def __call__(self, content):
        url = content.get_url() if hasattr(content, "get_url") else None
        key = (
            hashlib.sha256(url.encode("utf-8", errors="surrogatepass")).digest()
            if isinstance(url, str) and url.startswith("data:")
            else None
        )
        if key is not None:
            with self._lock:
                hit = self._entries.get(key)
                if hit is not None:
                    self._entries.move_to_end(key)
            if hit is not None:
                tokens, packed, _ = hit
                items = getattr(self._tls, "items", None)
                if items is not None:
                    items.append(packed)
                return self._encoding_cls(tokens=list(tokens), image=self._dummy)

        enc = self._inner(content)
        packed = pack_b64(enc.image)
        if key is not None:
            size = len(packed["patches_b64"])
            if size <= self._max_bytes:
                entry = (tuple(enc.tokens), packed, size)
                with self._lock:
                    old = self._entries.pop(key, None)
                    if old is not None:
                        self._used -= old[2]
                    while self._entries and (
                        len(self._entries) >= self._max_entries
                        or self._used + size > self._max_bytes
                    ):
                        _, victim = self._entries.popitem(last=False)
                        self._used -= victim[2]
                    self._entries[key] = entry
                    self._used += size
        items = getattr(self._tls, "items", None)
        if items is not None:
            items.append(packed)
            return self._encoding_cls(tokens=list(enc.tokens), image=self._dummy)
        return enc


def install_encoder_cache(tok):
    """Wrap tok.instruct_tokenizer.image_encoder with an LRU cache if present."""
    inst = getattr(tok, "instruct_tokenizer", None)
    enc = getattr(inst, "image_encoder", None)
    if enc is None:
        return None
    if isinstance(enc, ImageEncoderCache):
        return enc
    cached = ImageEncoderCache(enc)
    inst.image_encoder = cached
    return cached

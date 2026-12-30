"""An adapter image that pins sentencepiece must not pin protobuf < 3.20.

``sentencepiece`` ships ``sentencepiece_model_pb2.py``, which imports
``google.protobuf.internal.builder`` at module load time when ``transformers``
loads a slow SentencePiece tokenizer. ``builder`` was added in protobuf 3.20.0;
older pins (such as 3.19.6, pulled in transitively by
``descript-audiotools==0.7.2``'s ``protobuf<3.20`` constraint) fail at runtime
with ``ImportError: cannot import name 'builder' from 'google.protobuf.internal'``,
which crashed the ThinkSound job on Spark hardware.

Images pin ``sentencepiece`` and ``protobuf`` in lock and requirements files
and in Dockerfile ``pip``/``uv`` lines, so all of those build inputs are
scanned. Comment lines are ignored so explanatory notes referencing an older
version do not trigger false positives.
"""

from __future__ import annotations

import re
from pathlib import Path

from repo_root import ROOT

ADAPTERS = ROOT / "adapters"
SENTENCEPIECE_PIN = re.compile(r"\bsentencepiece\s*==")
PROTOBUF_PIN = re.compile(r"\bprotobuf\s*==\s*(\d+)\.(\d+)")
MIN_PROTOBUF = (3, 20)

EXEMPT = {
    "video/mova-pytorch": (
        "Both recipes using this adapter already passed hardware qualification "
        "on GB10 (qualification/evidence/vonk-forge/mova-360p-diffusers-single.json "
        "and qualification/evidence/vonk-forge/mova-720p-diffusers-single.json, "
        "2026-11-27); do not change a proven image pre-emptively."
    ),
}


def _build_inputs(adapter: Path) -> list[Path]:
    return [
        path
        for path in adapter.rglob("*")
        if path.is_file()
        and (
            path.name.startswith("Dockerfile")
            or path.suffix in {".in", ".txt", ".lock", ".sh"}
        )
    ]


def _uncommented(text: str) -> str:
    return "\n".join(
        line.split("#", 1)[0]
        for line in text.splitlines()
        if not line.lstrip().startswith("#")
    )


def _sentencepiece_adapters() -> dict[str, bool]:
    """Adapters pinning sentencepiece, mapped to whether they also pin protobuf < 3.20."""
    found: dict[str, bool] = {}
    for adapter in sorted(path for path in ADAPTERS.glob("*/*") if path.is_dir()):
        texts = [
            _uncommented(path.read_text(errors="replace"))
            for path in _build_inputs(adapter)
        ]
        if any(SENTENCEPIECE_PIN.search(text) for text in texts):
            name = adapter.relative_to(ADAPTERS).as_posix()
            found[name] = any(
                (int(major), int(minor)) < MIN_PROTOBUF
                for text in texts
                for major, minor in PROTOBUF_PIN.findall(text)
            )
    return found


def test_sentencepiece_images_do_not_pin_protobuf_below_3_20() -> None:
    adapters = _sentencepiece_adapters()
    # The scan sees real sentencepiece pins, not an empty tree.
    assert adapters
    offenders = sorted(
        name for name, old in adapters.items() if old and name not in EXEMPT
    )
    assert not offenders, (
        "sentencepiece's sentencepiece_model_pb2.py requires "
        "google.protobuf.internal.builder (protobuf >= 3.20.0); upgrade protobuf "
        f"in these adapter images or exempt proven ones with evidence: {offenders}"
    )


def test_every_exemption_is_still_needed() -> None:
    adapters = _sentencepiece_adapters()
    stale = sorted(name for name in EXEMPT if adapters.get(name) is not True)
    assert not stale, f"these exemptions no longer apply; remove them: {stale}"

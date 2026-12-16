"""A failed catalog build fails once and is not retried."""

from __future__ import annotations

import generated_catalog
import pytest


def test_a_failed_build_is_remembered_and_not_retried(monkeypatch) -> None:
    calls: list[object] = []

    def failing_build(directory) -> None:
        calls.append(directory)
        raise TimeoutError("build timed out")

    monkeypatch.setattr(generated_catalog, "build_generated", failing_build)
    monkeypatch.setattr(generated_catalog, "_failures", [])
    monkeypatch.delenv(generated_catalog.SHARED_ENV, raising=False)
    generated_catalog.generated_root.cache_clear()
    try:
        with pytest.raises(TimeoutError):
            generated_catalog.generated_root()
        with pytest.raises(TimeoutError):
            generated_catalog.generated_root()
        assert len(calls) == 1
    finally:
        generated_catalog.generated_root.cache_clear()

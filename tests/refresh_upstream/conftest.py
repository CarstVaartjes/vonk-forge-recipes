"""Refresh assessment fixtures use minimal documents; the carry has its own test."""

from __future__ import annotations

from unittest.mock import patch

import pytest


@pytest.fixture(autouse=True)
def no_carry_for_minimal_documents():
    """The carried-peak step needs a full recipe; its behaviour is tested with one."""
    with patch(
        "recipe_tooling.refresh_upstream.evidence.carry_role_peaks", return_value=False
    ):
        yield

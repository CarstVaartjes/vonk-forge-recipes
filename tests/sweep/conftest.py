"""Shared harness of the sweep tests: bounded fake scenarios.

The swallowed-pass-error check (``fail_on_swallowed_pass_error``) lives in ``tests/conftest.py``
because tests outside this folder drive a ``Sweep`` too.
"""

from __future__ import annotations

import pytest
from sweep_fakes import FakeClock


@pytest.fixture(autouse=True)
def bounded_clock(request, monkeypatch):
    """A recovery regression cannot spin a fake scenario forever: 1000 sleeps end it."""
    if request.node.get_closest_marker("unbounded_clock"):
        return
    original = FakeClock.sleep

    def sleep(clock, seconds):
        assert clock.sleeps < 1000, (
            "fake scenario exceeded its bounded observation steps"
        )
        original(clock, seconds)

    monkeypatch.setattr(FakeClock, "sleep", sleep)

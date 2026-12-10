"""The probe's one wall-clock deadline: every request's timeout is what is left of it."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field

from vonk_forge_contracts import QuickProbeGap

from .client import ProbeGapError

#: The whole probe of one recipe, from its first request (owner 2026-12-10: 2-3 minutes).
PROBE_SECONDS = 180.0
# Less than this left: a request could not answer in time, so it is not sent.
MINIMUM_REQUEST_SECONDS = 2.0


@dataclass
class Budget:
    """When the probe must end, on an injected clock; ``stop`` ends it early."""

    clock: Callable[[], float]
    deadline: float
    stop: threading.Event | None = None
    sleep: Callable[[float], None] = field(default=time.sleep)

    def left(self) -> float:
        return self.deadline - self.clock()

    def timeout(self, cap: float) -> float:
        """A request's timeout; raises the gap when the probe may not send one now."""
        if self.stop is not None and self.stop.is_set():
            raise ProbeGapError(QuickProbeGap.ENDED, "the lane ended")
        left = self.left()
        if left < MINIMUM_REQUEST_SECONDS:
            raise ProbeGapError(QuickProbeGap.BUDGET, "the probe's time ran out")
        return min(cap, left)

    def gap(self, error: ProbeGapError) -> QuickProbeGap:
        """A request that timed out on the probe's own deadline ran out of budget."""
        if (
            error.gap is QuickProbeGap.NO_ANSWER
            and self.left() < MINIMUM_REQUEST_SECONDS
        ):
            return QuickProbeGap.BUDGET
        return error.gap

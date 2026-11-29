"""A soak: a serving run's steady host-memory peak over hours, from the fleet document.

A smoke measures one sample minutes after the load. A cache the engine fills lazily (a
prefix store allocated demand-zero, a host prompt cache) grows long after that, and the
steady peak admission reads (``measured_memory`` in the catalog) would understate it.

:class:`SoakSamples` folds repeated ``vonkctl fleet`` documents, read through
:func:`memory.observe` (the agent's host telemetry; no other collector), into the largest
use per Spark per window. It is a value, so the sweep keeps it in its durable state and a
restarted sweep carries on sampling the same run. Only a sample with the run alone on
its Spark and still serving there counts. Its :meth:`SoakSamples.observed` is
``observe()``'s shape at each Spark's largest use, so ``memory.measurement`` turns it into
the same evidence rows a smoke writes (keyed content, role), and the evidence merge keeps
the larger. Measuring never costs a verdict: a soak row carries rows, never a record.
"""

from __future__ import annotations

import math
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict

from . import memory

# One window's largest use is one point of the curve; a soak of hours has a few dozen.
WINDOW_SECONDS = 600.0
# The final quarter may rise this much above the rest and still count as settled.
SETTLE_TOLERANCE_BYTES = 1 << 30
# Fewer windows than this cannot tell a plateau from a slow rise.
MINIMUM_WINDOWS = 4


class SoakOutcome(StrEnum):
    """What the curve says about the steady peak; never a verdict on the recipe."""

    SETTLED = "settled"  # the final quarter stayed within tolerance of the rest
    GROWING = "growing"  # still rising at the end: the peak is a lower bound
    TOO_SHORT = "too-short"  # fewer than MINIMUM_WINDOWS windows sampled
    UNMEASURED = "unmeasured"  # no sample had the run alone and serving


class SoakSamples(BaseModel):
    """Per Spark, the largest use (total less available, OS included) of each window."""

    model_config = ConfigDict(frozen=True)

    started_at: float
    alias: str
    node_ids: tuple[str, ...]
    declared_bytes: int
    load_peak_bytes: int | None = None
    minimum_swap_bytes: int = 0
    windows: dict[str, dict[int, int]] = {}

    def add(self, at: float, document: Any) -> SoakSamples:
        """These samples with one more fleet document, read at ``at``.

        ``at`` and ``started_at`` are the sweep clock's wall time (``Clock.now``, epoch
        seconds), so samples kept in state stay on one time base across a restart.
        """
        observed = memory.observe(
            document,
            self.node_ids,
            self.alias,
            self.declared_bytes,
            self.load_peak_bytes,
            self.minimum_swap_bytes,
        )
        if observed is None or at < self.started_at:
            return self
        window = int((at - self.started_at) // WINDOW_SECONDS)
        windows = {node: dict(per) for node, per in self.windows.items()}
        for node in observed["nodes"]:
            if node["alone"] and node["serving"]:
                per = windows.setdefault(node["node_id"], {})
                per[window] = max(per.get(window, 0), node["used_bytes"])
        return self.model_copy(update={"windows": windows})

    def growth(self) -> dict[str, int]:
        """Per Spark, how far its final quarter rose above the windows before it."""
        risen: dict[str, int] = {}
        for node, per in self.windows.items():
            first, last = min(per), max(per)
            tail = math.ceil((last - first + 1) / 4)
            before = [used for window, used in per.items() if window <= last - tail]
            after = [used for window, used in per.items() if window > last - tail]
            if before and after:
                risen[node] = max(0, max(after) - max(before))
        return risen

    def outcome(self) -> SoakOutcome:
        if not self.windows:
            return SoakOutcome.UNMEASURED
        spans = [max(per) - min(per) + 1 for per in self.windows.values()]
        risen = self.growth()
        if min(spans) < MINIMUM_WINDOWS or set(risen) != set(self.windows):
            return SoakOutcome.TOO_SHORT
        if any(rise > SETTLE_TOLERANCE_BYTES for rise in risen.values()):
            return SoakOutcome.GROWING
        return SoakOutcome.SETTLED

    def observed(self) -> dict[str, Any] | None:
        """``memory.observe``'s shape at each Spark's largest use; ``None`` if none counted.

        The input of ``memory.measurement`` (the evidence rows) and ``memory.notes``.
        """
        if not self.windows:
            return None
        return {
            "declared_bytes": self.declared_bytes,
            "load_peak_bytes": self.load_peak_bytes,
            "minimum_swap_bytes": self.minimum_swap_bytes,
            "nodes": [
                {
                    "node_id": node,
                    "used_bytes": max(per.values()),
                    "alone": True,
                    "serving": True,
                }
                for node, per in sorted(self.windows.items())
            ],
        }


def notes(samples: SoakSamples) -> list[dict[str, Any]]:
    """The soak's quality notes: the envelope note at its peak, and a rise at its end."""
    risen = samples.growth() if samples.outcome() == SoakOutcome.GROWING else {}
    return memory.notes(samples.observed()) + [
        {
            "case": "memory-growth",
            "expected": f"the final quarter within {SETTLE_TOLERANCE_BYTES} bytes "
            "of the soak before it",
            "got": f"{rise} bytes more in the final quarter on {node}",
            "ok": False,
        }
        for node, rise in sorted(risen.items())
        if rise > SETTLE_TOLERANCE_BYTES
    ]

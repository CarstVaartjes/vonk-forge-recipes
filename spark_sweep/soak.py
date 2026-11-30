"""A soak: a serving run's steady host-memory peak over hours, from the fleet document.

A smoke measures one sample minutes after the load. A cache the engine fills lazily (a
prefix store allocated demand-zero, a host prompt cache) grows long after that, and the
steady peak admission reads (``measured_memory`` in the catalog) would understate it.

:class:`SoakSamples` folds the samples :func:`memory.observe` reads from each tick's
``vonkctl fleet`` document (the agent's host telemetry; no other collector) into the
largest use per Spark per window. It is a value: the sweep keeps it in the lane's durable
state (:class:`SoakHold`), so a restarted sweep carries on sampling the same run. Only a
sample with the run alone on its Spark and still serving there counts. Its
:meth:`SoakSamples.observed` is ``observe()``'s node record at each Spark's largest use,
so ``memory.measurement`` turns it into the same evidence rows a smoke writes (keyed
content, role), and the evidence merge keeps the larger. Measuring never costs a verdict:
a soak row carries rows, never a record.

Memory an engine gives back under pressure (gr8's ``spare_ram`` prompt cache) is not
steady use. The host reading (total less ``MemAvailable``) cannot tell it apart from the
rest, so a recipe that declares such a cache (:func:`reclaimable_cache`) is soaked for the
curve and the host memory guard only: its soak row carries no measured rows.
"""

from __future__ import annotations

import math
import re
from enum import StrEnum
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict

from vonk_forge_contracts import RecipeDefinition

from . import memory

# One window's largest use is one point of the curve; a soak of hours has a few dozen.
WINDOW_SECONDS = 600.0
# The final quarter may rise this much above the rest and still count as settled.
SETTLE_TOLERANCE_BYTES = 1 << 30
# Fewer sampled windows than this cannot tell a plateau from a slow rise.
MINIMUM_WINDOWS = 4
# The run gone from its Sparks this long ends the soak (a blip in the fleet does not).
RUN_LEFT_SECONDS = 120.0
# The owner's bounds for one soak (2026-11-30): at least 2 h, at most 8 h.
MINIMUM_SOAK_SECONDS = 2 * 3600.0
MAXIMUM_SOAK_SECONDS = 8 * 3600.0
# A cache in a gr8 KV store config that lives in RAM the box is not using.
_SPARE_RAM = re.compile(r"^[^#\n]*\bkind:\s*spare_ram\b", re.MULTILINE)


class SoakOutcome(StrEnum):
    """What the curve says about the steady peak; never a verdict on the recipe."""

    SETTLED = "settled"  # the final quarter stayed within tolerance of the rest
    GROWING = "growing"  # still rising at the end: the peak is a lower bound
    TOO_SHORT = "too-short"  # fewer than MINIMUM_WINDOWS windows sampled
    UNMEASURED = "unmeasured"  # no sample had the run alone and serving


class SoakEnd(StrEnum):
    """Why a soak ended. Every end writes the soak row; none writes a verdict."""

    SETTLED = "settled"  # settled after the minimum duration
    MAXIMUM = "maximum"  # the maximum duration passed
    RUN_LEFT = "run-left"  # the run is no longer on its Sparks (a guard kill, a crash)
    PREEMPTED = "preempted"  # an owner load, a stop or an interrupt ended the lane
    WINDOW_CLOSED = "window-closed"  # a sweep without the owner's soak window found it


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
    # Per Spark, ``observe()``'s node record (swap included) at its largest use.
    peaks: dict[str, dict[str, Any]] = {}

    def add(self, at: float, observed: dict[str, Any] | None) -> SoakSamples:
        """These samples with one more :func:`memory.observe` reading, taken at ``at``.

        ``at`` and ``started_at`` are the sweep clock's wall time (``Clock.now``, epoch
        seconds), so samples kept in state stay on one time base across a restart.
        """
        if observed is None or at < self.started_at:
            return self
        window = int((at - self.started_at) // WINDOW_SECONDS)
        windows = {node: dict(per) for node, per in self.windows.items()}
        peaks = dict(self.peaks)
        for node in observed["nodes"]:
            if not (node["alone"] and node["serving"]):
                continue
            name, used = node["node_id"], node["used_bytes"]
            per = windows.setdefault(name, {})
            per[window] = max(per.get(window, 0), used)
            if used >= peaks.get(name, {}).get("used_bytes", -1):
                peaks[name] = dict(node)
        return self.model_copy(update={"windows": windows, "peaks": peaks})

    def growth(self) -> dict[str, int]:
        """Per Spark, how far its final quarter of sampled windows rose above the rest."""
        risen: dict[str, int] = {}
        for node, per in self.windows.items():
            used = [per[window] for window in sorted(per)]
            tail = math.ceil(len(used) / 4)
            before, after = used[:-tail], used[-tail:]
            if before:
                risen[node] = max(0, max(after) - max(before))
        return risen

    def outcome(self) -> SoakOutcome:
        if not self.windows:
            return SoakOutcome.UNMEASURED
        if min(len(per) for per in self.windows.values()) < MINIMUM_WINDOWS:
            return SoakOutcome.TOO_SHORT
        if any(rise > SETTLE_TOLERANCE_BYTES for rise in self.growth().values()):
            return SoakOutcome.GROWING
        return SoakOutcome.SETTLED

    def observed(self) -> dict[str, Any] | None:
        """``memory.observe``'s shape at each Spark's largest use; ``None`` if none counted.

        The input of ``memory.measurement`` (the evidence rows) and ``memory.notes``.
        """
        if not self.peaks:
            return None
        return {
            "declared_bytes": self.declared_bytes,
            "load_peak_bytes": self.load_peak_bytes,
            "minimum_swap_bytes": self.minimum_swap_bytes,
            "nodes": [self.peaks[node] for node in sorted(self.peaks)],
        }


class SoakHold(BaseModel):
    """A soaking lane's durable state, kept in its slot (``slot["soak"]``)."""

    samples: SoakSamples
    minimum_seconds: float
    maximum_seconds: float
    # The run's assignment as the Controller placed it (roles, option choices): the
    # evidence rows are keyed by role, and a restarted sweep no longer has the document.
    application: dict[str, Any] | None = None
    # The synthetic load: where it goes, how many at once, the next request of the plan.
    api_base: str | None = None
    concurrency: int = 1
    next_request: int = 0
    requests_ok: int = 0
    requests_failed: int = 0
    # Since when the fleet no longer lists the run on its Sparks.
    absent_since: float | None = None

    def end(self, now: float) -> SoakEnd | None:
        """The soak's own end: settled after the minimum, the maximum, or the run gone."""
        if (
            self.absent_since is not None
            and now - self.absent_since >= RUN_LEFT_SECONDS
        ):
            return SoakEnd.RUN_LEFT
        elapsed = now - self.samples.started_at
        if elapsed >= self.maximum_seconds:
            return SoakEnd.MAXIMUM
        if (
            elapsed >= self.minimum_seconds
            and self.samples.outcome() == SoakOutcome.SETTLED
        ):
            return SoakEnd.SETTLED
        return None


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


def reclaimable_cache(definition: RecipeDefinition, root: Path) -> bool:
    """The recipe's engine keeps a cache in RAM it gives back under pressure.

    gr8 declares one in its KV store config (``kind: spare_ram``), shipped in the recipe's
    build context. That memory is not steady use (owner 2026-11-30, as Engram tables are
    not), yet the host reading counts it: such a soak measures nothing it may publish.
    A build context this source cannot read is unknown and counts as such a cache, so
    an unknown never publishes.
    """
    context = root / definition.execution.build.context.path
    try:
        if not context.is_dir():
            return True
        return any(
            _SPARE_RAM.search(path.read_text(encoding="utf-8"))
            for path in sorted(context.glob("*.yaml"))
        )
    except (OSError, UnicodeDecodeError):
        return True

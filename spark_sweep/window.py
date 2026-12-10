"""An owner-started window: the sweep holds a passed recipe's lane for a soak or fault trials.

Only the owner starts one (``tools/sweep-recipes soak`` / ``fault`` / ``probe``; owner
2026-11-30),
never a schedule. The window names its recipes exactly. Each runs once in the window
whatever its status, passes its smoke as any try does, and its lane is then held
(``SweepSlotPhase.SOAKING`` / ``FAULTING``) until the hold ends on its own. The sweep then
has nothing left to do and loads the owner's profile 1 again as it ends.

The window's progress lives in the state (``state.data["window"]``): which recipes have
started their try and which have finished their hold, so a restarted window carries on
where it was. A sweep started without the window never continues one.
"""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from .fault import DEFAULT_FAULT_SECONDS, FaultKind
from .soak import MAXIMUM_SOAK_SECONDS, MINIMUM_SOAK_SECONDS
from .sweep_contract import SweepSlotPhase

#: The owner's profile a window gives the Sparks back to.
RESTORE_PROFILE = 1


class WindowKind(StrEnum):
    SOAK = "soak"
    FAULT = "fault"
    # The quick probe backfill: load each recipe and probe it, with no verdict at all
    # (``sweep_probe``): its smoke, a failed load or a wait never changes its status.
    PROBE = "probe"


@dataclass(frozen=True)
class Window:
    kind: WindowKind
    recipes: frozenset[str]  # exact recipe keys
    soak_minimum_seconds: float = MINIMUM_SOAK_SECONDS
    soak_maximum_seconds: float = MAXIMUM_SOAK_SECONDS
    faults: tuple[FaultKind, ...] = (FaultKind.PARTITION, FaultKind.PAUSE)
    fault_seconds: int = DEFAULT_FAULT_SECONDS


def progress(data: dict[str, Any], window: Window | None) -> dict[str, Any] | None:
    """The window's saved progress, begun afresh for a new window; None without one.

    The same window (kind and recipes) carries on only while one of its recipes still
    has a lane that has not finished: a restart mid-load, mid-smoke or mid-hold. Any
    other start begins afresh, so the owner's same command after a failed try, or a
    hold that never began, runs its recipes again. A sweep without a window drops it.
    """
    if window is None:
        data.pop("window", None)
        return None
    saved = data.get("window")
    recipes = sorted(window.recipes)
    live = any(
        isinstance(slot, dict) and slot.get("phase") != SweepSlotPhase.FINISHED
        for key, slot in data.get("slots", {}).items()
        if key in window.recipes
    )
    if (
        not live
        or not isinstance(saved, dict)
        or saved.get("kind") != window.kind
        or saved.get("recipes") != recipes
    ):
        saved = {
            "kind": window.kind.value,
            "recipes": recipes,
            "started": [],
            "held": [],
        }
        data["window"] = saved
    return saved


def due(saved: dict[str, Any] | None, key: str) -> bool:
    """The window still owes this recipe a try (it runs whatever its status)."""
    return saved is not None and key in saved["recipes"] and key not in saved["started"]


def holds(saved: dict[str, Any] | None, key: str) -> bool:
    """A pass of this recipe is held for the window (its hold has not run yet)."""
    return saved is not None and key in saved["recipes"] and key not in saved["held"]


def mark(saved: dict[str, Any] | None, field: str, key: str) -> None:
    if saved is not None and key in saved["recipes"] and key not in saved[field]:
        saved[field].append(key)


def exact(
    names: Collection[str], keys: Collection[str]
) -> tuple[frozenset[str], list[str]]:
    """The recipe keys ``names`` name exactly (key or slug), and the names that name none."""
    by_name = {name: key for key in keys for name in (key, key.partition("/")[2])}
    return (
        frozenset(by_name[name] for name in names if name in by_name),
        sorted(name for name in names if name not in by_name),
    )

"""How the sweep stops: one mode, its edges and the one function that moves it.

Three different stops, each with its own effect on the Controller's work:

- ``DETACH`` (SIGTERM: a restart, a redeploy, a reboot): save and exit. The loads and
  runs keep going and the next process adopts them (``Sweep.adopt_in_flight``).
- ``CANCEL`` (SIGINT, Ctrl-C): cancel the lanes' loads, requeue the recipes and restore
  the owner profile.
- ``DRAIN`` (a ``pause`` file in the state directory): lanes in flight finish to their
  verdict, nothing new starts, then the owner profile is restored and the run ends.
- ``REFETCH`` (``--exit-when-source-behind``: the library serves recipes this source does
  not author or authors differently, or a smoke fails on cases from a source older than the library commit the
  recipe was served at): a detach that exits 75, so the supervisor fetches the newer source and the
  next process adopts the work. A drain has no such edge: it finishes and leaves.

The pause file is the durable input and is read on every tick, so removing it resumes
the sweep and a mode never has to be saved.
"""

from __future__ import annotations

from enum import StrEnum
from pathlib import Path

PAUSE_FILE = "pause"
DETACH_EXIT = 143  # 128 + SIGTERM
SOURCE_BEHIND_EXIT = 75  # EX_TEMPFAIL: fetch the newer source, then start again


class Detach(KeyboardInterrupt):
    """SIGTERM: unwinds like Ctrl-C, but leaves the Controller's work running."""


class StopMode(StrEnum):
    RUN = "run"
    DRAIN = "drain"
    DETACH = "detach"
    REFETCH = "refetch"
    CANCEL = "cancel"


class StopEvent(StrEnum):
    PAUSE_FILE = "pause-file"
    PAUSE_REMOVED = "pause-removed"
    SIGTERM = "sigterm"
    SIGINT = "sigint"
    SOURCE_BEHIND = "source-behind"


#: The edges. ``DETACH``, ``REFETCH`` and ``CANCEL`` end the run, so nothing leaves them.
STOP_EDGES: dict[StopMode, dict[StopEvent, StopMode]] = {
    StopMode.RUN: {
        StopEvent.PAUSE_FILE: StopMode.DRAIN,
        StopEvent.SIGTERM: StopMode.DETACH,
        StopEvent.SIGINT: StopMode.CANCEL,
        StopEvent.SOURCE_BEHIND: StopMode.REFETCH,
    },
    StopMode.DRAIN: {
        StopEvent.PAUSE_REMOVED: StopMode.RUN,
        StopEvent.SIGTERM: StopMode.DETACH,
        StopEvent.SIGINT: StopMode.CANCEL,
    },
    StopMode.DETACH: {},
    StopMode.REFETCH: {},
    StopMode.CANCEL: {},
}

#: The stops that leave the Controller's work running for the next process to adopt,
#: and the exit code of each.
LEAVE_EXITS: dict[StopMode, int] = {
    StopMode.DETACH: DETACH_EXIT,
    StopMode.REFETCH: SOURCE_BEHIND_EXIT,
}
LEAVES_WORK_RUNNING = frozenset(LEAVE_EXITS)


def stop_after(mode: StopMode, event: StopEvent) -> StopMode:
    """The one transition: an event with no edge from the mode leaves it as it is."""
    return STOP_EDGES[mode].get(event, mode)


def pause_event(state_dir: Path) -> StopEvent:
    return (
        StopEvent.PAUSE_FILE
        if (state_dir / PAUSE_FILE).exists()
        else StopEvent.PAUSE_REMOVED
    )

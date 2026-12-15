"""The owner's ``recheck.txt``: recipes to run once on the deployed release."""

from __future__ import annotations

import sys
from collections.abc import Collection, Iterable
from pathlib import Path

RECHECK_FILE = "recheck.txt"


def read_rechecks(
    state_dir: Path, known: Collection[str]
) -> tuple[frozenset[str], tuple[str, ...]]:
    """The names in ``recheck.txt`` (one per line) that name a recipe, and what to log.

    Read fresh each call. An unknown name or an unreadable file is a note, never a
    refusal: unattended, refusing would stop every cycle.
    """
    try:
        names = (state_dir / RECHECK_FILE).read_text(encoding="utf-8").split()
    except FileNotFoundError:
        return frozenset(), ()
    except (OSError, ValueError) as error:
        note = f"{RECHECK_FILE} unreadable ({type(error).__name__}): no rechecks"
        return frozenset(), (note,)
    unknown = sorted({name for name in names if name not in known})
    notes = (
        (f"{RECHECK_FILE} names no recipe: {', '.join(unknown)}",) if unknown else ()
    )
    return frozenset(name for name in names if name in known), notes


def say(notes: Iterable[str]) -> None:
    """Log the notes on stderr, so ``plan --json`` keeps a clean stdout."""
    for note in notes:
        print(f"sweep: {note}", file=sys.stderr, flush=True)


def recipe_names(keys: Iterable[str]) -> set[str]:
    """Every key and slug a recheck may name."""
    return {name for key in keys for name in (key, key.partition("/")[2])}

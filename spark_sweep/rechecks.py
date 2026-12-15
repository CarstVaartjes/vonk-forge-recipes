"""The owner's ``recheck.txt``: recipes to run once on the deployed release."""

from __future__ import annotations

from collections.abc import Collection, Iterable
from pathlib import Path

RECHECK_FILE = "recheck.txt"


def read_rechecks(state_dir: Path, known: Collection[str]) -> frozenset[str]:
    """The names in ``recheck.txt`` (one per line) that name a recipe, read fresh each call.

    An unknown name is logged and left out: unattended, refusing it would stop every cycle.
    """
    try:
        names = (state_dir / RECHECK_FILE).read_text(encoding="utf-8").split()
    except FileNotFoundError:
        return frozenset()
    except OSError as error:
        _say(f"{RECHECK_FILE} unreadable ({type(error).__name__}): no rechecks")
        return frozenset()
    unknown = sorted({name for name in names if name not in known})
    if unknown:
        _say(f"{RECHECK_FILE} names no recipe: {', '.join(unknown)}")
    return frozenset(name for name in names if name in known)


def recipe_names(keys: Iterable[str]) -> set[str]:
    """Every key and slug a recheck may name."""
    return {name for key in keys for name in (key, key.partition("/")[2])}


def _say(text: str) -> None:
    print(f"sweep: {text}", flush=True)

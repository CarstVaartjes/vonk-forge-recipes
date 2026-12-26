"""What a creator repository's licence file says, read by a script and never shown.

Some creators' licences exclude Claude. Only a Gemini agent opens those repositories, so
an issue or pull request about one holds our own facts, no upstream text, and carries
``EXCLUDES_CLAUDE_LABEL``. A licence informs: it never blocks a recipe or a refresh.
"""

from __future__ import annotations

import base64
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

EXCLUDES_CLAUDE_LABEL = "licence:excludes-claude"
EXCLUDES_CLAUDE_COLOR = "5319e7"
EXCLUDES_CLAUDE_DESCRIPTION = "Only the Gemini agent opens this creator's repository"


def excludes_claude(text: str) -> bool:
    """Whether a licence text names Claude or Anthropic: no standard licence does."""
    lowered = text.lower()
    return "claude" in lowered or "anthropic" in lowered


def label_on_create(*, excludes_claude: bool | None) -> tuple[str, ...]:
    """The extra ``gh ... create`` flags of an issue or pull request."""
    return ("--label", EXCLUDES_CLAUDE_LABEL) if excludes_claude else ()


def label_change(*, excludes_claude: bool | None) -> tuple[str, ...]:
    """The extra ``gh ... edit`` flags of an open one; none when no licence was read."""
    if excludes_claude is None:
        return ()
    return (
        "--add-label" if excludes_claude else "--remove-label",
        EXCLUDES_CLAUDE_LABEL,
    )


@dataclass(frozen=True, slots=True)
class CreatorLicence:
    """A repository's licence file; ``name`` is GitHub's SPDX id for it (``NOASSERTION``
    for a text it does not know)."""

    name: str
    blob: str
    excludes_claude: bool

    def __str__(self) -> str:
        return "excludes Claude" if self.excludes_claude else self.name


NO_LICENCE = CreatorLicence("no licence file", "", excludes_claude=False)


def read(
    get: Callable[[str], Any], repo: str, commit: str | None = None
) -> CreatorLicence:
    """The licence file of ``repo`` at ``commit``, or at its default branch's head.

    ``get`` reads a GitHub API path and answers ``None`` for a 404.
    """
    at = "" if commit is None else f"?ref={commit}"
    document = get(f"repos/{repo}/license{at}")
    if document is None:
        return NO_LICENCE
    text = base64.b64decode(document["content"]).decode("utf-8", errors="replace")
    return CreatorLicence(
        (document.get("license") or {}).get("spdx_id") or "NOASSERTION",
        document["sha"],
        excludes_claude(text),
    )

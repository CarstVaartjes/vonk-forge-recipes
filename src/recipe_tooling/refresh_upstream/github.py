"""The gh and git edge."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from recipe_tooling import creator_licence
from recipe_tooling.refresh_upstream import apply as refresh_apply
from recipe_tooling.refresh_upstream import model as refresh_model

# ---------------------------------------------------------------------------
# GitHub plumbing
# ---------------------------------------------------------------------------


def gh(*arguments: str, check: bool = True) -> str:
    result = refresh_apply.run(["gh", *arguments], cwd=refresh_model.ROOT, check=check)
    return result.stdout


def gh_json(*arguments: str) -> Any:
    output = gh(*arguments)
    return json.loads(output) if output.strip() else []


def ensure_labels() -> None:
    for name, color, description in (
        (
            refresh_model.LABEL_MECHANICAL,
            "0e8a16",
            "Automatic upstream refresh that needed no judgement",
        ),
        (
            refresh_model.LABEL_NEEDS_REVIEW,
            "d93f0b",
            "Upstream moved and a script could not vouch for it",
        ),
        (
            refresh_model.MEMORY_ESTIMATE_ISSUE.label,
            "fbca04",
            "Declared memory disagrees with the estimate; the try decides",
        ),
        (
            refresh_model.NIGHTLY_CHECKS_ISSUE.label,
            "b60205",
            "A whole-repository check fails on main (nightly-checks.yml)",
        ),
        (
            refresh_model.PUBLISHED_IMAGES_ISSUE.label,
            "b60205",
            "A published image has shared libraries its user cannot read (published-images-check.yml)",
        ),
        (
            creator_licence.EXCLUDES_CLAUDE_LABEL,
            creator_licence.EXCLUDES_CLAUDE_COLOR,
            creator_licence.EXCLUDES_CLAUDE_DESCRIPTION,
        ),
    ):
        gh(
            "label",
            "create",
            name,
            "--color",
            color,
            "--description",
            description,
            "--force",
            check=False,
        )


def git(*arguments: str, cwd: Path, check: bool = True) -> str:
    return refresh_apply.run(["git", *arguments], cwd=cwd, check=check).stdout.strip()

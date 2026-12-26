"""Render the sweep status page (``status.html``) from the live status and catalog.

The page is one self-contained file: ``status_page.html`` carries a ``/*DATA*/null``
placeholder that this module replaces with the rows the page draws. Row facts come from
the sweep's own recipe listing; the status view supplies the qualification. It names
Sparks and recipes only; it carries no credentials and is to be served on the tailnet alone.
"""

from __future__ import annotations

import json
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from vonk_forge_contracts import QualificationStatus

from .catalog import Recipe

TEMPLATE = Path(__file__).with_name("status_page.html")
PLACEHOLDER = "/*DATA*/null"
BAD = (QualificationStatus.FAILED_RECIPE, QualificationStatus.BLOCKED_PLATFORM)
# What the page groups and colours each status as.
GROUPS = {
    QualificationStatus.TESTING: "Testing now",
    QualificationStatus.FAILED_RECIPE: "Failed",
    QualificationStatus.RECHECK: "Re-check",
    QualificationStatus.FIX_TO_VERIFY: "Re-check",
    QualificationStatus.BLOCKED_PLATFORM: "Blocked",
    QualificationStatus.UNTESTED: "Untested",
    QualificationStatus.NOT_YET_VERIFIED: "Untested",
    QualificationStatus.WORKING: "Working",
    QualificationStatus.CANNOT_TEST: "Can't test here",
}


def _row(recipe: Recipe, view: Mapping[str, Any]) -> dict[str, Any]:
    status = view.get("status", "")
    last = view.get("last_failure") if status in BAD else view.get("last_pass")
    last = last or view.get("last_failure") or {}
    return {
        "slug": recipe.slug,
        "title": recipe.title or recipe.slug,
        "creator": recipe.creator,
        "kind": "job" if recipe.is_job else "",
        "models": [digest[:16] for digest in recipe.model_digests],
        "engine": recipe.engine,
        "sparks": recipe.node_count,
        "status": status,
        "cause": None
        if status == QualificationStatus.WORKING
        else (last.get("cause_summary") or view.get("reason")),
        "blame": last.get("blame"),
        "tested_at": last.get("tested_at"),
    }


def render_status_page(
    status: Mapping[str, Any],
    recipes: Mapping[str, Recipe],
    *,
    now: float | None = None,
) -> str:
    lanes = {
        name: [
            {
                "recipe": job.get("recipe", "").split("/", 1)[-1],
                "phase": job.get("phase"),
                "elapsed_s": job.get("elapsed_s"),
                "limit_s": job.get("limit_s"),
            }
            for job in jobs
        ]
        for name, jobs in (status.get("lanes") or {}).items()
    }
    qualification = status.get("qualification") or {}
    downloads = status.get("downloads") or {}
    data = {
        "updated_at": status.get("updated_at"),
        "built_at": time.time() if now is None else now,
        "release": (status.get("release") or "")[:9],
        "mode": status.get("mode"),
        "paused": status.get("paused"),
        "lanes": lanes,
        "queue": [
            q.get("recipe", "").split("/", 1)[-1] for q in status.get("queue") or []
        ],
        "downloads": {
            "rate_bps": downloads.get("rate_bps"),
            "remaining_bytes": downloads.get("remaining_unique_bytes"),
            "in_flight": [
                d.get("recipe", "").split("/", 1)[-1]
                for d in downloads.get("in_flight") or []
            ],
        },
        "eta_s": (status.get("eta") or {}).get("overall_s"),
        "alerts": status.get("alerts") or [],
        "groups": GROUPS,
        "rows": [
            _row(recipe, qualification.get(key) or {})
            for key, recipe in sorted(recipes.items())
        ],
    }
    blob = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
    return TEMPLATE.read_text(encoding="utf-8").replace(PLACEHOLDER, blob)

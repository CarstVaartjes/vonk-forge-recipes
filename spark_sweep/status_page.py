"""Render the sweep status page (``status.html``) from the live status mapping.

The page is one self-contained file: ``status_page.html`` carries a ``/*DATA*/null``
placeholder that this module replaces with the rows the page draws. It names Sparks
and recipes only; it carries no credentials and is served on the tailnet alone.
"""

from __future__ import annotations

import json
import re
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from vonk_forge_contracts import QualificationStatus

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = Path(__file__).with_name("status_page.html")
PLACEHOLDER = "/*DATA*/null"
ENGINES = (
    "tensorfold",
    "sglang",
    "vllm",
    "trtllm",
    "llamacpp",
    "comfyui",
    "diffusers",
    "pytorch",
    "ds4",
    "mlx",
)
TOPOLOGY = {"single": 1, "dual": 2, "triple": 3, "four": 4}
BAD = (
    QualificationStatus.FAILED_RECIPE.value,
    QualificationStatus.BLOCKED_PLATFORM.value,
)


def _json(path: Path) -> Mapping[str, Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _creator(doc: Mapping[str, Any]) -> str:
    ref = (doc.get("provenance") or {}).get("source_reference") or ""
    match = re.match(r"https://(?:github\.com|huggingface\.co)/([^/]+)/", ref)
    return match.group(1) if match else ""


def _engine(slug: str) -> str:
    parts = slug.split("-")
    return next((name for name in ENGINES if name in parts), "")


def _row(
    key: str, view: Mapping[str, Any], testing: set[str], root: Path
) -> dict[str, Any]:
    slug = key.split("/", 1)[-1]
    doc = _json(root / "recipes" / f"{slug}.json")
    status = view.get("status", "")
    last = view.get("last_failure") if status in BAD else view.get("last_pass")
    last = last or view.get("last_failure") or {}
    shas = [
        ((m.get("model") or {}).get("content_sha256") or "")[:16]
        for m in doc.get("models") or []
    ]
    return {
        "slug": slug,
        "title": _json(root / "display" / "recipes" / f"{slug}.json").get("title")
        or slug,
        "creator": _creator(doc),
        "kind": (doc.get("settings") or {}).get("kind") or "",
        "models": [sha for sha in shas if sha],
        "engine": _engine(slug),
        "sparks": view.get("required_sparks") or TOPOLOGY.get(slug.rsplit("-", 1)[-1]),
        "status": QualificationStatus.TESTING.value if key in testing else status,
        "cause": None
        if status == QualificationStatus.WORKING.value
        else (last.get("cause_summary") or view.get("reason")),
        "blame": last.get("blame"),
        "tested_at": last.get("tested_at"),
    }


def render_status_page(
    status: Mapping[str, Any], *, root: Path = ROOT, now: float | None = None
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
    testing = {
        job.get("recipe", "")
        for jobs in (status.get("lanes") or {}).values()
        for job in jobs
    }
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
        "rows": [
            _row(key, view, testing, root)
            for key, view in sorted((status.get("qualification") or {}).items())
        ],
    }
    blob = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
    return TEMPLATE.read_text(encoding="utf-8").replace(PLACEHOLDER, blob)

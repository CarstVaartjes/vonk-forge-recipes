"""Which recipes the quick probe backfill loads when the owner names none.

A recipe whose current content passed on hardware (its newest record of that content is
a pass) and has no probe at the current suite, that serves (not a job) and publishes the
API facts the probe plans from. Read from the repository evidence at start, so a probe
the window adds is not asked again by the same command run anew.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

from recipe_tooling.qualification import documents
from recipe_tooling.qualification.evidence_store import read_evidence
from vonk_forge_contracts import CURRENT_QUICK_PROBE_SUITE, QualificationOutcome

from ..catalog import never_measured


def unprobed(source: Mapping[str, str], root: Path) -> frozenset[str]:
    """The authored recipes (key to content digest) the backfill should probe."""
    keys: set[str] = set()
    for key, digest in source.items():
        slug = key.partition("/")[2]
        if not (root / "api" / "recipes" / f"{slug}.json").is_file():
            continue
        try:
            evidence = read_evidence(root, key)
            if never_measured(documents.recipe(slug, root)):
                continue
        except (OSError, ValueError):
            continue  # unreadable: not judged here
        records = [r for r in evidence.records if r.identity.content_sha256 == digest]
        if not records:
            continue
        newest = max(records, key=lambda r: (r.tested_at, r.model_dump_json()))
        probed = any(
            row.key == (digest, CURRENT_QUICK_PROBE_SUITE.value)
            for row in evidence.quick_probe
        )
        if newest.outcome == QualificationOutcome.PASSED and not probed:
            keys.add(key)
    return frozenset(keys)

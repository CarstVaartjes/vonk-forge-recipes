"""Report where declared memory disagrees with the estimate (advisory), and fail on a lowered measured peak.

The recipes are estimates until the hardware try measures them. Findings go to
stdout; ``--report FILE`` writes only the estimates that cannot be computed
(missing sourced inputs) as an issue body. Disagreements are advisories, not issues.

One check fails (exit 1): a touched recipe (``--base``) whose role peak is below the measured
peak of the content it replaces (``carried_peaks``), unless its own content has a
passed measured row for that role. The message says the value to raise to.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path

from recipe_tooling.added_lines import change_range
from recipe_tooling.catalog_index import current_source_bundles
from recipe_tooling.paths import REPO_ROOT
from recipe_tooling.qualification.evidence_store import read_evidence
from recipe_tooling.qualification.memory_need.args import memory_variants
from recipe_tooling.qualification.memory_need.evidence import (
    hardware_proven,
    load_inputs,
    lowered_peaks,
    unchanged_recipe,
)
from recipe_tooling.qualification.memory_need.need import per_rank_need
from recipe_tooling.qualification.memory_need.records import EstimateFindingKind
from recipe_tooling.qualification.memory_need.warnings import (
    memory_estimate_findings,
    memory_notes,
)
from recipe_tooling.qualification.recipe_source import (
    models_by_slug,
    read_recipe_document,
)
from vonk_forge_contracts import (
    ModelDefinition,
    QualificationOutcome,
    RecipeDefinition,
    document_sha256,
)

ROOT = REPO_ROOT


def touched_recipes(root: Path, base: str) -> list[Path]:
    """Recipe files added or modified since the merge base, including untracked."""

    def git(*args: str) -> list[str]:
        return subprocess.run(
            ["git", "-C", str(root), *args, "--", "recipes/*.json"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.splitlines()

    names = git("diff", "--name-only", "--diff-filter=AMR", *change_range(base))
    names += git("ls-files", "--others", "--exclude-standard")
    return sorted({root / name for name in names})


def report_markdown(unavailable: list[str]) -> str:
    """The issue body: only estimates that cannot be computed, which need sourced data."""
    if not unavailable:
        return ""
    return (
        "These memory estimates cannot be computed. Add the missing sourced "
        "inputs (for example to qualification/memory-inputs.json).\n\n"
        + "\n".join(f"- {item}" for item in unavailable)
        + "\n"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recipes", nargs="*", help="recipe slugs; default: catalog")
    parser.add_argument(
        "--base",
        help="check only recipes touched since the merge base with this revision",
    )
    parser.add_argument(
        "--calibrate", action="store_true", help="audit hardware passes"
    )
    parser.add_argument(
        "--report",
        type=Path,
        help="write the estimates that cannot be computed as a markdown issue body to this file",
    )
    args = parser.parse_args(argv)
    models: dict[str, ModelDefinition] = {}
    by_slug = models_by_slug(ROOT / "models")
    for path in sorted((ROOT / "models").glob("*.json")):
        document = json.loads(path.read_text())
        models[document_sha256(document)] = ModelDefinition.model_validate(document)
    inputs = load_inputs()
    flagged = proven_count = applicable = 0
    mismatches: list[str] = []
    unavailable: list[str] = []
    failures: list[str] = []
    paths = (
        touched_recipes(ROOT, args.base)
        if args.base
        else [ROOT / "recipes" / f"{slug}.json" for slug in args.recipes]
        if args.recipes
        else sorted((ROOT / "recipes").glob("*.json"))
    )
    for path in paths:
        document = read_recipe_document(path, by_slug.get)
        recipe = RecipeDefinition.model_validate(document)
        key = f"{recipe.identity.publisher}/{recipe.identity.slug}"
        digest = document_sha256(document)
        if args.calibrate:
            evidence = read_evidence(ROOT, key)
            if not any(
                r.outcome == QualificationOutcome.PASSED for r in evidence.records
            ):
                continue
            proven_count += 1
            if recipe.runtime.engine not in {"vllm", "sglang"}:
                print(f"{key}: engine outside estimator scope")
                continue
            applicable += 1
            # No evidence-based exemption here: run every applicable variant.
            needs = [per_rank_need(v, models, inputs) for v in memory_variants(recipe)]
            if any(not n.fits for n in needs):
                flagged += 1
            print(
                f"{key}: maximum loading floor {max(n.peak_bytes for n in needs)} bytes/rank"
            )
            continue
        evidence = read_evidence(ROOT, key)
        source_bundles = current_source_bundles(ROOT, recipe, digest, evidence)
        lowered = lowered_peaks(recipe, digest, evidence, source_bundles)
        if args.base:
            failures += lowered
        else:  # the whole catalog is advisory, always: untouched content is no change
            mismatches += lowered
            for item in lowered:
                print(f"WARNING {item}")
        found = memory_estimate_findings(
            recipe,
            models,
            inputs,
            document_digest=digest,
            touched=bool(args.base),
            source_bundles=source_bundles,
        )
        mismatches += [finding.text for finding in found]
        unavailable += [
            finding.text
            for finding in found
            if finding.kind is EstimateFindingKind.UNAVAILABLE
        ]
        for finding in found:
            print(f"WARNING {finding.text}")
        if recipe.runtime.engine in {"vllm", "sglang"}:
            unchanged = unchanged_recipe(recipe, digest, inputs)
            proven = hardware_proven(recipe, digest, evidence, source_bundles)
            print(f"{key}: hardware-proven={proven}; unchanged={unchanged}")
        else:
            print(f"{key}: engine outside estimator scope")
        for note in memory_notes(recipe, models, inputs):
            print(note)
    if args.calibrate:
        print(
            f"Calibration: {proven_count} hardware-pass recipes; {applicable} applicable; {proven_count - applicable} other engines; {flagged} falsely flagged"
        )
    mismatches = list(dict.fromkeys(mismatches))
    unavailable = list(dict.fromkeys(unavailable))
    if mismatches:
        print(f"{len(mismatches)} memory estimate mismatch(es); none fails this check")
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary and mismatches:
        with Path(summary).open("a", encoding="utf-8") as stream:
            stream.write(
                "Memory estimates (advisory; none fails a check):\n\n"
                + "\n".join(f"- {item}" for item in mismatches)
                + "\n"
            )
    if args.report:
        args.report.write_text(report_markdown(unavailable), encoding="utf-8")
    for failure in failures:
        print(f"FAIL {failure}")
    return 1 if failures else 0

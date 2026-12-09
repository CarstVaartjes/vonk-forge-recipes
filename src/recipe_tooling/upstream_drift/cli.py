"""Compare immutable catalog source pins with explicitly selected upstream channels."""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from recipe_tooling.paths import REPO_ROOT
from recipe_tooling.upstream_drift.embedded import embedded_inventory
from recipe_tooling.upstream_drift.heads import (
    embedded_repositories,
    observe_embedded_heads,
)
from recipe_tooling.upstream_drift.inventory import discover_watches, load_manifest
from recipe_tooling.upstream_drift.issues import file_issues, render_table
from recipe_tooling.upstream_drift.kit_moves import scan_kit_moves
from recipe_tooling.upstream_drift.model import (
    DEFAULT_MANIFEST,
    CreatorSignals,
    DriftInputError,
    SignalError,
)
from recipe_tooling.upstream_drift.observe import ProviderClient, observe, report
from recipe_tooling.upstream_drift.signals import scan_creator_signals
from recipe_tooling.upstream_http import ledger_report

ROOT = REPO_ROOT


def _arguments(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--format", choices=("table", "json"), default="table")
    parser.add_argument(
        "--output", type=Path, help="also write the complete JSON report"
    )
    parser.add_argument(
        "--fail-on-drift",
        action="store_true",
        help="exit 2 when any watched source has advanced",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        help="keep provider answers here between runs (commit-addressed ones forever)",
    )
    parser.add_argument(
        "--file-issues",
        type=Path,
        metavar="REPORT",
        help="file one issue per creator finding of a saved report, then exit",
    )
    return parser.parse_args(argv)


CACHE_FILE = "provider-cache.json"


def _read_cache(directory: Path | None) -> dict[str, dict[str, Any]] | None:
    """The audit's provider cache (commit-addressed answers, ETags); None keeps none."""
    if directory is None:
        return None
    try:
        found = json.loads((directory / CACHE_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return found if isinstance(found, dict) else {}


def _write_cache(directory: Path | None, client: ProviderClient) -> None:
    if directory is None:
        return
    directory.mkdir(parents=True, exist_ok=True)
    (directory / CACHE_FILE).write_text(
        json.dumps(client.client.kept_cache(complete=True)), encoding="utf-8"
    )


def write_ledger(summary_path: str | None) -> None:
    """Every provider open of this audit, to the step summary; warnings as annotations.

    Standard output is the report, so the annotations go to standard error (the runner
    reads workflow commands from both).
    """
    lines, warnings = ledger_report()
    for warning in warnings:  # a workflow annotation; the audit still reports
        print(f"::warning::{warning}", file=sys.stderr)
    if summary_path:
        with Path(summary_path).open("a", encoding="utf-8") as handle:
            handle.write(
                "\n".join(
                    [
                        "## Upstream requests (every open, by origin and answer)",
                        "",
                        *lines,
                    ]
                )
                + "\n\n"
            )


def main(argv: list[str] | None = None) -> int:
    arguments = _arguments(argv)
    if arguments.file_issues:
        document = json.loads(arguments.file_issues.read_text(encoding="utf-8"))
        signals = CreatorSignals.model_validate(document["creator_signals"])
        # Refused writes are warnings, not a failed run: this job is report-only.
        file_issues(signals)
        return 0
    root = arguments.root.resolve()
    manifest = (
        arguments.manifest or root / DEFAULT_MANIFEST.relative_to(ROOT)
    ).resolve()
    try:
        defaults, overrides = load_manifest(manifest)
        watches = discover_watches(root, defaults, overrides)
    except (DriftInputError, OSError, json.JSONDecodeError) as error:
        print(f"upstream drift input error: {error}", file=sys.stderr)
        write_ledger(os.environ.get("GITHUB_STEP_SUMMARY"))
        return 1
    cache = _read_cache(arguments.cache_dir)
    client = ProviderClient(
        github_token=os.environ.get("GITHUB_TOKEN"),
        huggingface_token=os.environ.get("HF_TOKEN"),
        cache=cache,
    )
    try:
        embedded = embedded_inventory(root, watches)
    except (DriftInputError, OSError, json.JSONDecodeError) as error:
        print(f"embedded source inventory error: {error}", file=sys.stderr)
        write_ledger(os.environ.get("GITHUB_STEP_SUMMARY"))
        return 1
    # One GraphQL batch per many repositories: every watched and embedded GitHub
    # repository is asked before the watches are observed.
    client.facts.prefetch(
        {w.repository for w in watches if w.provider == "github"}
        | embedded_repositories(embedded)
    )
    observations = [observe(watch, client) for watch in watches]
    checked_at = datetime.now(UTC).isoformat().replace("+00:00", "Z")
    observe_embedded_heads(embedded, client.facts.get)
    # After the pin observations, not beside them: both share one rate-limited
    # GITHUB_TOKEN (P21), so the creator pool must not starve the pin checks.
    # Any failure here is a signal_error; it never costs the drift report.
    try:
        signals = scan_creator_signals(root, watches, client, datetime.now(UTC))
    except (OSError, ValueError, RuntimeError, TypeError, KeyError) as error:
        signals = CreatorSignals(
            signal_errors=[
                SignalError(subject="creator-signals", detail=str(error)[:256])
            ]
        )
    try:
        moves = scan_kit_moves(root, observations, watches, client)
    except (OSError, ValueError, RuntimeError, TypeError, KeyError) as error:
        moves = CreatorSignals(
            signal_errors=[SignalError(subject="kit-moves", detail=str(error)[:256])]
        )
    signals = CreatorSignals(
        findings=signals.findings + moves.findings,
        signal_errors=signals.signal_errors + moves.signal_errors,
    )
    document = report(observations, checked_at, embedded, signals)
    rendered_json = json.dumps(document, indent=2, sort_keys=True) + "\n"
    if arguments.output:
        arguments.output.write_text(rendered_json, encoding="utf-8")
    print(
        rendered_json if arguments.format == "json" else render_table(observations),
        end="",
    )
    write_ledger(os.environ.get("GITHUB_STEP_SUMMARY"))
    _write_cache(arguments.cache_dir, client)
    if any(observation.status in {"missing", "error"} for observation in observations):
        return 1
    if arguments.fail_on_drift and any(
        observation.status == "advanced" for observation in observations
    ):
        return 2
    return 0

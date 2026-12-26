"""Run every whole-repository check and report the ones that fail.

Pull requests run several guards only on the files a change touches (a recipe
nobody edits is not checked again), so breakage in untouched files, or a pin an
upstream moved away from, stays hidden. The nightly workflow
(``.github/workflows/nightly-checks.yml``) runs each check in ``whole_tree`` over
the whole library, writes the failing ones as an issue body, and
``tools/recipes-cli refresh-upstream --nightly-checks-issue`` keeps one issue current from it:
opened or refreshed while a check fails, closed when all pass.

Every ``check-*`` command of ``tools/recipes-cli`` is in ``whole_tree`` or ``NOT_NIGHTLY`` (with the reason),
so a new check is classified when it is added (``tests/tools/test_nightly_checks.py``).
The checks run in parallel; one failing never stops the others. This module runs
no git: each check reads the checkout as it is.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from recipe_tooling.paths import REPO_ROOT

ROOT = REPO_ROOT
EVIDENCE = "qualification/evidence"
# Lines of one check's output an issue shows; the run log keeps the rest.
SHOWN_LINES = 200
# One check that hangs (an upstream that answers slowly) must not take the others'
# results with it: it is stopped and reported as failed, well inside the job's limit.
CHECK_SECONDS = 20 * 60


def whole_tree(root: Path) -> dict[str, list[str]]:
    """Each whole-tree check, by name, with the arguments that make it judge the
    whole library."""

    evidence = sorted(
        path.relative_to(root).as_posix() for path in (root / EVIDENCE).rglob("*.json")
    )
    return {
        "check-recipe-api": ["tools/recipes-cli", "check-recipe-api"],
        "check-model-modalities": ["tools/recipes-cli", "check-model-modalities"],
        "check-recipe-model-references": [
            "tools/recipes-cli",
            "check-recipe-model-references",
        ],
        "check-model-families": ["tools/recipes-cli", "check-model-families"],
        "check-build-context-sources": [
            "tools/recipes-cli",
            "check-build-context-sources",
        ],
        "check-closed-sets": ["tools/recipes-cli", "check-closed-sets"],
        "check-base-image-holds": ["tools/recipes-cli", "check-base-image-holds"],
        "check-model-revision-holds": [
            "tools/recipes-cli",
            "check-model-revision-holds",
        ],
        "check-vendored-upstream": [
            "tools/recipes-cli",
            "check-vendored-upstream",
            "--base",
            "HEAD",
        ],
        "kit-pins check": ["tools/recipes-cli", "kit-pins", "check"],
        "check-estimate-gates": ["tools/recipes-cli", "check-estimate-gates", "--all"],
        "check-evidence-retention": [
            "tools/recipes-cli",
            "check-evidence-retention",
            *evidence,
        ],
        # Warnings only (the try decides); it fails only when it cannot run. Its
        # missing-input findings have their own issue (publish.yml).
        "check-recipe-memory-need": ["tools/recipes-cli", "check-recipe-memory-need"],
    }


# The checks the nightly run leaves out, and why.
NOT_NIGHTLY: Mapping[str, str] = {
    "check-added-file-size": "judges the files a change adds or changes",
    "check-display-about": "judges the files a change adds or changes",
    "check-recipe-source-reference": "judges changed recipes; the drift tests cover the whole catalog",
    "check-display-licences": "judges added lines only",
    "check-display-pins": "judges added lines only",
    "check-dockerfile-paths": "judges added lines only",
    "check-document-reads": "judges added lines only",
    "check-final-stage-ldd": "judges added lines only",
    "check-identity-compare": "judges added lines only",
    "check-job-scratch": "judges added lines only",
    "check-media-url-cap": "judges added lines only",
    "check-model-construction-device": "judges added lines only",
    "check-nccl-ib-hca": "judges added lines only",
    "check-nccl-selector-copy": "judges added lines only",
    "check-ngc-shell-entrypoint": "judges added lines only",
    "check-pickle-loads": "judges added lines only",
    "check-serial-reads": "judges added lines only",
    "check-source-build": "judges changed Dockerfiles only",
    "check-test-git": "judges added lines only",
    "check-trap-kill-variable": "judges added lines only",
    "check-wire-only": "judges added lines only",
    "check-writable-state-env": "judges added lines only",
    "check-recipe-topology": "compares a recipe with its base revision",
    "check-concurrency-binding": "judges a change against its base",
    "check-model-revision-env": "judges a change against its base",
    "check-upstream-licences": "informative: a missing entry fails only for an added adapter",
    "check-changed-recipes": "judges changed recipes; CI judges the whole library",
    "check-image-provenance": "a claim heals when the recipe's image next moves",
    "check-image-smoke-case": "judges a change against its base; a refresh of an existing recipe passes",
    "check-platform-contracts": "whole library on every validation, per channel bundle",
    "check-published-images": "judges one release's plan and index",
    "check-upstream-drift": "its own scheduled workflow and issues",
}


@dataclass(frozen=True)
class CheckResult:
    name: str
    returncode: int
    output: str


def run_check(
    name: str, argv: list[str], root: Path, seconds: float = CHECK_SECONDS
) -> CheckResult:
    """Run one check with this interpreter; its exit code is the verdict."""

    try:
        completed = subprocess.run(
            [sys.executable, *argv],
            cwd=root,
            capture_output=True,
            text=True,
            check=False,
            timeout=seconds,
        )
    except subprocess.TimeoutExpired as expired:
        output = expired.output or ""
        text = output if isinstance(output, str) else output.decode(errors="replace")
        return CheckResult(name, 124, f"{text}\nstopped after {seconds:g} s")
    return CheckResult(name, completed.returncode, completed.stdout + completed.stderr)


def run_checks(
    checks: Mapping[str, list[str]],
    root: Path,
    jobs: int = 4,
    seconds: float = CHECK_SECONDS,
) -> list[CheckResult]:
    """Every check, ``jobs`` at a time, in the order given."""

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        futures = [
            pool.submit(run_check, name, argv, root, seconds)
            for name, argv in checks.items()
        ]
        return [future.result() for future in futures]


def issue_body(results: list[CheckResult], run_url: str = "") -> str:
    """The failing checks as markdown, or ``""`` when every check passed."""

    failed = [r for r in results if r.returncode != 0]
    if not failed:
        return ""
    intro = (
        "The nightly whole-repository checks fail. Fix the files they name "
        "(the authoring guide's guard repair map says how); this issue closes "
        "on the first run where every check passes."
    )
    lines = [intro, ""]
    if run_url:
        lines += [f"Run: {run_url}", ""]
    for result in failed:
        output = result.output.rstrip().splitlines()
        shown = output[-SHOWN_LINES:]
        lines += [f"## `{result.name}` (exit {result.returncode})", "", "```text"]
        if len(output) > len(shown):
            lines.append(f"... {len(output) - len(shown)} earlier lines in the run log")
        lines += [*shown, "```", ""]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument(
        "--report", type=Path, required=True, help="write the issue body here"
    )
    parser.add_argument("--run-url", default="", help="shown in the issue body")
    parser.add_argument("--jobs", type=int, default=4)
    arguments = parser.parse_args(argv)
    root = arguments.root.resolve()
    results = run_checks(whole_tree(root), root, arguments.jobs)
    for result in results:
        verdict = (
            "ok" if result.returncode == 0 else f"FAILED (exit {result.returncode})"
        )
        print(f"::group::{result.name}: {verdict}")
        print(result.output.rstrip())
        print("::endgroup::")
    arguments.report.write_text(
        issue_body(results, arguments.run_url), encoding="utf-8"
    )
    failed = [r.name for r in results if r.returncode != 0]
    print(
        f"{len(results) - len(failed)} of {len(results)} whole-repository checks pass"
    )
    return 1 if failed else 0

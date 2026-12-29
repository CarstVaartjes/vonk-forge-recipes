"""``tools/recipes-cli``: the repository's tooling behind one entry point.

``recipes-cli <command> [args]`` runs one command; each takes the arguments its
former ``tools/<command>`` script took (``recipes-cli check-pickle-loads --diff -``).
``recipes-cli check`` runs every check of the validate.yml check phase in one
process, in that order, and reports each one's verdict; one failing check never
stops the others. A local run also judges the changed recipes with the catalog build
and the dev platform's validator, which CI runs over the whole library in other jobs.

``check`` is the edge for its inputs: git runs here, once. ``--base REV`` (default
``origin/main``) judges the change against REV: the added-lines diff and the
changed paths are taken once and handed to every check that judges only the
change, and the checks that compare with a base revision get REV. ``--cached``
judges the staged change (the pre-commit hook) with the checks that judge only
the change. ``--diff FILE`` and ``--paths-from FILE`` take those inputs as given.

A few launchers stay in ``tools/`` because their callers run them outside this
repository's locked environment (forge's recipe-tools bundle, the image
workflow, the sweep): see AGENTS.md#tooling-entry-points.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
import traceback
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from recipe_tooling import (
    added_lines,
    base_image_holds,
    catalog_hf_model,
    contract_examples,
    family_aware_coverage,
    model_revision_holds,
    nightly_checks,
    protocol_wheel,
    qualification_authority,
    upstream_licences,
    vendored_upstream,
)
from recipe_tooling.checks import (
    added_file_size,
    build_context_sources,
    changed_recipes,
    closed_sets,
    compact_recipe_files,
    concurrency_binding,
    display_about,
    display_licences,
    display_pins,
    dockerfile_paths,
    document_reads,
    estimate_gates,
    evidence_retention,
    final_stage_ldd,
    git_in_tests,
    identity_compare,
    image_provenance,
    image_smoke_case,
    job_scratch,
    media_url_cap,
    model_construction_device,
    model_families,
    model_modalities,
    model_revision_env,
    nccl_ib_hca,
    nccl_selector_copy,
    ngc_shell_entrypoint,
    pickle_loads,
    platform_contracts,
    published_images,
    recipe_api,
    recipe_memory_need,
    recipe_model_references,
    recipe_source_reference,
    recipe_topology,
    serial_reads,
    source_build,
    trap_kill_variable,
    wire_only,
    writable_state_env,
)
from recipe_tooling.kit_pins import cli as kit_pins_cli
from recipe_tooling.paths import REPO_ROOT
from recipe_tooling.refresh_upstream import cli as refresh_upstream_cli
from recipe_tooling.upstream_drift import cli as upstream_drift_cli

type Main = Callable[[list[str]], int | None]

#: Every command, by name. ``check-*`` are the repository's checks.
COMMANDS: dict[str, Main] = {
    "added-lines": added_lines.main,
    "build-family-aware-coverage": family_aware_coverage.main,
    "build-qualification-authority": qualification_authority.main,
    "catalog-hf-model": catalog_hf_model.main,
    "check-added-file-size": added_file_size.main,
    "check-base-image-holds": base_image_holds.main,
    "check-build-context-sources": build_context_sources.main,
    "check-changed-recipes": changed_recipes.main,
    "check-closed-sets": closed_sets.main,
    "check-concurrency-binding": concurrency_binding.main,
    "check-display-about": display_about.main,
    "check-display-licences": display_licences.main,
    "check-display-pins": display_pins.main,
    "check-dockerfile-paths": dockerfile_paths.main,
    "check-document-reads": document_reads.main,
    "check-estimate-gates": estimate_gates.main,
    "check-evidence-retention": evidence_retention.main,
    "check-final-stage-ldd": final_stage_ldd.main,
    "check-identity-compare": identity_compare.main,
    "check-image-provenance": image_provenance.main,
    "check-image-smoke-case": image_smoke_case.main,
    "check-job-scratch": job_scratch.main,
    "check-model-revision-env": model_revision_env.main,
    "check-media-url-cap": media_url_cap.main,
    "check-model-construction-device": model_construction_device.main,
    "check-model-families": model_families.main,
    "check-model-modalities": model_modalities.main,
    "check-model-revision-holds": model_revision_holds.main,
    "check-nccl-ib-hca": nccl_ib_hca.main,
    "check-nccl-selector-copy": nccl_selector_copy.main,
    "check-ngc-shell-entrypoint": ngc_shell_entrypoint.main,
    "check-pickle-loads": pickle_loads.main,
    "check-platform-contracts": platform_contracts.main,
    "check-published-images": published_images.main,
    "check-recipe-api": recipe_api.main,
    "check-recipe-memory-need": recipe_memory_need.main,
    "check-recipe-model-references": recipe_model_references.main,
    "check-recipe-source-reference": recipe_source_reference.main,
    "check-recipe-topology": recipe_topology.main,
    "check-serial-reads": serial_reads.main,
    "check-source-build": source_build.main,
    "check-test-git": git_in_tests.main,
    "check-trap-kill-variable": trap_kill_variable.main,
    "check-upstream-drift": upstream_drift_cli.main,
    "check-upstream-licences": upstream_licences.main,
    "check-vendored-upstream": vendored_upstream.main,
    "check-wire-only": wire_only.main,
    "check-writable-state-env": writable_state_env.main,
    "compact-recipe-files": compact_recipe_files.main,
    "generate-contract-examples": contract_examples.main,
    "kit-pins": kit_pins_cli.main,
    "materialize-protocol-wheel": protocol_wheel.main,
    "nightly-checks": nightly_checks.main,
    "refresh-upstream": refresh_upstream_cli.main,
}


class Scope(StrEnum):
    """What a phase check judges, from its arguments."""

    TREE = "tree"  # the checkout as it is
    BASE = "base"  # the checkout against a base revision (the check runs git)
    CHANGE = "change"  # only the change: its added lines or changed paths


@dataclass(frozen=True)
class PhaseCheck:
    """One step of the check phase: a command and its arguments, where ``{base}``,
    ``{diff}`` and ``{paths}`` are the phase's inputs."""

    command: str
    argv: tuple[str, ...] = ()
    #: Another CI job judges the whole library with the same code, so only a local run
    #: has this check. It is slow, so it runs in its own process beside the others.
    local: bool = False

    @property
    def scope(self) -> Scope:
        text = " ".join(self.argv)
        if "{base}" in text:
            return Scope.BASE
        if "{diff}" in text or "{paths}" in text:
            return Scope.CHANGE
        return Scope.TREE


#: The validate.yml check phase, in its order, and the check only a local run has.
PHASE: tuple[PhaseCheck, ...] = (
    PhaseCheck("check-recipe-topology", ("--base", "{base}")),
    PhaseCheck("check-recipe-memory-need", ("--base", "{base}")),
    PhaseCheck("check-recipe-api"),
    PhaseCheck("check-concurrency-binding", ("--base", "{base}")),
    PhaseCheck("check-model-revision-env", ("--base", "{base}")),
    PhaseCheck("check-recipe-model-references"),
    PhaseCheck("check-recipe-source-reference", ("--paths-from", "{paths}")),
    PhaseCheck("compact-recipe-files", ("--check",)),
    PhaseCheck("check-model-modalities"),
    PhaseCheck("check-model-families"),
    PhaseCheck("check-display-about", ("--paths-from", "{paths}")),
    PhaseCheck("check-build-context-sources"),
    PhaseCheck("check-vendored-upstream", ("--base", "{base}")),
    PhaseCheck("check-upstream-licences", ("--base", "{base}")),
    PhaseCheck("kit-pins", ("check",)),
    PhaseCheck("check-image-provenance", ("--base", "{base}")),
    PhaseCheck("check-added-file-size", ("--paths-from", "{paths}")),
    PhaseCheck("check-evidence-retention", ("--paths-from", "{paths}")),
    PhaseCheck("check-model-construction-device", ("--diff", "{diff}")),
    PhaseCheck("check-job-scratch", ("--diff", "{diff}")),
    PhaseCheck("check-writable-state-env", ("--diff", "{diff}")),
    PhaseCheck("check-document-reads", ("--diff", "{diff}")),
    PhaseCheck("check-final-stage-ldd", ("--diff", "{diff}")),
    PhaseCheck("check-dockerfile-paths", ("--diff", "{diff}")),
    PhaseCheck("check-test-git", ("--diff", "{diff}")),
    PhaseCheck("check-trap-kill-variable", ("--diff", "{diff}")),
    PhaseCheck("check-serial-reads", ("--diff", "{diff}")),
    PhaseCheck("check-pickle-loads", ("--diff", "{diff}")),
    PhaseCheck("check-nccl-ib-hca", ("--diff", "{diff}")),
    PhaseCheck("check-nccl-selector-copy", ("--diff", "{diff}")),
    PhaseCheck("check-ngc-shell-entrypoint", ("--diff", "{diff}")),
    PhaseCheck("check-media-url-cap", ("--diff", "{diff}")),
    PhaseCheck("check-source-build", ("--diff", "{diff}")),
    PhaseCheck("check-wire-only", ("--diff", "{diff}")),
    PhaseCheck("check-closed-sets"),
    PhaseCheck("check-identity-compare", ("--diff", "{diff}")),
    PhaseCheck("check-display-licences", ("--diff", "{diff}")),
    PhaseCheck("check-display-pins", ("--diff", "{diff}")),
    PhaseCheck("check-estimate-gates", ("--diff", "{diff}")),
    PhaseCheck("check-image-smoke-case", ("--base", "{base}")),
    PhaseCheck("check-changed-recipes", ("--base", "{base}"), local=True),
)


def exit_code(main: Main, argv: list[str]) -> int:
    """Run one command in this process and return the exit code a script would have.

    A ``SystemExit`` message goes to stderr with code 1, as the interpreter does; an
    unexpected exception prints its traceback and counts as failed (exit 1).
    """
    try:
        code = main(argv)
    except SystemExit as stop:
        code = stop.code
    except Exception:  # noqa: BLE001 - one broken check must not hide the others' verdicts
        traceback.print_exc()
        return 1
    if code is None:
        return 0
    if isinstance(code, int):
        return code
    print(code, file=sys.stderr)
    return 1


def _phase_arguments(argv: Sequence[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="recipes-cli check",
        description="Run the validate.yml check phase in one process.",
    )
    parser.add_argument(
        "names", nargs="*", help="only these phase checks (command names)"
    )
    change = parser.add_mutually_exclusive_group()
    change.add_argument(
        "--base", default="origin/main", help="judge the change against REV"
    )
    change.add_argument(
        "--cached",
        action="store_true",
        help="judge the staged change, with the checks that judge only the change",
    )
    parser.add_argument("--diff", help="the added-lines diff (a file); default: git")
    parser.add_argument(
        "--paths-from", help="the changed paths, one per line (a file); default: git"
    )
    parser.add_argument(
        "--fail-fast", action="store_true", help="stop after the first failing check"
    )
    return parser.parse_args(argv)


def selected(
    names: Sequence[str], *, cached: bool, actions: bool = False
) -> list[PhaseCheck]:
    eligible = [
        c
        for c in PHASE
        if (not cached or c.scope is Scope.CHANGE) and not (actions and c.local)
    ]
    # A named check that would not run is refused: it must never pass unrun.
    refused = sorted(set(names) - {c.command for c in eligible})
    if refused:
        scope = (
            "phase checks that judge the staged change" if cached else "phase checks"
        )
        raise SystemExit(f"recipes-cli check: not {scope}: {', '.join(refused)}")
    return [c for c in eligible if not names or c.command in names]


def run_phase(
    checks: Sequence[PhaseCheck],
    inputs: dict[str, str],
    *,
    actions: bool,
    fail_fast: bool = False,
) -> list[tuple[str, int]]:
    """Each check's command and exit code, run in order.

    Serially on purpose: the checks share this process's stdout and stderr, and each
    one's output must stay inside its own ``::group::``. A ``local`` check runs in its own
    process meanwhile and prints in its turn. ``fail_fast`` stops after the first that
    fails, so its output ends the run's.
    """
    beside = {
        check.command: subprocess.Popen(
            [
                sys.executable,
                str(REPO_ROOT / "tools" / "recipes-cli"),
                check.command,
                *(part.format(**inputs) for part in check.argv),
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        for check in checks
        if check.local
    }
    verdicts: list[tuple[str, int]] = []
    for check in checks:
        print(f"::group::{check.command}" if actions else f"== {check.command}")
        sys.stdout.flush()
        if check.local:
            process = beside[check.command]
            print(process.communicate()[0], end="")
            code = process.returncode
        else:
            argv = [part.format(**inputs) for part in check.argv]
            code = exit_code(COMMANDS[check.command], argv)
        sys.stdout.flush()
        sys.stderr.flush()
        if actions:
            print("::endgroup::")
        verdicts.append((check.command, code))
        if code != 0 and fail_fast:
            for process in beside.values():
                process.kill()
            break
    return verdicts


def phase(argv: Sequence[str]) -> int:
    arguments = _phase_arguments(argv)
    actions = os.environ.get("GITHUB_ACTIONS") == "true"
    checks = selected(arguments.names, cached=arguments.cached, actions=actions)
    base = None if arguments.cached else arguments.base
    with tempfile.TemporaryDirectory(prefix="recipes-cli-check-") as scratch:
        diff, paths = arguments.diff, arguments.paths_from
        if diff is None and any(c.scope is Scope.CHANGE for c in checks):
            diff = str(Path(scratch) / "added.diff")
            Path(diff).write_text(
                added_lines.git_diff(REPO_ROOT, base), encoding="utf-8"
            )
        if paths is None and any(c.scope is Scope.CHANGE for c in checks):
            paths = str(Path(scratch) / "changed.txt")
            Path(paths).write_text(
                added_lines.changed_paths(REPO_ROOT, base), encoding="utf-8"
            )
        inputs = {"base": base or "", "diff": diff or "", "paths": paths or ""}
        verdicts = run_phase(
            checks, inputs, actions=actions, fail_fast=arguments.fail_fast
        )
    failed = [f"{name} (exit {code})" for name, code in verdicts if code != 0]
    print(
        f"recipes-cli check: {len(verdicts) - len(failed)} of {len(verdicts)} pass"
        + (f"; failed: {', '.join(failed)}" if failed else "")
    )
    return 1 if failed else 0


def usage() -> str:
    names = "\n".join(f"  {name}" for name in ["check", *sorted(COMMANDS)])
    return f"usage: recipes-cli <command> [args]\n\ncommands:\n{names}\n"


def main(argv: Sequence[str] | None = None) -> int:
    arguments = list(sys.argv[1:] if argv is None else argv)
    if not arguments or arguments[0] in {"-h", "--help"}:
        sys.stdout.write(usage())
        return 0 if arguments else 2
    command, rest = arguments[0], arguments[1:]
    if command != "check" and command not in COMMANDS:
        sys.stderr.write(f"recipes-cli: unknown command {command!r}\n\n{usage()}")
        return 2
    try:
        code = phase(rest) if command == "check" else COMMANDS[command](rest)
    except added_lines.ChangeError as error:
        raise SystemExit(f"recipes-cli {command}: {error}") from error
    return 0 if code is None else code

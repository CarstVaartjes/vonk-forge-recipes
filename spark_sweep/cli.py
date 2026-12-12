"""Command line: ``plan``, ``run``, ``soak``, ``fault``, ``status``, ``report``, ``publish-evidence``, ``file-issues``."""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import replace
from pathlib import Path

from recipe_tooling.qualification.memory_need.constants import SPARK_MEMORY_BYTES
from recipe_tooling.qualification.own_pulls import REPOSITORY
from recipe_tooling.qualification.sweep_settings import SETTINGS

from . import policy
from .catalog import fetch_fleet, fetch_models, fetch_recipes
from .definitions import Definitions
from .evidence_publisher import sync
from .fault import DEFAULT_FAULT_SECONDS, MAXIMUM_FAULT_SECONDS, FaultKind
from .issues import file_issues
from .job_media import ffprobe
from .plan import make_plan, render_plan, retesting
from .prefetch import PrefetchConfig
from .report import build_report, render_report, saved_qualification
from .run import Sweep
from .smoke import HttpConfig
from .soak import MAXIMUM_SOAK_SECONDS, MINIMUM_SOAK_SECONDS
from .source_serving import authored_contents, describe, unserved
from .state import ResultsLog, State, StateLock, StateLocked
from .stop import DETACH_EXIT, SOURCE_BEHIND_EXIT, Detach
from .sweep_contract import SweepEvidenceExit
from .sweep_support import DEFAULT_BOOST, Clock, SweepConfig, selects
from .vonkctl import OWNER_PROFILES, Vonkctl, VonkctlError
from .window import RESTORE_PROFILE, Window, WindowKind, exact

# The results log is read by `vonk-fleet-qualify-campaign status` for this authority; the
# catalog build derives the same authority from the same file (policy/sweep.json).
AUTHORITY_ID = SETTINGS.authority_id
SOURCE_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_STATE_DIR = Path.home() / ".vonk-sweep"
# A fault trial observes the run every few seconds: its exit is timed against 30 s.
FAULT_POLL_SECONDS = 5.0
REPO = REPOSITORY


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="sweep-recipes", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    def common(sub: argparse.ArgumentParser) -> None:
        sub.add_argument("--state-dir", type=Path, default=DEFAULT_STATE_DIR)
        sub.add_argument("--vonkctl", default="vonkctl", help="the vonkctl executable")
        sub.add_argument(
            "--spark",
            action="append",
            default=[],
            help="Spark name or id (default: every online Spark)",
        )
        sub.add_argument(
            "--only",
            action="append",
            default=[],
            help="only recipes whose selector contains this",
        )
        sub.add_argument(
            "--boost",
            action="append",
            default=None,
            help=f"prioritise recipes matching this word (default: {', '.join(DEFAULT_BOOST)})",
        )
        sub.add_argument(
            "--seed-list",
            type=Path,
            help="JSON list of recipe slugs to test first (already prefetched)",
        )
        sub.add_argument(
            "--recheck",
            action="append",
            default=[],
            metavar="SLUG",
            help="run this recipe once on the deployed Controller release, whatever its "
            "status (repeatable; exact slug or key)",
        )
        sub.add_argument(
            "--recent-days",
            type=float,
            default=3.0,
            help="boost recipes whose newest revision is this recent",
        )
        sub.add_argument("--authority-id", default=AUTHORITY_ID)

    plan = commands.add_parser(
        "plan", help="read-only: unique bytes, download time and order"
    )
    common(plan)
    plan.add_argument(
        "--rate-mb-s",
        type=float,
        default=0.0,
        help="measured download rate for the ETA",
    )
    plan.add_argument("--json", action="store_true")

    run = commands.add_parser(
        "run", help="run the sweep on the real fleet (stops what runs on the Sparks)"
    )
    common(run)
    run.add_argument(
        "--yes",
        action="store_true",
        help="confirm that the sweep may stop whatever the Sparks run",
    )
    run_arguments(run)
    run.add_argument(
        "--exit-when-source-behind",
        action="store_true",
        help="exit 75, leaving the work running for the next process, when the library "
        "serves recipes this source does not author (once per library commit); needs "
        "--source-commit",
    )
    run.add_argument(
        "--source-commit",
        default="",
        metavar="SHA",
        help="the commit this source is checked out at (the supervisor passes it)",
    )

    soak = commands.add_parser(
        "soak",
        help="owner window: load one recipe, pass its smoke, then hold it for hours "
        "and record its steady memory; ends on its own and loads owner profile 1",
    )
    common(soak)
    run_arguments(soak)
    soak.add_argument("--recipe", required=True, metavar="SLUG")
    soak.add_argument(
        "--min-hours",
        type=float,
        default=MINIMUM_SOAK_SECONDS / 3600,
        help="end once memory has settled after this long (2 to 8)",
    )
    soak.add_argument(
        "--max-hours",
        type=float,
        default=MAXIMUM_SOAK_SECONDS / 3600,
        help="end after this long, settled or not (2 to 8)",
    )
    soak.set_defaults(exit_when_source_behind=False, source_commit="")

    trial = commands.add_parser(
        "fault",
        help="owner window: load each recipe, pass its smoke, inject faults and time "
        "the heal; ends on its own and loads owner profile 1",
    )
    common(trial)
    run_arguments(trial)
    trial.add_argument("--recipe", action="append", required=True, metavar="SLUG")
    trial.add_argument(
        "--fault",
        action="append",
        choices=[kind.value for kind in FaultKind],
        help="the faults to inject, in order (default: partition-links, then pause)",
    )
    trial.add_argument(
        "--seconds",
        type=int,
        default=DEFAULT_FAULT_SECONDS,
        help=f"how long each fault lasts (1 to {MAXIMUM_FAULT_SECONDS})",
    )
    trial.set_defaults(exit_when_source_behind=False, source_commit="")

    for name, text in (
        ("status", "print the live status"),
        ("report", "write and print the report"),
    ):
        common(commands.add_parser(name, help=text))
    common(
        commands.add_parser(
            "publish-evidence",
            help="publish unpublished results as the evidence PR, without a run",
        )
    )
    issues = commands.add_parser(
        "file-issues",
        help="file the missing hardware-test issues (failed recipes, structured-output misses)",
    )
    common(issues)
    issues.add_argument("--repo", default=REPO)
    issues.add_argument("--dry-run", action="store_true")
    return parser


def run_arguments(run: argparse.ArgumentParser) -> None:
    """The options of a sweep that drives the fleet: ``run`` and the owner windows."""
    run.add_argument("--sweep-profile", type=int, default=SETTINGS.sweep_profile)
    run.add_argument("--pin-profile", type=int, default=SETTINGS.pin_profile)
    run.add_argument(
        "--no-pin",
        action="store_true",
        help="do not keep a never-loaded profile that protects downloads from eviction",
    )
    run.add_argument("--client-key-file", type=Path)
    run.add_argument(
        "--no-client-key",
        action="store_true",
        help="smoke through a gateway that needs no client key (otherwise --client-key-file is required)",
    )
    run.add_argument("--ca-file", type=Path)
    run.add_argument("--insecure-tls", action="store_true")
    run.add_argument("--max-model-downloads", type=int, default=3)
    run.add_argument("--max-image-pulls", type=int, default=2)
    run.add_argument(
        "--first-start-minutes",
        type=float,
        default=60.0,
        help="load timeout before any load has been measured",
    )
    run.add_argument("--timeout-multiplier", type=float, default=3.0)
    run.add_argument("--max-load-minutes", type=float, default=120.0)
    run.add_argument(
        "--limit",
        type=int,
        default=0,
        help="stop after this many tested recipes (0 = all)",
    )
    run.add_argument(
        "--variants-last",
        action="store_true",
        help="test one recipe per model first, variants afterwards",
    )
    run.add_argument(
        "--no-revalidate",
        action="store_true",
        help="do not retest passed recipes whose document changed",
    )
    run.add_argument(
        "--restore-owner",
        type=int,
        metavar="PROFILE",
        help="load this owner profile (for example 2) when the sweep ends",
    )
    run.add_argument(
        "--leave-running",
        action="store_true",
        help="do not stop the last recipes at the end",
    )
    run.add_argument(
        "--watch",
        type=float,
        default=0.0,
        metavar="SECONDS",
        help="keep polling the library for changed recipes after the queue drains",
    )
    run.add_argument(
        "--no-publish-evidence",
        action="store_true",
        help="disable the background evidence PR publisher",
    )
    run.add_argument("--poll-seconds", type=float, default=10.0)
    run.add_argument(
        "--retry-failed",
        action="store_true",
        help="requeue failed recipes (limited by --only) before starting, whatever the cause",
    )
    run.add_argument(
        "--copy-stall-minutes",
        type=float,
        default=10.0,
        help="the stall window while bytes are copied to a Spark: a copy with no progress for this long is observed again (the load window does not count copying)",
    )
    run.add_argument(
        "--allow-version-skew",
        action="store_true",
        help="run even when vonkctl is not the accepted release (otherwise: vonkctl update --apply)",
    )
    run.add_argument(
        "--file-issues",
        action="store_true",
        help=f"file one {REPO} issue per failure (label hardware-test)",
    )


def _boost(args: argparse.Namespace) -> policy.Boost:
    keywords = tuple(args.boost) if args.boost is not None else DEFAULT_BOOST
    return policy.make_boost(keywords, _seed(args), time.time(), args.recent_days)


def _seed(args: argparse.Namespace) -> frozenset[str]:
    if not args.seed_list:
        return frozenset()
    return frozenset(
        str(item) for item in json.loads(args.seed_list.read_text(encoding="utf-8"))
    )


def _refuse_unknown_rechecks(names: Iterable[str], keys: Iterable[str]) -> bool:
    """``--recheck`` names that are no recipe refuse: a typo must not leave a gate unrun."""
    known = {name for key in keys for name in (key, key.partition("/")[2])}
    unknown = sorted(set(names) - known)
    if unknown:
        print(
            f"sweep-recipes: --recheck names no recipe: {', '.join(unknown)}",
            file=sys.stderr,
        )
    return bool(unknown)


def _window(args: argparse.Namespace, source: Mapping[str, str]) -> Window | None:
    """The owner's window from its command line; None (after saying why) when refused."""
    names = [args.recipe] if args.command == "soak" else list(args.recipe)
    keys, unknown = exact(names, source)
    if unknown:
        print(
            f"sweep-recipes: {args.command} names no recipe: {', '.join(unknown)}",
            file=sys.stderr,
        )
        return None
    if args.command == "soak":
        bounds = (MINIMUM_SOAK_SECONDS, MAXIMUM_SOAK_SECONDS)
        low, high = (
            min(max(h * 3600, bounds[0]), bounds[1])
            for h in (args.min_hours, args.max_hours)
        )
        return Window(
            WindowKind.SOAK,
            keys,
            soak_minimum_seconds=min(low, high),
            soak_maximum_seconds=max(low, high),
        )
    if not 1 <= args.seconds <= MAXIMUM_FAULT_SECONDS:
        print(
            f"sweep-recipes: --seconds must be 1 to {MAXIMUM_FAULT_SECONDS}",
            file=sys.stderr,
        )
        return None
    chosen = Window(WindowKind.FAULT, keys, fault_seconds=args.seconds)
    if args.fault:
        chosen = replace(chosen, faults=tuple(FaultKind(kind) for kind in args.fault))
    return chosen


def _config(args: argparse.Namespace) -> SweepConfig:
    if args.sweep_profile in OWNER_PROFILES or (
        not args.no_pin and args.pin_profile in OWNER_PROFILES
    ):
        raise SystemExit(
            f"profiles {OWNER_PROFILES.start}-{OWNER_PROFILES.stop - 1} are protected: "
            "choose other numbers for --sweep-profile and --pin-profile"
        )
    if not args.no_pin and args.pin_profile == args.sweep_profile:
        raise SystemExit("--pin-profile must differ from --sweep-profile")
    if args.client_key_file is None and not args.no_client_key:
        raise SystemExit(
            "the smoke cases call the gateway: pass --client-key-file (or --no-client-key "
            "for a gateway without keys); a restart that drops it fails every smoke"
        )
    if args.exit_when_source_behind and not args.source_commit:
        raise SystemExit(
            "--exit-when-source-behind needs --source-commit: the sweep runs no git"
        )
    if args.client_key_file is not None and not args.client_key_file.is_file():
        raise SystemExit(
            f"--client-key-file {args.client_key_file} is not a readable file"
        )
    return SweepConfig(
        state_dir=args.state_dir,
        authority_id=args.authority_id,
        sweep_profile=args.sweep_profile,
        pin_profile=None if args.no_pin else args.pin_profile,
        sparks=tuple(args.spark),
        poll_seconds=args.poll_seconds,
        http=HttpConfig(args.client_key_file, args.ca_file, args.insecure_tls),
        prefetch=PrefetchConfig(
            max_model_downloads=args.max_model_downloads,
            max_image_pulls=args.max_image_pulls,
            pin_profile=None if args.no_pin else args.pin_profile,
        ),
        timeouts=policy.TimeoutPolicy(
            first_start_seconds=args.first_start_minutes * 60,
            multiplier=args.timeout_multiplier,
            cap_seconds=args.max_load_minutes * 60,
        ),
        boost=tuple(args.boost) if args.boost is not None else DEFAULT_BOOST,
        recent_days=args.recent_days,
        seed=_seed(args),
        recheck=frozenset(args.recheck),
        only=tuple(args.only),
        limit=args.limit,
        variants_last=args.variants_last,
        revalidate_passes=not args.no_revalidate,
        restore_owner=args.restore_owner,
        stop_at_end=not args.leave_running,
        watch_seconds=args.watch,
        allow_version_skew=args.allow_version_skew,
        retry_failed=args.retry_failed,
        publish_evidence=not args.no_publish_evidence,
        copy_stall_seconds=args.copy_stall_minutes * 60,
        exit_when_source_behind=args.exit_when_source_behind,
        source_commit=args.source_commit,
    )


def main(
    argv: Sequence[str] | None = None,
    *,
    vonkctl_factory: Callable[[str], Vonkctl] = Vonkctl,
    clock: Clock | None = None,
    definitions: Definitions | None = None,
    authored: Mapping[str, str] | None = None,
) -> int:
    args = _parser().parse_args(argv)
    state_path = args.state_dir / "state.json"
    results = ResultsLog(args.state_dir / "results.jsonl", args.authority_id)

    if args.command == "status":
        status = args.state_dir / "status.md"
        print(
            status.read_text(encoding="utf-8") if status.exists() else "no status yet"
        )
        return 0
    if args.command == "publish-evidence":
        directory = args.state_dir / "evidence-publisher"
        lock = StateLock(args.state_dir)
        try:
            lock.acquire()  # a running sweep publishes itself
        except StateLocked as error:
            print(f"sweep-recipes: {error}", file=sys.stderr)
            return 2
        try:
            code = sync(results.path, directory, state_path, final=True)
        finally:
            lock.release()
        print(f"sweep-recipes: evidence publication exit {int(code)} ({code.name})")
        return 0 if code in (SweepEvidenceExit.SYNCED, SweepEvidenceExit.WAITING) else 1
    if args.command in ("report", "file-issues"):
        state = State.load(state_path)
        if args.command == "report":
            report = build_report(
                state.recipes,
                saved_qualification(state.data.get("qualification_inputs", {})),
            )
            args.state_dir.mkdir(parents=True, exist_ok=True)
            (args.state_dir / "report.json").write_text(
                json.dumps(report, indent=1, sort_keys=True), encoding="utf-8"
            )
            text = render_report(report)
            (args.state_dir / "report.md").write_text(text, encoding="utf-8")
            print(text)
        else:
            for item in file_issues(state.recipes, args.repo, dry_run=args.dry_run):
                print(f"{item['recipe']}: {item['url']}")
            state.save()
        return 0

    vk = vonkctl_factory(args.vonkctl)
    defs = definitions or Definitions.load()
    if args.command == "plan":
        recipes, commit = fetch_recipes(vk)
        if _refuse_unknown_rechecks(args.recheck, (r.key for r in recipes)):
            return 2
        differing = unserved(
            {r.key: r.content_sha256 for r in recipes},
            authored if authored is not None else authored_contents(SOURCE_ROOT),
            lambda key: selects(args.only, key),
        )
        if differing:
            print(describe(differing, commit), file=sys.stderr)
        fleet = fetch_fleet(vk, SPARK_MEMORY_BYTES)
        # Testable is the enrolled topology, never how many Sparks are online right now.
        enrolled = len(fleet.sparks) if not args.spark else len(args.spark)
        state = State.load(state_path)
        rate = args.rate_mb_s * 1e6 or float(state.data["rate"].get("ema", 0.0))
        plan = make_plan(
            recipes,
            fetch_models(vk),
            enrolled,
            state.recipes,
            _boost(args),
            rate,
            retesting=retesting(
                recipes, enrolled, state.data, SOURCE_ROOT, recheck=args.recheck
            ),
        )
        print(json.dumps(plan, indent=1) if args.json else render_plan(plan))
        return 0

    if args.command == "run" and not args.yes:
        print(
            "run stops whatever the Sparks currently run (a profile load replaces it).\n"
            "Review `plan`, then pass --yes. Use --restore-owner 2 to load the owner's profile 2 at the end.",
            file=sys.stderr,
        )
        return 2
    config = _config(args)
    if ffprobe() is None:
        print(
            "sweep-recipes: warning: ffprobe is not installed, so video-metadata "
            "assertions are recorded as not evaluated (brew install ffmpeg)",
            file=sys.stderr,
        )
    state = State.load(state_path)
    try:
        # The recipe content this source authored, hashed once: the catalog must serve it.
        source = authored if authored is not None else authored_contents(SOURCE_ROOT)
        if _refuse_unknown_rechecks(args.recheck, source):
            return 2
        if args.command in ("soak", "fault"):
            chosen = _window(args, source)
            if chosen is None:
                return 2
            # The owner started it: it selects exactly its recipes and gives the Sparks
            # back to owner profile 1 when it ends (owner 2026-11-30).
            config = replace(
                config,
                window=chosen,
                restore_owner=RESTORE_PROFILE,
                stop_at_end=True,
                watch_seconds=0.0,
                poll_seconds=min(config.poll_seconds, FAULT_POLL_SECONDS)
                if chosen.kind is WindowKind.FAULT
                else config.poll_seconds,
            )
        code = Sweep(config, vk, state, results, defs, clock, authored=source).run()
    except (RuntimeError, VonkctlError, OSError) as error:
        print(f"sweep-recipes: {error}", file=sys.stderr)
        return 2
    except Detach:
        return DETACH_EXIT
    except KeyboardInterrupt:
        return 130
    if code in (DETACH_EXIT, SOURCE_BEHIND_EXIT):
        return code  # the state stays as the last deliberate save left it
    if args.file_issues:
        for item in file_issues(state.recipes, REPO):
            print(f"{item['recipe']}: {item['url']}")
        state.save()
    return code

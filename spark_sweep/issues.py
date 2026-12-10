"""File one GitHub issue per failed recipe, labelled ``hardware-test`` (opt-in).

A passed recipe whose route did not honour ``response_format`` while its facts claim
structured output also gets one issue per recipe identity: the capability fact is a
recipe defect for the agent work queue. Other quality notes file nothing.
"""

from __future__ import annotations

import json
import subprocess
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from .evidence_contract import QualityNote, read_result
from .removal_contract import RecipeVerdict
from .smoke import STRUCTURED_OUTPUT_CASE

LABEL = "hardware-test"
Gh = Callable[[Sequence[str]], tuple[int, str]]


def gh_runner(argv: Sequence[str]) -> tuple[int, str]:
    done = subprocess.run(
        ["gh", *argv], capture_output=True, text=True, check=False, timeout=60
    )
    return done.returncode, done.stdout.strip() or done.stderr.strip()


def title_for(key: str, entry: Mapping[str, Any]) -> str:
    return f"Hardware sweep: {key.partition('/')[2]} failed at {entry.get('phase')} ({entry.get('failure_class')})"


def body_for(key: str, entry: Mapping[str, Any]) -> str:
    lines = [
        f"Recipe `{key}` failed on the real Sparks.",
        "",
        f"- phase / class: `{entry.get('phase')}` / `{entry.get('failure_class')}`",
        f"- root-cause cluster: `{entry.get('cluster')}` (`{entry.get('signature')}`)",
        f"- recipe document digest: `{entry.get('content_sha256')}`",
        f"- attempts: {entry.get('attempts')}",
        "",
        "Reason:",
        "",
        "```",
        str(entry.get("error") or "")[:1500],
        "```",
    ]
    if entry.get("inherited_from"):
        lines += [
            "",
            f"Not attempted separately: it shares a model with `{entry['inherited_from']}`, whose download failed.",
        ]
    bundle = entry.get("evidence_bundle") or (
        entry["evidence"] if isinstance(entry.get("evidence"), str) else None
    )
    if bundle:
        lines += [
            "",
            f"Diagnostics bundle (local, from `vonkctl fleet evidence`): `{bundle}`",
        ]
    return "\n".join(lines) + "\n"


def structured_output_title(key: str, content: str | None) -> str:
    return (
        f"Hardware sweep: {key.partition('/')[2]} did not honour response_format "
        f"({(content or '')[:12]})"
    )


def structured_output_body(
    key: str, content: str | None, checks: list[QualityNote]
) -> str:
    lines = [
        (
            f"Recipe `{key}` ran on the real Sparks, but its facts claim "
            "`structured_output: true` and a `json_schema` request was refused or "
            "answered outside the schema. Fix the recipe's `structured_output` fact "
            "or its engine's structured-output support."
        ),
        "",
        f"- recipe document digest: `{content}`",
    ]
    for check in checks:
        lines += [f"- expected: {check.expected}", f"- got: {check.got}"]
    return "\n".join(lines) + "\n"


def structured_output_issue(
    key: str, entry: dict[str, Any], repo: str, gh: Gh, *, dry_run: bool
) -> list[dict[str, str]]:
    """Keep one open issue per recipe identity whose structured-output probe missed.

    The issue closes when the recipe's content moves on or the probe passes; a run
    that recorded no probe answer (a wait) leaves it as it is.
    """
    result = read_result(entry, key)
    content = result.core.content_sha256
    checks = [n for n in result.quality if n.case == STRUCTURED_OUTPUT_CASE]
    done: list[dict[str, str]] = []
    filed_for = entry.get("structured_output_issue") or {}
    if filed_for:
        url = str(filed_for.get("url"))
        if filed_for.get("content_sha256") == content and not any(n.ok for n in checks):
            return []  # one issue per recipe identity
        if dry_run:
            return [{"recipe": key, "url": url, "action": "close"}]
        code, _ = gh(["issue", "close", url, "--repo", repo])
        if code != 0:
            return []
        entry.pop("structured_output_issue", None)
        done.append({"recipe": key, "url": url, "action": "closed"})
    missed = [n for n in checks if n.ok is False]
    if result.core.status is not RecipeVerdict.PASSED or not missed:
        return done
    title = structured_output_title(key, content)
    if dry_run:
        return [*done, {"recipe": key, "title": title, "url": "(dry run)"}]
    url, error = _open_issue(
        gh, repo, title, structured_output_body(key, content, missed)
    )
    if url is None:
        return [*done, {"recipe": key, "title": title, "url": f"failed: {error}"}]
    entry["structured_output_issue"] = {"content_sha256": content, "url": url}
    return [*done, {"recipe": key, "title": title, "url": url}]


def _open_issue(
    gh: Gh, repo: str, title: str, body: str
) -> tuple[str | None, str | None]:
    """``(url, None)`` for the open issue titled ``title`` (found or created), else
    ``(None, error)``."""
    code, out = gh(
        [
            "issue",
            "list",
            "--repo",
            repo,
            "--label",
            LABEL,
            "--state",
            "open",
            "--search",
            f'"{title}" in:title',
            "--json",
            "url,title",
        ]
    )
    existing = []
    if code == 0:
        try:
            existing = [i for i in json.loads(out) if i.get("title") == title]
        except ValueError:
            existing = []
    if existing:
        return existing[0]["url"], None
    code, out = gh(
        [
            "issue",
            "create",
            "--repo",
            repo,
            "--title",
            title,
            "--body",
            body,
            "--label",
            LABEL,
        ]
    )
    if code != 0:
        return None, out[:120]
    return out.splitlines()[-1], None


def file_issues(
    recipes: dict[str, dict[str, Any]],
    repo: str,
    gh: Gh = gh_runner,
    *,
    dry_run: bool = False,
) -> list[dict[str, str]]:
    """Create the missing issues; record each URL on its entry so a rerun never duplicates."""
    filed: list[dict[str, str]] = []
    if not dry_run:
        gh(
            [
                "label",
                "create",
                LABEL,
                "--repo",
                repo,
                "--description",
                "Failed on the real Sparks",
                "--force",
            ]
        )
    for key, entry in sorted(recipes.items()):
        filed += structured_output_issue(key, entry, repo, gh, dry_run=dry_run)
        issue = entry.get("issue")
        if issue and (
            entry.get("status") in ("passed", "deferred") or entry.get("inherited_from")
        ):
            if dry_run:
                filed.append({"recipe": key, "url": str(issue), "action": "close"})
            else:
                code, _ = gh(["issue", "close", str(issue), "--repo", repo])
                if code == 0:
                    entry.pop("issue", None)
                    filed.append({"recipe": key, "url": str(issue), "action": "closed"})
            continue
        if (
            entry.get("status") != "failed"
            or entry.get("inherited_from")
            or entry.get("issue")
        ):
            continue
        title = title_for(key, entry)
        if dry_run:
            filed.append({"recipe": key, "title": title, "url": "(dry run)"})
            continue
        url, error = _open_issue(gh, repo, title, body_for(key, entry))
        if url is None:
            filed.append({"recipe": key, "title": title, "url": f"failed: {error}"})
            continue
        entry["issue"] = url
        filed.append({"recipe": key, "title": title, "url": url})
    return filed

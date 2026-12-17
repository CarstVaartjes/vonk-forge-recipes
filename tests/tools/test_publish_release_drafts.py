"""Fault injection: neither a stranded draft nor a moving main blocks publication.

The publish steps run as written against a fake ``gh`` that keeps GitHub's
release semantics: the tags endpoint never returns a draft, a draft's tag is
created only when it is undrafted, and compare orders commits of a linear main.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import textwrap
from pathlib import Path
from typing import Any

import pytest
from repo_root import ROOT

REPOSITORY = "owner/recipes"
TAG = "v3.0.0"
SHA = "a" * 40
OLD_SHA = "b" * 40
NEWER_SHA = "d" * 40

FAKE_GH = r"""#!/usr/bin/env python3
import json, os, subprocess, sys
from pathlib import Path

state_path = Path(os.environ["FAKE_GH_STATE"])
state = json.loads(state_path.read_text())
args = sys.argv[1:]
prefix = "repos/" + os.environ["GITHUB_REPOSITORY"] + "/releases"


def save():
    state_path.write_text(json.dumps(state))


def option(name, default=None):
    return args[args.index(name) + 1] if name in args else default


def emit(value):
    payload = json.dumps(value)
    jq = option("--jq")
    if jq is not None:
        payload = subprocess.run(["jq", "-r", jq], input=payload, text=True,
                                 check=True, capture_output=True).stdout
    sys.stdout.write(payload)
    sys.exit(0)


def not_found():
    # Real gh prints the error body on stdout, --jq or not, and exits 1.
    print(json.dumps({"message": "Not Found", "status": "404"}))
    print("gh: Not Found (HTTP 404)", file=sys.stderr)
    sys.exit(1)


def by_tag(tag):
    # gh resolves a tag to its published release, else falls back to a draft.
    published = [r for r in state["releases"] if r["tag_name"] == tag and not r["draft"]]
    drafts = [r for r in state["releases"] if r["tag_name"] == tag and r["draft"]]
    return (published or drafts or [None])[0]


if args[0] == "api":
    path = next(a for a in args[1:] if a.startswith("repos/"))
    if option("--method") == "DELETE":
        release_id = int(path.rsplit("/", 1)[1])
        state["releases"] = [r for r in state["releases"] if r["id"] != release_id]
        save()
        sys.exit(0)
    if path == prefix + "/latest":
        published = [r for r in state["releases"] if not r["draft"]]
        marked = [r for r in published if r["tag_name"] == state.get("latest")]
        if not published:
            not_found()
        emit((marked or published)[-1])
    if path.startswith("repos/" + os.environ["GITHUB_REPOSITORY"] + "/compare/"):
        base, head = path.rsplit("/", 1)[1].split("...")
        main = state.get("main", [])
        if base not in main or head not in main:
            not_found()
        order = main.index(head) - main.index(base)
        emit({"status": "ahead" if order > 0 else "behind" if order < 0 else "identical"})
    if path.startswith(prefix + "/tags/"):
        tag = path.rsplit("/", 1)[1]
        found = [r for r in state["releases"] if r["tag_name"] == tag and not r["draft"]]
        if not found:
            not_found()
        print(json.dumps(found[0]))
        sys.exit(0)
    if path == prefix:
        payload = json.dumps(state["releases"])
        jq = option("--jq")
        if jq is None:
            print(payload)
        else:
            sys.stdout.write(
                subprocess.run(["jq", "-r", jq], input=payload, text=True,
                               check=True, capture_output=True).stdout
            )
        sys.exit(0)
elif args[:2] == ["release", "create"]:
    tag = args[2]
    if by_tag(tag) is not None and not by_tag(tag)["draft"]:
        print("a release with the same tag name already exists", file=sys.stderr)
        sys.exit(1)
    state["next_id"] += 1
    state["releases"].append({
        "id": state["next_id"], "tag_name": tag, "draft": "--draft" in args,
        "target_commitish": option("--target"), "name": option("--title"),
        "body": option("--notes"),
        "assets": [Path(a).name for a in args[3:] if a.startswith("/")],
    })
    save()
    sys.exit(0)
elif args[:2] == ["release", "edit"]:
    release = by_tag(args[2])
    if release is None:
        print("release not found", file=sys.stderr)
        sys.exit(1)
    if "--draft=false" in args:
        release["draft"] = False
        state["tags"].setdefault(release["tag_name"], release["target_commitish"])
    if "--title" in args:
        release["name"] = option("--title")
    if "--notes" in args:
        release["body"] = option("--notes")
    if "--latest" in args:
        state["latest"] = release["tag_name"]
    save()
    sys.exit(0)
print("unexpected gh call: " + " ".join(args), file=sys.stderr)
sys.exit(2)
"""

# Stands in for the release Python: builds a bundle file, and the asset sync
# (already covered by its own tests) succeeds without touching the release.
FAKE_PYTHON = """#!/usr/bin/env bash
if [ "$1" = tools/build-release-bundle ]; then : > "$3"; fi
"""


def step_script(name: str) -> str:
    workflow = (ROOT / ".github/workflows/publish.yml").read_text()
    step = workflow.split(f"      - name: {name}\n")[1]
    return textwrap.dedent(
        # The step ends at the next step or the next job.
        re.split(r"\n      - name:|\n\n  \S", step.split("        run: |\n")[1])[0]
    )


def run_step(name: str, tmp_path: Path, env: dict[str, str]) -> None:
    result = subprocess.run(
        ["bash", "-c", step_script(name)],
        cwd=ROOT,
        env={**os.environ, "PATH": f"{tmp_path / 'bin'}:{os.environ['PATH']}", **env},
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


def environment(tmp_path: Path, sha: str) -> dict[str, str]:
    output = tmp_path / f"output-{sha[0]}"
    output.write_text("")
    return {
        "FAKE_GH_STATE": str(tmp_path / "state.json"),
        "GITHUB_REPOSITORY": REPOSITORY,
        "GITHUB_SHA": sha,
        "GITHUB_OUTPUT": str(output),
        "RUNNER_TEMP": str(tmp_path),
        "RELEASE_TAG": TAG,
        "RELEASE_TEST_PYTHON": "/usr/bin/false",
    }


def install(
    tmp_path: Path, releases: list[dict[str, object]], main: list[str] | None = None
) -> None:
    """Fake gh and release Python on PATH; ``main`` lists main's commits, oldest first."""

    (tmp_path / "bin").mkdir()
    for name, body in (("gh", FAKE_GH), ("release-python", FAKE_PYTHON)):
        (tmp_path / "bin" / name).write_text(body)
        (tmp_path / "bin" / name).chmod(0o755)
    tags = {r["tag_name"]: r["target_commitish"] for r in releases if not r["draft"]}
    state = {"releases": releases, "tags": tags, "next_id": 10, "main": main or []}
    (tmp_path / "state.json").write_text(json.dumps(state))
    (tmp_path / "release").mkdir()
    (tmp_path / "attestation.json").write_text("{}")


def compare_step(tmp_path: Path, sha: str) -> dict[str, str]:
    """The outputs of the publish job's compare step for a run on ``sha``."""

    env = environment(tmp_path, sha)
    run_step("Compare with the published release", tmp_path, env)
    lines = Path(env["GITHUB_OUTPUT"]).read_text().splitlines()
    return dict(line.split("=", 1) for line in lines)


def publish(
    tmp_path: Path,
    releases: list[dict[str, object]],
    wheel: str = "",
    main: list[str] | None = None,
) -> dict[str, Any]:
    install(tmp_path, releases, main)
    outputs = compare_step(tmp_path, SHA)
    assert outputs.get("skip") != "true"
    env = environment(tmp_path, SHA)
    run_step(
        "Publish or update the contract-version release",
        tmp_path,
        {
            **env,
            "RELEASE_TEST_PYTHON": str(tmp_path / "bin" / "release-python"),
            "RELEASE_EXISTS": outputs["exists"],
            "UPDATED_AT": "2026-11-02T00:00:00Z",
            "ATTESTATION_BUNDLE": str(tmp_path / "attestation.json"),
            "WHEEL": wheel,
        },
    )
    return json.loads((tmp_path / "state.json").read_text())


def draft(release_id: int) -> dict[str, object]:
    return {
        "id": release_id,
        "tag_name": TAG,
        "draft": True,
        "target_commitish": OLD_SHA,
        "name": "stranded",
        "assets": [],
    }


@pytest.mark.parametrize("stranded", [[], [draft(1)], [draft(1), draft(2)]])
def test_a_stranded_draft_is_replaced_by_a_published_release(
    tmp_path: Path, stranded: list[dict[str, object]]
) -> None:
    other = {**draft(3), "tag_name": "v2.8.1"}
    state = publish(tmp_path, [*stranded, other])
    releases = [r for r in state["releases"] if r["tag_name"] == TAG]
    assert len(releases) == 1
    assert releases[0]["draft"] is False
    assert releases[0]["target_commitish"] == SHA
    assert releases[0]["assets"] == ["recipe-library.tar"]
    assert state["tags"] == {TAG: SHA}
    assert other in state["releases"]


def test_a_new_version_is_undrafted_only_with_its_wheel(tmp_path: Path) -> None:
    wheel = tmp_path / "contracts-3.0.0-py3-none-any.whl"
    wheel.write_bytes(b"wheel")
    state = publish(tmp_path, [], wheel=str(wheel))
    (release,) = state["releases"]
    assert release["draft"] is False
    assert release["assets"] == ["recipe-library.tar", wheel.name]


def test_a_published_release_is_updated_in_place(tmp_path: Path) -> None:
    published = {**draft(1), "draft": False, "name": "old"}
    state = publish(tmp_path, [published])
    assert [r["id"] for r in state["releases"]] == [1]
    assert state["releases"][0]["name"].startswith(f"Vonk Forge recipes {TAG}")
    assert state["tags"] == {TAG: OLD_SHA}


def published_from(commit: str) -> dict[str, object]:
    notes = f"Recipe library for contract 3.0.0, updated 2026-11-02T00:00:00Z from {commit}."
    return {**draft(1), "draft": False, "body": notes}


# Main is OLD_SHA -> SHA -> NEWER_SHA: a run on SHA is no longer at its head.
MAIN = [OLD_SHA, SHA, NEWER_SHA]


@pytest.mark.parametrize(
    ("releases", "skips"),
    [
        ([published_from(OLD_SHA)], False),  # main moved on since: still progress
        ([published_from(SHA)], False),  # a rerun heals its own release
        ([published_from(NEWER_SHA)], True),  # never back over newer content
        ([published_from("c" * 40)], False),  # a commit compare cannot find (404)
        ([], False),  # no release yet (404)
    ],
)
def test_a_run_publishes_unless_the_release_holds_newer_content(
    tmp_path: Path, releases: list[dict[str, object]], skips: bool
) -> None:
    install(tmp_path, releases, MAIN)
    assert (compare_step(tmp_path, SHA).get("skip") == "true") is skips


def test_the_gate_reads_the_commit_the_publish_step_records(tmp_path: Path) -> None:
    publish(tmp_path, [published_from(OLD_SHA)], main=MAIN)  # updated in place
    assert compare_step(tmp_path, OLD_SHA).get("skip") == "true"
    assert compare_step(tmp_path, NEWER_SHA).get("skip") != "true"

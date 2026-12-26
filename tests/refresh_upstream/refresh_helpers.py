"""Shared fixtures of the refresh_upstream tests."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any

from repo_root import ROOT

from recipe_tooling import github_facts
from recipe_tooling.catalog_model import file_id, roles_for
from recipe_tooling.refresh_upstream import catalog_view as refresh_catalog_view
from recipe_tooling.refresh_upstream import classification as refresh_classification
from recipe_tooling.refresh_upstream import github as refresh_github
from recipe_tooling.refresh_upstream import model as refresh_model
from recipe_tooling.refresh_upstream import publish as refresh_publish

#: The fields a PR from this repository carries (see recipe_tooling.qualification.own_pulls).
OWN = {"isCrossRepository": False, "headRepositoryOwner": {"login": "CarstVaartjes"}}

MODEL = json.loads(
    (
        ROOT / "contracts/src/vonk_forge_contracts/examples/model-definition.json"
    ).read_text()
)
OLD = "0123456789abcdef0123456789abcdef01234567"
NEW = "f" * 40
DATE = "2026-09-30T00:00:00Z"


def head_facts(
    repository: str,
    head: str,
    *,
    archived: bool = False,
    release: tuple[str, str] | None = None,
    tags: tuple[tuple[str, str], ...] = (),
) -> github_facts.RepoFacts:
    """A repository's facts: its head, optionally a latest release and version tags."""
    return github_facts.RepoFacts(
        repository=repository,
        archived=archived,
        default_branch="main",
        head=github_facts.Commit(head, DATE),
        latest_release=None
        if release is None
        else github_facts.Release(
            1,
            release[0],
            DATE,
            release[0],
            f"https://github.com/{repository}/releases/tag/{release[0]}",
            github_facts.Commit(release[1], DATE),
        ),
        tags=tuple((name, github_facts.Commit(sha, DATE)) for name, sha in tags),
    )


class NoReleases:
    """An upstream whose repositories publish no version; nothing else is asked."""

    def repo_facts(self, repo: str) -> github_facts.RepoFacts:
        return head_facts(repo, NEW)


def comparison(
    status: str = "ahead", files: tuple[str, ...] = (), truncated: bool = False
):
    return refresh_model.Comparison(
        status,
        [],
        [{"filename": name, "status": "modified"} for name in files],
        truncated,
        "u",
    )


def classify(
    cmp,
    patched: set[str] | frozenset[str] = frozenset(),
    problems=(),
    used_changes=None,
):
    return refresh_classification.classify_changes(
        cmp,
        patched=set(patched),
        vendor_problems=list(problems),
        used_changes=used_changes,
    )


PATCH_HOME = {
    "gh": refresh_github,
    "sync_issue": refresh_publish,
    "publish_mechanical": refresh_publish,
    "git": refresh_github,
    "recipe_footprint": refresh_publish,
    "sharing_groups": refresh_publish,
}


def files(*paths: str, sha: str = "a" * 64):
    return [
        {
            "path": p,
            "sha256": sha,
            "installed_bytes": 10,
            "roles": roles_for(p),
        }
        for p in paths
    ]


def model_with(paths: tuple[str, ...]):
    document = json.loads(json.dumps(MODEL))
    document["identity"]["slug"] = "demo-" + OLD[:8]
    document["source"]["revision"] = OLD
    document["files"] = [
        {
            "id": file_id(p, "c" * 64),
            "path": p,
            "roles": roles_for(p),
            "sha256": "c" * 64,
            "size_bytes": 10,
        }
        for p in paths
    ]
    return document


def display_of(identity: dict[str, Any]) -> dict[str, Any]:
    """The display document of the Model with this ``identity``."""
    return {
        "kind": "model-display",
        "identity": {
            "publisher": identity["publisher"],
            "slug": identity["slug"],
        },
        "family_title": "Demo family",
        "model_title": "Demo",
        "description": "A demo model.",
        "tags": ["demo"],
        "modalities": ["text"],
        "capabilities": [],
        "license": {
            "spdx": "MIT",
            "url": "https://example.com/license",
            "attribution": [],
        },
    }


def single_recipe_catalog(source_reference: str) -> Any:
    return refresh_catalog_view.Catalog(
        Path(tempfile.gettempdir()),
        recipes={
            "recipe": {
                "identity": {"slug": "recipe"},
                "provenance": {
                    "attribution": ["Example"],
                    "source_reference": source_reference,
                },
                "release": {"version": "1.0.0", "released_at": "2026-01-01"},
                "models": [],
                "execution": {"build": {"context": {"path": "missing"}}},
            }
        },
    )


OLD_YAML = """defaults:
  max_num_batched_tokens: 8192
env:
  VLLM_MARLIN_USE_ATOMIC_ADD: 1
command: |
  vllm serve org/model \\
    --trust-remote-code \\
    --max-num-batched-tokens {max_num_batched_tokens}
"""


def failing(
    url: str = "https://github.com/o/r/actions/runs/7/job/9",
) -> list[dict[str, str]]:
    return [
        {
            "name": "Validate producer contracts and packages",
            "conclusion": "FAILURE",
            "detailsUrl": url,
        }
    ]

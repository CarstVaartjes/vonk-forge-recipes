"""Kit-declared base pins (tools/recipes-cli kit-pins) and how the refresh tool uses them.

The fixture is the case that exposed the flaw: MiaAI-Lab's GLM kit declared TensorFold
v0.5.0 at ``ed026ef9`` and declares v0.6.0 from ``v1.3`` on, while TensorFold's own newest
tag moved on to v0.6.2. The recipe pins the kit; the base follows the kit's declaration.
"""

from __future__ import annotations

import base64
import hashlib
import json
import re
import tempfile
import unittest
from email.message import Message
from pathlib import Path
from typing import Any
from unittest.mock import patch
from urllib.error import HTTPError

import pytest
from documents import json_document, tensorfold_document
from repo_root import ROOT

from recipe_tooling import (
    adapter_mirror,
    github_facts,
    tensorfold,
    vendored_upstream,
)
from recipe_tooling.adapter_sources import AdapterSourceError
from recipe_tooling.catalog_model import roles_for
from recipe_tooling.kit_pins import check as kit_check
from recipe_tooling.kit_pins import cli as kit_cli
from recipe_tooling.kit_pins import consumers as kit_consumers
from recipe_tooling.kit_pins import declarations as kit_declarations
from recipe_tooling.kit_pins import model as kit_lock
from recipe_tooling.kit_pins import model as kit_model
from recipe_tooling.kit_pins import resolve as kit_resolve
from recipe_tooling.kit_pins import upstream as kit_upstream
from recipe_tooling.kit_pins import write as kit_write
from recipe_tooling.refresh_upstream import assessment as refresh_assessment
from recipe_tooling.refresh_upstream import catalog_view as refresh_catalog_view
from recipe_tooling.refresh_upstream import classification as refresh_classification
from recipe_tooling.refresh_upstream import items as refresh_items
from recipe_tooling.refresh_upstream import model as refresh_model
from recipe_tooling.refresh_upstream import render as refresh_render
from recipe_tooling.upstream_http import UpstreamBusy
from recipe_tooling.vendored_manifest import VendoredManifest

vendored = vendored_upstream

KIT = "MiaAI-Lab/GLM-5.3-Flash-EXL3-2x-DGX-Sparks-TensorFold"
BASE = "ashhart/TensorFold"
KIT_OLD = "ed026ef92d1650120dada1294a112acb6c8f2f48"  # declared v0.5.0
KIT_NEW = "4bbf2f3d83f8b5363832368021c5b56b4ced3d92"  # declares v0.6.0
BASE_050 = "9cd52ab4daba68ddd09be89be8f23ad43175e821"
BASE_060 = "c4646171139ee8a3c38103eaa1699dad226ec12b"
BASE_061 = "17c73e189f5e6a5304cda7ea37f086f9c49b4788"
BASE_062 = "6" * 40
PATTERN = r'^TF_VERSION="\$\{TF_VERSION:-(?P<version>[^}"]+)\}"'
CONFIG = {
    KIT_OLD: 'MODEL_ID="x"\nTF_VERSION="${TF_VERSION:-v0.5.0}"\nTF_REPO="${TF_REPO:-https://github.com/ashhart/TensorFold.git}"\n',
    KIT_NEW: 'MODEL_ID="x"\nTF_VERSION="${TF_VERSION:-v0.6.0}"\nTF_REPO="${TF_REPO:-https://github.com/ashhart/TensorFold.git}"\n',
}
TAGS = {"v0.5.0": BASE_050, "v0.6.0": BASE_060, "v0.6.1": BASE_061, "v0.6.2": BASE_062}
BRANCH_OLD = "b" * 40
BRANCH_NEW = "c" * 40
MANIFEST = {
    "kit": {
        "dependencies": {
            "base": {
                "repo": BASE,
                "datasource": "git-ref",
                "file": "scripts/config.sh",
                "pattern": PATTERN,
            }
        }
    },
    "ours": ["licenses/", "patches/", "vendor/"],
}


class FakeApi:
    """The GitHub API as far as the kit tools use it."""

    def __init__(self, config: dict[str, str] | None = None) -> None:
        self.config = CONFIG if config is None else config
        self.branches: dict[str, str] = {}
        self.calls: list[str] = []
        self.compare: dict[tuple[str, str], dict[str, Any]] = {}

    def repo_facts(self, repo: str) -> github_facts.RepoFacts:
        head = github_facts.Commit(KIT_OLD, "2026-10-01T00:00:00Z")
        return github_facts.RepoFacts(repo, False, "main", head, None, ())

    def __call__(self, path: str) -> Any:
        self.calls.append(path)
        route = path.split("?", maxsplit=1)[0].split("/")
        if route[:1] == ["repos"] and route[3] == "contents":
            commit = path.split("ref=")[1]
            text = self.config.get(commit)
            if text is None or "/".join(route[4:]) != "scripts/config.sh":
                raise RuntimeError(f"HTTP 404 for {path}") from HTTPError(
                    path, 404, "Not Found", Message(), None
                )
            return {
                "encoding": "base64",
                "content": base64.b64encode(text.encode()).decode(),
            }
        if route[3:6] == ["git", "ref", "heads"]:
            if "/".join(route[6:]) not in self.branches:
                raise RuntimeError(f"HTTP 404 for {path}") from HTTPError(
                    path, 404, "Not Found", Message(), None
                )
            return {"ref": "refs/heads/" + "/".join(route[6:])}
        if route[3] == "commits":
            ref = "/".join(route[4:])
            commit = self.branches.get(ref) or TAGS.get(ref, ref)
            return {
                "sha": commit,
                "html_url": f"https://github.com/{route[1]}/{route[2]}/commit/{commit}",
                "commit": {"committer": {"date": "2026-10-01T12:00:00Z"}},
            }
        if route[3] == "tags":
            return [
                {"name": name, "commit": {"sha": sha}} for name, sha in TAGS.items()
            ]
        if route[3] == "compare":
            old, new = route[4].split("...")
            return self.compare[(old, new)]
        raise RuntimeError(f"unrouted {path}")

    # the refresh tool's Http face
    def github(self, path: str) -> Any:
        return self(path)

    def huggingface_commit(self, _repo: str) -> str | None:
        return None  # the resolver does not say: the API answers


def upstream(api: Any, **sources: Any) -> Any:
    return kit_upstream.Upstream(kit_upstream.GitHub(api), **sources)


def declaration(**override: Any) -> Any:
    entry = dict(MANIFEST["kit"]["dependencies"]["base"], **override)
    return kit_declarations.declarations({"kit": {"dependencies": {"base": entry}}})[0]


class DeclarationTests(unittest.TestCase):
    def test_the_mia_declaration_reads_both_kit_versions(self) -> None:
        wanted = declaration()
        assert kit_declarations.parse_declared(CONFIG[KIT_OLD], wanted) == "v0.5.0"
        assert kit_declarations.parse_declared(CONFIG[KIT_NEW], wanted) == "v0.6.0"

    def test_nothing_matching_or_several_values_is_an_error(self) -> None:
        with pytest.raises(kit_model.KitError, match="nothing in scripts/config.sh"):
            kit_declarations.parse_declared("TF_VERSION=none\n", declaration())
        text = CONFIG[KIT_OLD] + CONFIG[KIT_NEW]
        with pytest.raises(kit_model.KitError, match="several values"):
            kit_declarations.parse_declared(text, declaration())
        # the same value twice is still one declaration
        kit_declarations.parse_declared(CONFIG[KIT_OLD] * 2, declaration())

    def test_a_drafter_in_an_extra_table_is_matched(self) -> None:
        sha = "a" * 40
        pattern = (
            r'^extra = \{ draft = "(?P<repo>[\w.-]+/[\w.-]+)@'
            r'(?P<version>[0-9a-f]{40})" \}\s*$'
        )
        [drafter] = kit_declarations.declarations(
            {
                "kit": {
                    "dependencies": {
                        "drafter": {
                            "binds": "drafter",
                            "datasource": "hf-revision",
                            "file": "x/recipe.toml",
                            "pattern": pattern,
                        }
                    }
                }
            }
        )
        for table in ("[weights.extra]", "[profile.small.weights.extra]"):
            with self.subTest(table):
                text = f'[weights]\nhf = "o/m@{sha}"\n\n{table}\ndraft = "o/d@{sha}"\n'
                assert kit_declarations.parse_declared(text, drafter) == sha
                assert kit_declarations.parse_repo(text, drafter) == "o/d"

    def test_a_pattern_needs_the_version_group_and_a_known_datasource(self) -> None:
        with pytest.raises(kit_model.KitError, match="version"):
            declaration(pattern="^TF_VERSION=(.*)$")
        with pytest.raises(kit_model.KitError, match="datasource"):
            declaration(datasource="npm-package")
        with pytest.raises(kit_model.KitError, match="lacks"):
            kit_declarations.declarations(
                {"kit": {"dependencies": {"base": {"repo": BASE}}}}
            )

    def test_an_override_needs_a_reason(self) -> None:
        with pytest.raises(kit_model.KitError, match="override needs"):
            declaration(override={"ref": "v0.6.1"})
        assert declaration(override={"ref": "v0.6.1", "reason": "x"}) is not None

    def test_a_manifest_without_a_kit_block_declares_nothing(self) -> None:
        assert kit_declarations.declarations({"ours": []}) == []


class DerivationTests(unittest.TestCase):
    def derive(self, commit: str, **override: Any) -> Any:
        return kit_resolve.derive(
            KIT, commit, [declaration(**override)], upstream(FakeApi())
        )[0]

    def test_mia_v050_to_v060_follows_the_kit_not_the_newest_tag(self) -> None:
        old, new = self.derive(KIT_OLD), self.derive(KIT_NEW)
        assert (old.ref, old.immutable) == ("v0.5.0", BASE_050)
        assert (new.ref, new.immutable) == ("v0.6.0", BASE_060)
        assert new.version == "0.6.0"
        assert new.immutable not in {BASE_061, BASE_062}
        assert new.date == "2026-10-01"

    def test_the_newest_release_is_information_only(self) -> None:
        assert (
            kit_resolve.newest_release(kit_upstream.GitHub(FakeApi()), BASE) == "v0.6.2"
        )

    def test_an_override_replaces_the_declaration_and_is_recorded(self) -> None:
        pin = self.derive(KIT_NEW, override={"ref": "v0.6.1", "reason": "fix"})
        assert (pin.immutable, pin.overridden) == (BASE_061, "fix")
        lock = kit_lock.lock_document(KIT, KIT_NEW, [pin])
        assert lock["dependencies"]["base"]["overridden"] == "fix"

    def test_an_unreadable_kit_file_names_the_commit(self) -> None:
        with pytest.raises(kit_model.KitError, match="cannot read"):
            kit_resolve.derive(KIT, "f" * 40, [declaration()], upstream(FakeApi()))

    def test_the_lock_is_deterministic(self) -> None:
        pin = self.derive(KIT_NEW)
        text = kit_lock.lock_text(kit_lock.lock_document(KIT, KIT_NEW, [pin]))
        assert json.loads(text) == {
            "dependencies": {
                "base": {
                    "commit": BASE_060,
                    "datasource": "git-ref",
                    "kind": "tag",
                    "ref": "v0.6.0",
                    "repo": BASE,
                }
            },
            "kit": {"commit": KIT_NEW, "repo": KIT},
        }
        assert text == json.dumps(json.loads(text), indent=2, sort_keys=True) + "\n"


KIT_BRANCH = "d" * 40  # declares the branch glm-long-context
CONFIG_BRANCH = {
    KIT_BRANCH: "TF_REF=glm-long-context\n",
}
BRANCH_PATTERN = r"^TF_REF=(?P<version>\S+)$"
BRANCH_MANIFEST = {
    "kit": {
        "dependencies": {
            "base": {
                "repo": "taussoe/TensorFold",
                "datasource": "git-ref",
                "file": "scripts/config.sh",
                "pattern": BRANCH_PATTERN,
            }
        }
    },
    "ours": ["licenses/", "patches/", "vendor/"],
}


class BranchDeclarationTests(unittest.TestCase):
    """A kit that declares a branch is followed like a Nix branch input."""

    def api(self, head: str = BRANCH_OLD) -> FakeApi:
        api = FakeApi(CONFIG_BRANCH)
        api.branches["glm-long-context"] = head
        return api

    def derive(self, api: FakeApi) -> Any:
        wanted = kit_declarations.declarations(BRANCH_MANIFEST)
        return kit_resolve.derive(KIT, KIT_BRANCH, wanted, upstream(api))[0]

    def test_a_declared_branch_is_resolved_to_its_head_commit_and_locked_as_a_branch(
        self,
    ) -> None:
        pin = self.derive(self.api())
        assert (pin.ref, pin.kind, pin.immutable) == (
            "glm-long-context",
            "branch",
            BRANCH_OLD,
        )
        lock = kit_lock.lock_document(KIT, KIT_BRANCH, [pin])
        assert lock["dependencies"]["base"] == {
            "datasource": "git-ref",
            "repo": "taussoe/TensorFold",
            "ref": "glm-long-context",
            "kind": "branch",
            "commit": BRANCH_OLD,
        }

    def test_tags_and_commits_keep_their_own_kind(self) -> None:
        source = kit_upstream.GitHub(FakeApi())
        assert source.kind(BASE, "v0.6.0") == "tag"
        assert source.kind(BASE, "191188075bca") == "commit"
        assert source.kind(BASE, BASE_060) == "commit"

    def test_a_branch_with_a_slash_in_its_name_is_a_branch(self) -> None:
        api = FakeApi()
        api.branches["integration/0.6.1"] = BRANCH_OLD
        assert kit_upstream.GitHub(api).kind(BASE, "integration/0.6.1") == "branch"

    def test_a_moved_branch_does_not_make_the_committed_lock_stale(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_adapter(
                root,
                kit_commit=KIT_BRANCH,
                base_commit=BRANCH_OLD,
                base_ref="glm-long-context",
                base_kind="branch",
                manifest=BRANCH_MANIFEST,
                base_repo="taussoe/TensorFold",
            )
            api = self.api(BRANCH_NEW)
            problems = kit_check.check_recipe(
                root, "mia", recipe_for(KIT_BRANCH), upstream(api)
            )
        assert [p for p in problems if "stale" in p] == []
        assert not any("heads" in call for call in api.calls), api.calls


def recipe_for(kit_commit: str, context: str = "adapters/mia") -> dict[str, Any]:
    return {
        "identity": {"slug": "mia"},
        "provenance": {
            "attribution": ["x"],
            "source_reference": f"https://github.com/{KIT}/tree/{kit_commit}",
        },
        "release": {"version": "0.5.0", "released_at": "2026-10-01"},
        "models": [],
        "execution": {"build": {"context": {"path": context}}},
    }


def write_adapter(
    root: Path,
    *,
    kit_commit: str,
    base_commit: str,
    base_ref: str,
    archive: bytes = b"archive",
    manifest: dict[str, Any] | None = None,
    lock: bool = True,
    dockerfile_commit: str | None = None,
    base_kind: str = "tag",
    base_repo: str = BASE,
    launcher: str = "#!/usr/bin/env python3\n",
) -> Path:

    directory = root / "adapters/mia"
    (directory / "vendor").mkdir(parents=True)
    (directory / "patches").mkdir()
    (directory / "patches/0001-a.patch").write_text("--- a\n+++ b\n")
    (directory / "tensorfold-serve").write_text(launcher)
    (directory / "vendored-upstream.json").write_text(
        json.dumps(manifest if manifest is not None else MANIFEST)
    )
    name = f"tensorfold-{base_commit}.tar.gz"
    (directory / "vendor" / name).write_bytes(archive)
    digest = hashlib.sha256(archive).hexdigest()
    cited = dockerfile_commit or base_commit
    (directory / "Dockerfile").write_text(
        f'LABEL org.opencontainers.image.revision="{cited}" \\\n'
        f'      io.vonk.recipe-patches.source="https://github.com/{KIT}/tree/{kit_commit}"\n'
        f"COPY vendor/{name} /tmp/tensorfold.tar.gz\n"
        f'RUN echo "{digest}  /tmp/tensorfold.tar.gz" | sha256sum -c -\n'
    )
    if lock:
        (directory / "kit-lock.json").write_text(
            kit_lock.lock_text(
                {
                    "dependencies": {
                        "base": {
                            "commit": base_commit,
                            "datasource": "git-ref",
                            "kind": base_kind,
                            "ref": base_ref,
                            "repo": base_repo,
                        }
                    },
                    "kit": {"commit": kit_commit, "repo": KIT},
                }
            )
        )
    return directory


class LockCheckTests(unittest.TestCase):
    def check(self, root: Path, kit_commit: str) -> list[str]:
        return kit_check.check_recipe(
            root, "mia", recipe_for(kit_commit), upstream(FakeApi())
        )

    def test_a_current_lock_passes_and_costs_one_kit_file_fetch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            write_adapter(
                Path(tmp), kit_commit=KIT_NEW, base_commit=BASE_060, base_ref="v0.6.0"
            )
            api = FakeApi()
            assert (
                kit_check.check_recipe(
                    Path(tmp), "mia", recipe_for(KIT_NEW), upstream(api)
                )
                == []
            )
            assert (
                [c for c in api.calls if "/commits/" in c or "/tags" in c] == []
            )  # no tag lookups: the lock's commit is trusted, the declaration is re-read

    def test_a_kit_that_moved_its_base_makes_the_lock_stale(self) -> None:
        # The recipe's kit pin moved to v1.3 (base v0.6.0); the lock still says v0.5.0.
        with tempfile.TemporaryDirectory() as tmp:
            write_adapter(
                Path(tmp), kit_commit=KIT_OLD, base_commit=BASE_050, base_ref="v0.5.0"
            )
            problems = self.check(Path(tmp), KIT_NEW)
        assert any("kit-lock.json is stale" in p for p in problems), problems
        assert any("tools/recipes-cli kit-pins lock mia" in p for p in problems)

    def test_a_hand_authored_pin_beside_the_declaration_is_rejected(self) -> None:
        manifest = dict(MANIFEST, source={"repo": BASE, "commit": BASE_050})
        with tempfile.TemporaryDirectory() as tmp:
            write_adapter(
                Path(tmp),
                kit_commit=KIT_NEW,
                base_commit=BASE_060,
                base_ref="v0.6.0",
                manifest=manifest,
            )
            problems = self.check(Path(tmp), KIT_NEW)
        assert any("hand-authored 'source' pin" in p for p in problems), problems

    def test_a_label_naming_the_kit_names_its_locked_commit(self) -> None:
        def label(revision: str, *before: str) -> str:
            source = f'org.opencontainers.image.source="https://github.com/{KIT}"'
            line = f'LABEL {source} org.opencontainers.image.revision="{revision}"'
            return "\n".join([*before, line])

        for text, passes in (
            (label(KIT_NEW), True),
            (label("${KIT}", f"ARG KIT={KIT_NEW}"), True),
            (label(KIT_OLD), False),
            (label(KIT_OLD, f"# moved to {KIT_NEW}"), False),
            (label(KIT_OLD, "COPY kit-lock.json /"), False),
            (label("${KIT}", "ARG KIT", "COPY kit-lock.json /"), True),
            (label(KIT_OLD).replace(KIT, "someone/else"), True),
        ):
            with tempfile.TemporaryDirectory() as tmp:
                (Path(tmp) / "Dockerfile").write_text(f"FROM x\n{text}\n")
                found = kit_consumers.kit_label(Path(tmp), KIT, KIT_NEW, [])
                # An engine the kit pins in its own repository may be what is labelled.
                engine = kit_model.Pin("engine", KIT, "v1", KIT_OLD, "")
                own_engine = kit_consumers.kit_label(Path(tmp), KIT, KIT_NEW, [engine])
            assert (found == []) is passes, text
            assert own_engine == [], text

    def test_consumers_must_follow_the_lock(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            write_adapter(
                Path(tmp),
                kit_commit=KIT_NEW,
                base_commit=BASE_060,
                base_ref="v0.6.0",
                dockerfile_commit=BASE_050,
            )
            problems = self.check(Path(tmp), KIT_NEW)
        assert any("image revision label" in p for p in problems), problems
        with tempfile.TemporaryDirectory() as tmp:
            directory = write_adapter(
                Path(tmp), kit_commit=KIT_NEW, base_commit=BASE_060, base_ref="v0.6.0"
            )
            (directory / "vendor" / f"tensorfold-{BASE_060}.tar.gz").write_bytes(
                b"edited"
            )
            problems = self.check(Path(tmp), KIT_NEW)
        assert any("does not verify" in p for p in problems), problems

    def test_every_git_ref_dependency_is_named_by_the_dockerfile(self) -> None:
        pin = kit_model.Pin("engine", "acme/engine", "v1", BASE_060, "2026-01-01")
        with tempfile.TemporaryDirectory() as tmp:
            adapter = Path(tmp)
            (adapter / "Dockerfile").write_text(f"ARG ENGINE={BASE_050}\n")
            problems = kit_consumers.consumers(adapter, adapter, {}, declaration(), pin)
            assert any(BASE_060 in p for p in problems), problems
            (adapter / "Dockerfile").write_text(f"ARG ENGINE={BASE_060}\n")
            assert (
                kit_consumers.consumers(adapter, adapter, {}, declaration(), pin) == []
            )
            # a Dockerfile that copies the lock reads the commit from it: it cannot drift
            (adapter / "Dockerfile").write_text(
                "COPY kit-lock.json /opt/build/kit-lock.json\n"
            )
            assert (
                kit_consumers.consumers(adapter, adapter, {}, declaration(), pin) == []
            )

    def test_a_missing_lock_is_named(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            write_adapter(
                Path(tmp),
                kit_commit=KIT_NEW,
                base_commit=BASE_060,
                base_ref="v0.6.0",
                lock=False,
            )
            assert any("no kit-lock.json" in p for p in self.check(Path(tmp), KIT_NEW))

    def test_a_recipe_without_a_declaration_is_not_checked(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            write_adapter(
                Path(tmp),
                kit_commit=KIT_NEW,
                base_commit=BASE_060,
                base_ref="v0.6.0",
                manifest={"source": {"repo": BASE, "commit": BASE_060}},
                lock=False,
            )
            assert self.check(Path(tmp), KIT_NEW) == []


class WithdrawnKitTests(unittest.TestCase):
    """A creator deleted the kit repository: the marked recipe keeps its committed lock."""

    GONE = "d" * 40

    def adapter(
        self, root: Path, *, marked: bool, built_from: str = "e" * 64
    ) -> dict[str, Any]:
        directory = root / "adapters/mia"
        directory.mkdir(parents=True)
        image = {
            "datasource": "oci-image",
            "file": "Dockerfile.production",
            "pattern": r"^ARG BASE=ghcr\.io/creator/image@(?P<version>sha256:[0-9a-f]{64})$",
            "repo": "ghcr.io/creator/image",
        }
        source: dict[str, str] = {"repo": KIT, "commit": self.GONE}
        if marked:
            source["unverified"] = vendored.unverified_mark(KIT, self.GONE)
        (directory / "vendored-upstream.json").write_text(
            json.dumps({"kit": {"dependencies": {"image": image}}, "source": source})
        )
        digest = "sha256:" + "e" * 64
        (directory / "kit-lock.json").write_text(
            kit_lock.lock_text(
                {
                    "dependencies": {
                        "image": {
                            "datasource": "oci-image",
                            "digest": digest,
                            "kind": "digest",
                            "ref": digest,
                            "repo": "ghcr.io/creator/image",
                        }
                    },
                    "kit": {"commit": self.GONE, "repo": KIT},
                }
            )
        )
        (directory / "Dockerfile").write_text(
            f"FROM ghcr.io/creator/image@sha256:{built_from}\n"
        )
        return recipe_for(self.GONE)

    def problems(
        self, marked: bool, built_from: str = "e" * 64
    ) -> tuple[list[str], list[str]]:
        scanned: list[str] = []

        def images(repo: str, commit: str, scope: str) -> list[Any]:
            scanned.append(commit)
            raise kit_model.KitError(f"cannot scan {repo}@{commit}") from HTTPError(
                "https://codeload.github.com", 404, "Not Found", Message(), None
            )

        with tempfile.TemporaryDirectory() as tmp:
            recipe = self.adapter(Path(tmp), marked=marked, built_from=built_from)
            source = kit_upstream.Upstream(
                kit_upstream.GitHub(FakeApi()), images=images
            )
            problems = kit_check.check_recipe(
                Path(tmp), "mia", recipe, source
            ) + kit_check.check_images(Path(tmp), {"mia": recipe}, source)
        return problems, scanned

    def test_an_unreadable_provider_is_a_notice_not_a_problem(self) -> None:
        def busy(*_: Any) -> Any:
            raise UpstreamBusy("rate limited")

        def down(_path: str) -> Any:
            raise OSError("connection reset")

        notices: list[str] = []
        with tempfile.TemporaryDirectory() as tmp:
            recipe = self.adapter(Path(tmp), marked=False)
            manifest = Path(tmp) / "adapters/mia" / kit_model.MANIFEST
            document = json.loads(manifest.read_text())
            dependencies = document["kit"]["dependencies"]
            dependencies["extra"] = dict(dependencies["image"])
            manifest.write_text(json.dumps(document))
            source = kit_upstream.Upstream(kit_upstream.GitHub(down), images=busy)
            problems = kit_check.check_recipe(
                Path(tmp), "mia", recipe, source, notices.append
            )
            scan = kit_check.check_images(
                Path(tmp), {"mia": recipe}, source, notice=notices.append
            )
        assert scan == []
        assert len(notices) == 2
        assert [p for p in problems if "lacks 'extra'" in p], (
            problems
        )  # lock still binds

    def test_the_marked_kit_is_not_re_read(self) -> None:
        assert self.problems(marked=True) == ([], [])

    def test_the_lock_still_binds_a_marked_recipe(self) -> None:
        problems, _ = self.problems(marked=True, built_from="f" * 64)
        assert problems, "a Dockerfile that left the lock must still fail"

    def test_an_unmarked_deleted_kit_still_fails_with_evidence(self) -> None:
        problems, _ = self.problems(marked=False)
        assert any("cannot read" in p for p in problems), problems
        assert any("cannot scan" in p for p in problems), problems


class ApplyLockTests(unittest.TestCase):
    def test_moving_the_kit_moves_the_lock_the_archive_and_the_dockerfile(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            directory = write_adapter(
                root,
                kit_commit=KIT_OLD,
                base_commit=BASE_050,
                base_ref="v0.5.0",
                manifest=dict(MANIFEST, source={"repo": BASE, "commit": BASE_050}),
                lock=False,
            )
            fetched: list[tuple[str, str]] = []

            def fetch(repo: str, commit: str) -> bytes:
                fetched.append((repo, commit))
                return b"new archive"

            declared: list[tuple[str, str]] = []
            (root / "adapter-sources.json").write_text(
                json.dumps(
                    {
                        "mirror": "https://github.com/o/r/releases/download/t/",
                        "sources": {},
                    }
                )
            )
            changed = kit_write.apply_lock(
                root,
                "mia",
                recipe_for(KIT_NEW),
                upstream(FakeApi()),
                fetch,
                lambda _root, archive, origin: (
                    declared.append((archive.name, origin))
                    or hashlib.sha256(b"new archive").hexdigest()
                ),
            )
            assert fetched == [(BASE, BASE_060)]
            assert declared == [
                (
                    f"tensorfold-{BASE_060}.tar.gz",
                    f"https://codeload.github.com/{BASE}/tar.gz/{BASE_060}",
                )
            ]
            assert any(c.startswith("kit-lock.json") for c in changed)
            lock = json.loads((directory / "kit-lock.json").read_text())
            assert lock["dependencies"]["base"]["commit"] == BASE_060
            assert "source" not in json.loads(
                (directory / "vendored-upstream.json").read_text()
            )
            assert [p.name for p in (directory / "vendor").iterdir()] == [
                f"tensorfold-{BASE_060}.tar.gz"
            ]
            text = (directory / "Dockerfile").read_text()
            assert BASE_050 not in text
            assert KIT_OLD not in text
            assert KIT_NEW in text
            # the result is exactly what the lock check asks for, and a second run is a no-op
            assert (
                kit_check.check_recipe(
                    root, "mia", recipe_for(KIT_NEW), upstream(FakeApi())
                )
                == []
            )
            assert (
                kit_write.apply_lock(
                    root, "mia", recipe_for(KIT_NEW), upstream(FakeApi()), fetch
                )
                == []
            )
            assert len(fetched) == 1

    def test_the_manifest_reader_of_the_base_follows_the_lock(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            directory = write_adapter(
                Path(tmp), kit_commit=KIT_NEW, base_commit=BASE_060, base_ref="v0.6.0"
            )
            manifest = json.loads((directory / "vendored-upstream.json").read_text())
            assert vendored._source(
                directory, VendoredManifest.model_validate(manifest)
            ) == (BASE, BASE_060)
            (directory / "kit-lock.json").unlink()
            assert (
                vendored._source(directory, VendoredManifest.model_validate(manifest))
                is None
            )

    def test_a_failed_mirror_upload_removes_the_archive_and_a_rerun_declares_it(
        self,
    ) -> None:

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            directory = write_adapter(
                root,
                kit_commit=KIT_OLD,
                base_commit=BASE_050,
                base_ref="v0.5.0",
                manifest=dict(MANIFEST, source={"repo": BASE, "commit": BASE_050}),
                lock=False,
            )
            sha256 = hashlib.sha256(b"new archive").hexdigest()
            name = f"tensorfold-{BASE_060}.tar.gz"
            (root / "adapter-sources.json").write_text(
                json.dumps(
                    {
                        "mirror": "https://github.com/o/r/releases/download/t/",
                        "sources": {},
                    }
                )
            )
            uploads = [AdapterSourceError("upload failed")]

            def add(paths: list[str], *, root: Path, origin: str) -> None:
                if uploads:
                    raise uploads.pop()
                (root / "adapter-sources.json").write_text(
                    json.dumps(
                        {
                            "mirror": "https://github.com/o/r/releases/download/t/",
                            "sources": {
                                sha256: {
                                    "size_bytes": 11,
                                    "origin": origin,
                                    "paths": paths,
                                }
                            },
                        }
                    )
                )

            def lock() -> list[str]:
                return kit_write.apply_lock(
                    root,
                    "mia",
                    recipe_for(KIT_NEW),
                    upstream(FakeApi()),
                    lambda repo, commit: b"new archive",
                )

            with patch.object(adapter_mirror, "add", add):
                with pytest.raises(
                    kit_model.KitError,
                    match=r"upload failed.*rerun `tools/recipes-cli kit-pins lock",
                ):
                    lock()
                assert not (directory / "vendor" / name).exists()
                lock()  # the rerun fetches again and declares the archive
            assert (directory / "vendor" / name).is_file()
            assert (directory / "vendor" / name).relative_to(
                root
            ).as_posix() in json.loads((root / "adapter-sources.json").read_text())[
                "sources"
            ][sha256]["paths"]

    def test_apply_lock_uses_declared_archive_digests_without_rehashing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            directory = write_adapter(
                root,
                kit_commit=KIT_OLD,
                base_commit=BASE_050,
                base_ref="v0.5.0",
                manifest=dict(MANIFEST, source={"repo": BASE, "commit": BASE_050}),
                lock=False,
            )
            old_path = directory / "vendor" / f"tensorfold-{BASE_050}.tar.gz"
            old_rel = old_path.relative_to(root).as_posix()
            old_sha = hashlib.sha256(old_path.read_bytes()).hexdigest()
            new_path = directory / "vendor" / f"tensorfold-{BASE_060}.tar.gz"
            new_rel = new_path.relative_to(root).as_posix()
            new_bytes = b"new archive"
            new_sha = hashlib.sha256(new_bytes).hexdigest()
            # Pre-populate the target archive on disk so apply_lock picks it without fetching,
            # then corrupt both files: the declared digests in adapter-sources.json must win.
            corrupt = b"corrupted-not-rehashed"
            corrupt_sha = hashlib.sha256(corrupt).hexdigest()
            old_path.write_bytes(corrupt)
            new_path.write_bytes(corrupt)
            (root / "adapter-sources.json").write_text(
                json.dumps(
                    {
                        "mirror": "https://github.com/o/r/releases/download/t/",
                        "sources": {
                            old_sha: {
                                "size_bytes": len(b"archive"),
                                "origin": f"https://codeload.github.com/{BASE}/tar.gz/{BASE_050}",
                                "paths": [old_rel],
                            },
                            new_sha: {
                                "size_bytes": len(new_bytes),
                                "origin": f"https://codeload.github.com/{BASE}/tar.gz/{BASE_060}",
                                "paths": [new_rel],
                            },
                        },
                    }
                )
            )
            fetched: list[tuple[str, str]] = []
            kit_write.apply_lock(
                root,
                "mia",
                recipe_for(KIT_NEW),
                upstream(FakeApi()),
                lambda repo, commit: fetched.append((repo, commit)) or b"",
            )
            assert fetched == []
            text = (directory / "Dockerfile").read_text()
            assert old_sha not in text
            assert corrupt_sha not in text
            assert new_sha in text

    def test_check_recipe_uses_declared_archive_digest_without_rehashing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            directory = write_adapter(
                root,
                kit_commit=KIT_NEW,
                base_commit=BASE_060,
                base_ref="v0.6.0",
            )
            archive_path = directory / "vendor" / f"tensorfold-{BASE_060}.tar.gz"
            archive_rel = archive_path.relative_to(root).as_posix()
            declared_sha = hashlib.sha256(archive_path.read_bytes()).hexdigest()
            archive_path.write_bytes(b"corrupted-not-rehashed")
            (root / "adapter-sources.json").write_text(
                json.dumps(
                    {
                        "mirror": "https://github.com/o/r/releases/download/t/",
                        "sources": {
                            declared_sha: {
                                "size_bytes": len(b"archive"),
                                "origin": f"https://codeload.github.com/{BASE}/tar.gz/{BASE_060}",
                                "paths": [archive_rel],
                            }
                        },
                    }
                )
            )
            assert (
                kit_check.check_recipe(
                    root, "mia", recipe_for(KIT_NEW), upstream(FakeApi())
                )
                == []
            )


def comparison(*names: str, status: str = "ahead", truncated: bool = False) -> Any:
    return refresh_model.Comparison(
        status,
        [],
        [{"filename": n, "status": "modified"} for n in names],
        truncated,
        "u",
    )


class KitChangeClassificationTests(unittest.TestCase):
    def judge(
        self, *names: str, mirrored: frozenset[str] = frozenset(), **kwargs: Any
    ) -> list[str]:
        return refresh_classification.classify_changes(
            comparison(*names, **kwargs),
            patched=set(),
            vendor_problems=[],
            used_changes=None,
            mirrored=mirrored,
        )

    def test_docs_and_new_client_helpers_are_not_runtime(self) -> None:
        assert (
            self.judge(
                "README.md",
                "CHANGELOG.md",
                "CREDITS.md",
                "NOTICE",
                "tools/end_of_turn.py",
            )
            == []
        )

    def test_patches_launch_scripts_and_configuration_are_runtime(self) -> None:
        for name in (
            "patches/0054-new.patch",
            "scripts/config.sh",
            "start.sh",
            "scripts/nodes.sh",
            "Dockerfile",
            "config.yaml",
        ):
            with self.subTest(name=name):
                assert self.judge(name)

    def test_a_file_the_adapter_copies_is_runtime_whatever_it_is_called(self) -> None:
        assert self.judge("tools/data.bin") == []
        assert self.judge("tools/data.bin", mirrored=frozenset({"tools/data.bin"}))

    def test_truncated_or_diverged_comparisons_are_not_trusted(self) -> None:
        assert self.judge("README.md", truncated=True)
        assert self.judge("README.md", status="diverged")


def kit_catalog(root: Path, kit_commit: str, **adapter: Any) -> Any:
    write_adapter(root, kit_commit=kit_commit, **adapter)
    recipe = recipe_for(kit_commit)
    return refresh_catalog_view.Catalog(root, recipes={"mia": recipe})


def assessor_for(catalog: Any, api: FakeApi, kit_head: str) -> Any:
    assessor = refresh_assessment.Assessor(catalog, api, None, {})  # pyright: ignore[reportArgumentType]
    assessor.targets[("github", KIT.lower())] = refresh_model.Target(
        "github",
        KIT,
        kit_head,
        "2026-10-02",
        None,
        None,
        "u",
    )

    # the base repository's own newest release must never be consulted as a pin
    def refuse(provider: str, repo: str) -> Any:
        raise AssertionError(f"{repo} was resolved independently")

    original = assessor.target

    def target(provider: str, repo: str) -> Any:
        if repo.lower() == BASE.lower():
            refuse(provider, repo)
        return original(provider, repo)

    assessor.target = target
    return assessor


class AssessmentTests(unittest.TestCase):
    def setUp(self) -> None:
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name)
        self.addCleanup(self.directory.cleanup)

    def assess(
        self,
        kit_pinned: str,
        kit_head: str,
        *,
        base: tuple[str, str],
        files: tuple[str, ...] = (),
    ) -> Any:
        catalog = kit_catalog(
            self.root, kit_pinned, base_commit=base[1], base_ref=base[0]
        )
        api = FakeApi()
        api.compare[(kit_pinned, kit_head)] = {
            "status": "ahead",
            "commits": [],
            "files": [{"filename": n, "status": "modified"} for n in files],
            "html_url": "u",
        }
        with patch.object(refresh_items, "pin_is_newer_by_date", return_value=False):
            return assessor_for(catalog, api, kit_head).assess("mia")

    def test_a_current_kit_with_its_declared_base_is_not_drift_even_though_the_base_has_a_newer_release(
        self,
    ) -> None:
        result = self.assess(KIT_NEW, KIT_NEW, base=("v0.6.0", BASE_060))
        assert not result.drifted
        assert any("v0.6.2" in e and "information" in e for e in result.evidence)

    def test_a_busy_provider_for_release_information_is_not_a_failure(self) -> None:
        routed = FakeApi.__call__

        def busy_tags(api: FakeApi, path: str) -> Any:
            if path.split("?", maxsplit=1)[0].endswith("/tags"):
                raise UpstreamBusy("provider returned HTTP 429")
            return routed(api, path)

        with patch.object(FakeApi, "__call__", busy_tags):
            result = self.assess(KIT_NEW, KIT_NEW, base=("v0.6.0", BASE_060))
        assert not result.drifted
        assert not result.unreachable

    def test_the_v050_to_v060_move_is_a_review_naming_the_declared_base(self) -> None:
        result = self.assess(
            KIT_OLD, KIT_NEW, base=("v0.5.0", BASE_050), files=("patches/0002.patch",)
        )
        assert result.drifted
        assert not result.mechanical
        assert [i.kind for i in result.items] == ["source"]  # no adapter candidate
        assert any(
            "kit declares" in r and "v0.6.0" in r and "v0.5.0" in r
            for r in result.reasons
        ), result.reasons
        assert not any("v0.6.2" in r or "0.6.1" in r for r in result.reasons)

    def test_a_moved_engine_names_what_its_version_requires_of_the_launcher(
        self,
    ) -> None:
        def reasons(launcher: str) -> set[str]:
            with (
                tempfile.TemporaryDirectory() as directory,
                patch.object(
                    tensorfold, "version_at", return_value="1.3.8"
                ) as version_at,
            ):
                catalog = kit_catalog(
                    Path(directory),
                    KIT_OLD,
                    base_commit=BASE_050,
                    base_ref="v0.5.0",
                    launcher=launcher,
                )
                document = tensorfold_document(2, slug="mia", context="adapters/mia")
                catalog.recipes["mia"] = document | {
                    k: recipe_for(KIT_OLD)[k] for k in ("provenance", "release")
                }
                api = FakeApi()
                api.compare[(KIT_OLD, KIT_NEW)] = {
                    "status": "ahead",
                    "commits": [],
                    "files": [],
                    "html_url": "u",
                }
                result = assessor_for(catalog, api, KIT_NEW).assess("mia")
                assert version_at.call_args.args[1:] == (BASE, BASE_060)
                return set(result.reasons)

        assert reasons("export TF_RANK_SECRET_FILE\n") < reasons("exec engine\n")

    def test_a_docs_and_tools_only_kit_move_is_mechanical_and_moves_every_citation(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            catalog = kit_catalog(
                root, KIT_NEW, base_commit=BASE_060, base_ref="v0.6.0"
            )
            newer = "5" * 40
            api = FakeApi(dict(CONFIG, **{newer: CONFIG[KIT_NEW]}))
            api.compare[(KIT_NEW, newer)] = {
                "status": "ahead",
                "commits": [],
                "html_url": "u",
                "files": [
                    {"filename": n, "status": "modified"}
                    for n in ("README.md", "tools/end_of_turn.py", "CHANGELOG.md")
                ],
            }
            with patch.object(
                refresh_items, "pin_is_newer_by_date", return_value=False
            ):
                result = assessor_for(catalog, api, newer).assess("mia")
            assert result.mechanical, result.reasons
            assert "adapters/mia/Dockerfile" in result.edits
            assert newer in result.edits["adapters/mia/Dockerfile"].decode()
            assert KIT_NEW not in result.edits["adapters/mia/Dockerfile"].decode()
            lock = json.loads(result.edits["adapters/mia/kit-lock.json"])
            assert lock["kit"]["commit"] == newer
            assert lock["dependencies"]["base"]["commit"] == BASE_060
            recipe = json_document(result.edits["recipes/mia.json"])
            assert recipe["provenance"]["source_reference"].endswith(newer)

    def test_a_kit_move_that_changes_patches_or_launch_configuration_is_a_review(
        self,
    ) -> None:
        for name in ("patches/0054-new.patch", "scripts/config.sh"):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                catalog = kit_catalog(
                    root, KIT_NEW, base_commit=BASE_060, base_ref="v0.6.0"
                )
                newer = "5" * 40
                api = FakeApi(dict(CONFIG, **{newer: CONFIG[KIT_NEW]}))
                api.compare[(KIT_NEW, newer)] = {
                    "status": "ahead",
                    "commits": [],
                    "html_url": "u",
                    "files": [{"filename": name, "status": "modified"}],
                }
                with patch.object(
                    refresh_items, "pin_is_newer_by_date", return_value=False
                ):
                    result = assessor_for(catalog, api, newer).assess("mia")
                assert not result.mechanical
                assert any(name in r for r in result.reasons), result.reasons

    def test_a_file_the_adapter_copies_from_the_kit_is_a_review(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            catalog = kit_catalog(
                root, KIT_NEW, base_commit=BASE_060, base_ref="v0.6.0"
            )
            newer = "5" * 40
            api = FakeApi(dict(CONFIG, **{newer: CONFIG[KIT_NEW]}))
            api.compare[(KIT_NEW, newer)] = {
                "status": "ahead",
                "commits": [],
                "html_url": "u",
                "files": [{"filename": "tensorfold-serve", "status": "modified"}],
            }
            with patch.object(
                refresh_items, "pin_is_newer_by_date", return_value=False
            ):
                result = assessor_for(catalog, api, newer).assess("mia")
            assert any("tensorfold-serve" in r for r in result.reasons), result.reasons

    def test_an_overridden_base_is_reported_not_changed(self) -> None:
        manifest = json.loads(json.dumps(MANIFEST))
        manifest["kit"]["dependencies"]["base"]["override"] = {
            "ref": "v0.6.1",
            "reason": "security fix",
        }
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            catalog = kit_catalog(
                root,
                KIT_NEW,
                base_commit=BASE_061,
                base_ref="v0.6.1",
                manifest=manifest,
            )
            result = assessor_for(catalog, FakeApi(), KIT_NEW).assess("mia")
        assert not result.drifted
        assert any("overridden" in e and "security fix" in e for e in result.evidence)

    def test_a_kit_whose_declaration_stops_matching_is_a_review_not_a_guess(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            catalog = kit_catalog(
                root, KIT_NEW, base_commit=BASE_060, base_ref="v0.6.0"
            )
            newer = "5" * 40
            api = FakeApi(dict(CONFIG, **{newer: "nothing here\n"}))
            api.compare[(KIT_NEW, newer)] = {
                "status": "ahead",
                "commits": [],
                "html_url": "u",
                "files": [],
            }
            with patch.object(
                refresh_items, "pin_is_newer_by_date", return_value=False
            ):
                result = assessor_for(catalog, api, newer).assess("mia")
        assert not result.mechanical
        assert any("cannot be read" in r for r in result.reasons), result.reasons


class BranchAssessmentTests(unittest.TestCase):
    def assess(self, locked: str, head: str) -> Any:
        api = FakeApi(CONFIG_BRANCH)
        api.branches["glm-long-context"] = head
        with tempfile.TemporaryDirectory() as tmp:
            catalog = kit_catalog(
                Path(tmp),
                KIT_BRANCH,
                base_commit=locked,
                base_ref="glm-long-context",
                base_kind="branch",
                manifest=BRANCH_MANIFEST,
                base_repo="taussoe/TensorFold",
            )
            return assessor_for(catalog, api, KIT_BRANCH).assess("mia")

    def test_a_branch_at_its_locked_commit_is_not_drift(self) -> None:
        result = self.assess(BRANCH_OLD, BRANCH_OLD)
        assert not result.drifted

    def test_a_moved_branch_head_is_a_kit_dependency_change_for_review(self) -> None:
        result = self.assess(BRANCH_OLD, BRANCH_NEW)
        assert result.drifted
        assert not result.mechanical
        assert result.items == []
        assert any(
            "branch `glm-long-context`" in r
            and BRANCH_OLD[:12] in r
            and BRANCH_NEW[:12] in r
            for r in result.reasons
        ), result.reasons


class CitedKitTests(unittest.TestCase):
    """A kit that declares nothing but is cited by the adapter is judged all the same."""

    def test_the_cited_kit_is_judged_by_what_changed(self) -> None:
        for names, mechanical in (
            (("README.md", "tools/needle.py"), True),
            (("patches/0001-a.patch",), False),
        ):
            with self.subTest(names=names), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                write_adapter(
                    root,
                    kit_commit=KIT_NEW,
                    base_commit=BASE_060,
                    base_ref="v0.6.0",
                    manifest={"source": {"repo": BASE, "commit": BASE_060}},
                    lock=False,
                )
                catalog = refresh_catalog_view.Catalog(
                    root, recipes={"mia": recipe_for(KIT_NEW)}
                )
                newer = "5" * 40
                api = FakeApi()
                api.compare[(KIT_NEW, newer)] = {
                    "status": "ahead",
                    "commits": [],
                    "html_url": "u",
                    "files": [{"filename": n, "status": "modified"} for n in names],
                }
                assessor = refresh_assessment.Assessor(catalog, api, None, {})  # pyright: ignore[reportArgumentType]
                assessor.targets[("github", KIT.lower())] = refresh_model.Target(
                    "github", KIT, newer, "2026-10-02", None, None, "u"
                )
                assessor.targets[("github", BASE.lower())] = refresh_model.Target(
                    "github", BASE, BASE_060, "2026-10-01", "v0.6.0", "0.6.0", "u"
                )
                with patch.object(
                    refresh_items, "pin_is_newer_by_date", return_value=False
                ):
                    result = assessor.assess("mia")
                assert result.mechanical == mechanical, result.reasons


class ModelPayloadTests(unittest.TestCase):
    def test_a_readme_only_revision_is_not_a_move(self) -> None:
        old = {
            "files": [
                {"path": "model.safetensors", "roles": ["weights"], "sha256": "a" * 64},
                {"path": "README.md", "roles": ["metadata"], "sha256": "b" * 64},
            ]
        }
        same = [
            {"path": "model.safetensors", "roles": ["weights"], "sha256": "a" * 64},
            {"path": "README.md", "roles": ["metadata"], "sha256": "c" * 64},
        ]
        changed = [dict(same[0], sha256="d" * 64), same[1]]
        assert refresh_classification.payload_identical(old, same)
        assert not refresh_classification.payload_identical(old, changed)

    def test_stored_metadata_that_roles_for_calls_payload_is_compared(self) -> None:
        old = {
            "files": [
                {
                    "path": "processor/tokenizer.json",
                    "roles": ["metadata"],
                    "sha256": "a" * 64,
                },
                {"path": "README.md", "roles": ["metadata"], "sha256": "b" * 64},
            ]
        }
        same = [dict(old["files"][0]), dict(old["files"][1], sha256="c" * 64)]
        changed = [dict(old["files"][0], sha256="d" * 64), same[1]]
        assert refresh_classification.payload_identical(old, same)
        assert not refresh_classification.payload_identical(old, changed)

    def test_metadata_needs_both_classifiers(self) -> None:
        assert refresh_classification.is_metadata("README.md", ["metadata"])
        assert not refresh_classification.is_metadata("tokenizer.json", ["metadata"])
        assert not refresh_classification.is_metadata("README.md", ["weights"])

    def test_stored_weights_that_roles_for_calls_metadata_are_compared(self) -> None:

        assert roles_for("model.dat") == ["metadata"]
        old = {
            "files": [{"path": "model.dat", "roles": ["weights"], "sha256": "a" * 64}]
        }
        new = [{"path": "model.dat", "roles": ["metadata"], "sha256": "b" * 64}]
        assert not refresh_classification.payload_identical(old, new)
        new[0]["sha256"] = "a" * 64
        assert refresh_classification.payload_identical(old, new)

    def test_readme_only_revision_with_merges_is_a_noop_and_merges_change_a_move(
        self,
    ) -> None:

        assert roles_for("processor/merges.txt") == ["tokenizer"]
        old = {
            "files": [
                {"path": "model.safetensors", "roles": ["weights"], "sha256": "a" * 64},
                {
                    "path": "processor/merges.txt",
                    "roles": ["tokenizer"],
                    "sha256": "b" * 64,
                },
                {"path": "README.md", "roles": ["metadata"], "sha256": "c" * 64},
            ]
        }

        def new(merges: str, readme: str) -> list[dict[str, object]]:
            # The new side is classified by an older roles_for: merges.txt as metadata.
            return [
                {"path": "model.safetensors", "roles": ["weights"], "sha256": "a" * 64},
                {
                    "path": "processor/merges.txt",
                    "roles": ["metadata"],
                    "sha256": merges,
                },
                {"path": "README.md", "roles": ["metadata"], "sha256": readme},
            ]

        assert refresh_classification.payload_identical(old, new("b" * 64, "d" * 64))
        assert not refresh_classification.payload_identical(
            old, new("e" * 64, "c" * 64)
        )


def issue_assessment(heads: list[str]) -> Any:
    result = refresh_model.Assessment("mia")
    for head in heads:
        result.items.append(
            refresh_model.Item(
                "source",
                "github",
                KIT,
                KIT_OLD,
                refresh_model.Target(
                    "github",
                    KIT,
                    head,
                    "2026-10-02",
                    None,
                    None,
                    "u",
                    committed_at="2026-10-02T10:17:45Z",
                ),
            )
        )
    result.reasons.append("something changed")
    return result


class IssueFreshnessTests(unittest.TestCase):
    def test_the_body_records_the_head_and_its_timestamp(self) -> None:
        body = refresh_render.issue_body(issue_assessment([KIT_NEW]))
        assert f"head `{KIT_NEW[:12]}`, committed 2026-10-02T10:17:45Z" in body
        assert "Upstream moved" not in body

    def test_a_later_run_says_when_upstream_moved_and_keeps_saying_it(self) -> None:
        first = refresh_render.issue_body(issue_assessment([KIT_NEW]))
        second = refresh_render.issue_body(issue_assessment(["5" * 40]), first)
        assert (
            f"> Upstream moved since the last check: {KIT}@{KIT_NEW[:12]} -> {KIT}@{'5' * 12}"
            in second
        )
        third = refresh_render.issue_body(issue_assessment(["5" * 40]), second)
        assert "Upstream moved since the last check" in third
        assert (
            refresh_render.MOVED_LINE.search(third).group(1)  # pyright: ignore[reportOptionalMemberAccess]
            == refresh_render.MOVED_LINE.search(second).group(1)  # pyright: ignore[reportOptionalMemberAccess]
        )

    def test_an_unchanged_upstream_keeps_the_body_stable(self) -> None:
        first = refresh_render.issue_body(issue_assessment([KIT_NEW]))
        assert refresh_render.issue_body(issue_assessment([KIT_NEW]), first) == first


FORK = "tournierjc/TensorFold"
KIT_FORK = "e" * 40
FORK_COMMIT = "f" * 40
FORK_MANIFEST = {
    "kit": {
        "dependencies": {
            "base": {
                "datasource": "git-ref",
                "file": "scripts/config.sh",
                "pattern": r"^ARG TF_REF=(?P<version>[0-9a-f]{7,40})$",
                "repo_pattern": r"^ARG TF_REPO=(?P<repo>\S+)$",
            }
        }
    }
}


class DeclaredRepositoryTests(unittest.TestCase):
    """A kit that declares the repository it builds (a fork) is followed there."""

    def derive(self, text: str, manifest: dict[str, Any] = FORK_MANIFEST) -> Any:
        api = FakeApi({KIT_FORK: text})
        api.branches["integration/0.6.1"] = FORK_COMMIT
        wanted = kit_declarations.declarations(manifest)
        return kit_resolve.derive(KIT, KIT_FORK, wanted, upstream(api))[0]

    def test_the_repository_and_the_ref_are_locked_together(self) -> None:
        pin = self.derive(
            f"ARG TF_REPO=https://github.com/{FORK}.git\nARG TF_REF={FORK_COMMIT}\n"
        )
        assert (pin.repo, pin.ref, pin.kind) == (FORK, FORK_COMMIT, "commit")
        lock = kit_lock.lock_document(KIT, KIT_FORK, [pin])
        assert lock["dependencies"]["base"]["repo"] == FORK

    def test_a_plain_owner_name_is_accepted(self) -> None:
        pin = self.derive(f"ARG TF_REPO={FORK}\nARG TF_REF={FORK_COMMIT}\n")
        assert pin.repo == FORK

    def test_no_or_several_repositories_is_an_error(self) -> None:
        with pytest.raises(kit_model.KitError, match="repo_pattern"):
            self.derive(f"ARG TF_REF={FORK_COMMIT}\n")
        with pytest.raises(kit_model.KitError, match="several repositories"):
            self.derive(
                f"ARG TF_REPO={FORK}\nARG TF_REPO={BASE}\nARG TF_REF={FORK_COMMIT}\n"
            )

    def test_repo_and_repo_pattern_are_exclusive_and_the_group_is_needed(self) -> None:
        both = json.loads(json.dumps(FORK_MANIFEST))
        both["kit"]["dependencies"]["base"]["repo"] = BASE
        with pytest.raises(kit_model.KitError, match="give one"):
            kit_declarations.declarations(both)
        bad = json.loads(json.dumps(FORK_MANIFEST))
        bad["kit"]["dependencies"]["base"]["repo_pattern"] = r"^ARG TF_REPO=\S+$"
        with pytest.raises(kit_model.KitError, match="no .*repo"):
            kit_declarations.declarations(bad)

    def test_a_kit_that_moves_to_another_repository_makes_the_lock_stale(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_adapter(
                root,
                kit_commit=KIT_FORK,
                base_commit=FORK_COMMIT,
                base_ref=FORK_COMMIT,
                base_kind="commit",
                base_repo=BASE,  # the lock still says the old repository
                manifest=FORK_MANIFEST,
            )
            problems = kit_check.check_recipe(
                root,
                "mia",
                recipe_for(KIT_FORK),
                upstream(
                    FakeApi(
                        {
                            KIT_FORK: f"ARG TF_REPO={FORK}\nARG TF_REF={FORK_COMMIT}\n",
                        }
                    )
                ),
            )
        assert any("stale" in p for p in problems), problems


FOLLOWING_RECIPES = {
    "qwen3-8-27b-taussoe-tensorfold-single": ("branch", "glm-long-context"),
    "qwen3-8-flash-next-taussoe-tensorfold-single": (
        "branch",
        "glm-long-context",
    ),
}


class CatalogKitTests(unittest.TestCase):
    """Recipes whose kit declares its base follow the declaration, not the newest tag."""

    def test_each_listed_recipe_declares_and_locks_its_base_without_a_second_pin(
        self,
    ) -> None:
        catalog = refresh_catalog_view.Catalog.load(ROOT)
        for slug, (kind, ref) in FOLLOWING_RECIPES.items():
            with self.subTest(recipe=slug):
                directory = refresh_catalog_view.kit_directory(
                    ROOT, catalog.recipes[slug]
                )
                assert directory is not None  # so consider("adapter") is never asked
                manifest = json.loads(
                    (directory / "vendored-upstream.json").read_text()
                )
                assert "source" not in manifest
                locked = kit_lock.read_lock(directory)["dependencies"]["base"]  # pyright: ignore[reportOptionalSubscript]
                assert locked["kind"] == kind
                assert locked["ref"].startswith(ref), locked
                assert re.search(r"^[0-9a-f]{40}$", locked["commit"])


if __name__ == "__main__":
    unittest.main()


class BusyProviderCliTests(unittest.TestCase):
    """A provider that will not answer is a notice and does not stop the next recipe."""

    def test_a_busy_recipe_is_counted_and_the_next_is_still_checked(self) -> None:

        seen: list[str] = []

        def check(
            _root: Path, recipe_id: str, _recipe: Any, _source: Any, _notice: Any = None
        ) -> list[str]:
            seen.append(recipe_id)
            if recipe_id == "first":
                raise UpstreamBusy("rate limited")
            return ["second: stale"]

        with patch.object(kit_cli, "check_recipe", check):
            failed = sum(
                kit_cli.process("check", name, {}, None)  # pyright: ignore[reportArgumentType]
                for name in ("first", "second")
            )
        assert (seen, failed) == (["first", "second"], 1)

    def test_a_busy_image_scan_is_a_notice_not_a_crash(self) -> None:

        def busy(_source: Any, *_key: str) -> list[dict[str, Any]]:
            raise UpstreamBusy("rate limited")

        notices: list[str] = []

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(kit_check, "kit_images", busy),
        ):
            problems = kit_check.check_images(
                Path(tmp),
                {"mia": recipe_for(KIT_BRANCH)},
                upstream(FakeApi()),
                notice=notices.append,
            )
        assert problems == []
        assert len(notices) == 1

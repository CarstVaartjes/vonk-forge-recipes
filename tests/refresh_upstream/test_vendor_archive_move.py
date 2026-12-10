"""A vendored GitHub archive moves with its pin, and the moved tree builds."""

from __future__ import annotations

import hashlib
import io
import json
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

from refresh_helpers import NEW, OLD

from recipe_tooling.adapter_mirror import documents
from recipe_tooling.adapter_sources import AdapterSources, materialize
from recipe_tooling.checks import build_context_sources as checker
from recipe_tooling.kit_pins.archive import archive_url
from recipe_tooling.refresh_upstream import apply as refresh_apply
from recipe_tooling.refresh_upstream import assessment as refresh_assessment
from recipe_tooling.refresh_upstream import catalog_view as refresh_catalog_view
from recipe_tooling.refresh_upstream import classification as refresh_classification
from recipe_tooling.refresh_upstream import model as refresh_model

REPO = "creator/engine"
MIRROR = "https://github.com/o/r/releases/download/adapter-sources/"
ARCHIVES = {OLD: b"engine at the old commit", NEW: b"engine at the new commit"}


def digest(commit: str) -> str:
    return hashlib.sha256(ARCHIVES[commit]).hexdigest()


@contextmanager
def codeload(url: str):
    """GitHub serves every commit's archive; the mirror has never seen the new one."""
    for commit, data in ARCHIVES.items():
        if url == archive_url(REPO, commit):
            yield io.BytesIO(data)
            return
    raise OSError(f"404 {url}")


def test_a_moved_codeload_archive_is_declared_and_the_tree_builds(
    tmp_path: Path,
) -> None:
    root = tmp_path / "repo"
    adapter = root / "adapters/x"
    adapter.mkdir(parents=True)
    old_path = f"adapters/x/vendor/engine-{OLD}.tar.gz"
    (adapter / "Dockerfile").write_text(
        "FROM scratch\n"
        f'LABEL org.opencontainers.image.source="https://github.com/{REPO}" \\\n'
        f'      org.opencontainers.image.revision="{OLD}"\n'
        f"COPY vendor/engine-{OLD}.tar.gz /tmp/engine.tar.gz\n"
        f'RUN echo "{digest(OLD)}  /tmp/engine.tar.gz" | sha256sum -c -\n'
    )
    sources = AdapterSources.model_validate_json(
        json.dumps(
            {
                "mirror": MIRROR,
                "sources": {
                    digest(OLD): {
                        "size_bytes": len(ARCHIVES[OLD]),
                        "origin": archive_url(REPO, OLD),
                        "paths": [old_path],
                    }
                },
            }
        )
    )
    manifest, ignore = documents(sources, "")
    (root / "adapter-sources.json").write_text(manifest)
    (root / ".gitignore").write_text(ignore)
    (root / old_path).parent.mkdir()
    (root / old_path).write_bytes(ARCHIVES[OLD])
    build = {"context": {"path": "adapters/x"}, "dockerfile": "adapters/x/Dockerfile"}
    (root / "recipes").mkdir()
    (root / "recipes/r.json").write_text(json.dumps({"execution": {"build": build}}))
    catalog = refresh_catalog_view.Catalog(root)
    assessor = refresh_assessment.Assessor(catalog, object(), None, {})  # pyright: ignore[reportArgumentType]
    target = refresh_model.Target("github", REPO, NEW, "2026-12-08", None, None, "u")
    item = refresh_model.Item("source", "github", REPO, OLD, target)
    result = refresh_model.Assessment("r")
    edits: dict[str, bytes | None] = {}

    def fake_digest(repo: str, commit: str) -> tuple[str, int]:
        return digest(commit), len(ARCHIVES[commit])

    with patch.object(refresh_classification, "archive_digest", fake_digest):
        assessor._retarget_adapter(
            refresh_catalog_view.AdapterPin(REPO, OLD, adapter), item, edits, result
        )
    assert result.reasons == []
    refresh_apply.apply_edits(root, edits)

    materialize(root, cache=tmp_path / "cache", opener=codeload, sleep=lambda _: None)

    assert checker.check_recipe(root / "recipes/r.json", root) == []
    dockerfile = (adapter / "Dockerfile").read_text()
    assert f'"{digest(NEW)}  /tmp/engine.tar.gz" | sha256sum -c' in dockerfile
    assert not (root / old_path).exists()  # never committed once undeclared
    assert f"/{old_path}" not in (root / ".gitignore").read_text()


def test_a_trimmed_archive_named_after_the_pin_is_a_review(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    adapter = root / "adapters/x"
    (adapter / "vendor").mkdir(parents=True)
    path = f"adapters/x/vendor/engine-{OLD}.tar.gz"
    (root / path).write_bytes(b"engine without its benchmarks")
    (adapter / "Dockerfile").write_text(
        "FROM scratch\n"
        f'LABEL org.opencontainers.image.revision="{OLD}"\n'
        f"COPY vendor/engine-{OLD}.tar.gz /tmp/engine.tar.gz\n"
    )
    sources = AdapterSources.model_validate_json(
        json.dumps(
            {
                "mirror": MIRROR,
                "sources": {"a" * 64: {"size_bytes": 29, "paths": [path]}},
            }
        )
    )
    (root / "adapter-sources.json").write_text(documents(sources, "")[0])
    catalog = refresh_catalog_view.Catalog(root)
    assessor = refresh_assessment.Assessor(catalog, object(), None, {})  # pyright: ignore[reportArgumentType]
    target = refresh_model.Target("github", REPO, NEW, "2026-12-08", None, None, "u")
    item = refresh_model.Item("source", "github", REPO, OLD, target)
    result = refresh_model.Assessment("r")
    with patch.object(
        refresh_classification,
        "retarget_archive_labels",
        lambda text, _item: (text, False),
    ):
        assessor._retarget_adapter(
            refresh_catalog_view.AdapterPin(REPO, OLD, adapter), item, {}, result
        )
    assert len(result.reasons) == 1
    assert path in result.reasons[0]

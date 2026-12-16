"""The catalog build takes its provenance as arguments and never runs git."""

from __future__ import annotations

import json

from tests.generated_catalog import GIT_MARKER, SOURCE_COMMIT, generated_root


def test_the_session_build_ran_with_a_failing_git_first_on_path() -> None:
    # tests/generated_catalog.py builds every session's catalog with a git stub
    # that fails and leaves this marker, so that build is the proof.
    assert not (generated_root() / GIT_MARKER).exists()
    index = json.loads((generated_root() / "catalog-index.json").read_text())
    assert index["source_commit"] == SOURCE_COMMIT
    assert index["updated_at"] == "1970-01-01T00:00:00Z"

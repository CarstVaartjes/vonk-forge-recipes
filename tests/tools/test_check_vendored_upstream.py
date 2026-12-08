from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from typing import Any

from recipe_tooling import vendored_upstream as checker

COMMIT = "a" * 40
LABELS = (
    'LABEL org.opencontainers.image.source="https://github.com/o/r" \\\n'
    f'      org.opencontainers.image.revision="{COMMIT}"\n'
)


def sha(data: bytes) -> str:
    return checker.git_blob_sha(data)


class VendoredUpstreamTest(unittest.TestCase):
    def _run(
        self,
        upstream: dict[str, bytes],
        local: dict[str, bytes],
        manifest: dict[str, object] | None = None,
        dockerfile: str = "FROM scratch\n" + LABELS,
        complete: bool = True,
        at: str | None = None,
    ):
        tree = checker.Tree({p: sha(b) for p, b in upstream.items()}, complete)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            adapter = root / "adapters/x"
            adapter.mkdir(parents=True)
            (adapter / "Dockerfile").write_text(dockerfile)
            for name, data in local.items():
                target = adapter / name
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(data)
            if manifest is not None:
                (adapter / "vendored-upstream.json").write_text(json.dumps(manifest))
            return checker.check_adapter(adapter, root, lambda _r, _c: tree, at=at)

    def test_an_unreadable_upstream_is_a_note_not_a_problem(self) -> None:
        def down(_repo: str, _commit: str) -> Any:
            raise OSError("connection reset")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            adapter = root / "adapters/x"
            adapter.mkdir(parents=True)
            (adapter / "Dockerfile").write_text("FROM scratch\n" + LABELS)
            report = checker.check_adapter(adapter, root, down, lambda *_: None)
            gone = checker.check_adapter(adapter, root, down, lambda *_: False)
        assert report.problems == []
        assert report.note
        assert gone.problems  # GitHub answers "not there": ours to fix

    def test_identical_vendored_file_passes(self) -> None:
        report = self._run(
            {"p/a.py": b"1"},
            {"p/a.py": b"1", "wrapper.sh": b"w"},
            {"ours": ["wrapper.sh"]},
        )
        assert report.problems == []
        assert report.checked == 1

    def test_drifted_file_names_adapter_and_file(self) -> None:
        report = self._run({"a.py": b"1"}, {"a.py": b"2"}, {"ours": []})
        assert len(report.problems) == 1
        assert "adapters/x: a.py: differs from upstream a.py" in report.problems[0]

    def test_messages_name_the_commit_the_tree_is(self) -> None:
        report = self._run({"a.py": b"1"}, {"a.py": b"2"}, {"ours": []}, at="c" * 40)
        assert report.problems[0].endswith("at " + "c" * 12)
        assert "a" * 12 not in report.problems[0]

    def test_unlisted_platform_file_fails_in_vendoring_adapter(self) -> None:
        report = self._run({"a.py": b"1"}, {"a.py": b"1", "extra.py": b"x"})
        assert len(report.problems) == 1
        assert "extra.py" in report.problems[0]
        assert "not listed under 'ours'" in report.problems[0]

    def test_wrapper_only_adapter_is_reported_not_compared(self) -> None:
        report = self._run({"z.py": b"1"}, {"wrapper.sh": b"w"})
        assert report.problems == []
        assert "no upstream-derived files" in report.note

    def test_identical_but_moved_file_needs_rename_entry(self) -> None:
        report = self._run({"files/a.py": b"1"}, {"a.py": b"1"}, {"ours": []})
        assert "add it to 'renamed'" in report.problems[0]
        fixed = self._run(
            {"files/a.py": b"1"}, {"a.py": b"1"}, {"renamed": {"a.py": "files/a.py"}}
        )
        assert fixed.problems == []

    def test_renamed_and_drifted_file_fails(self) -> None:
        report = self._run(
            {"files/unique_name.py": b"1"}, {"unique_name.py": b"2"}, {"ours": []}
        )
        assert "renamed and drifted" in report.problems[0]

    def test_renamed_dirs_and_provenance_spelling(self) -> None:
        report = self._run(
            {"image-patch/a.py": b"1", "LICENSE": b"L"},
            {"overlays/a.py": b"1", "LICENSE.upstream": b"L"},
            {"renamed_dirs": {"overlays/": "image-patch/"}},
        )
        assert report.problems == []
        assert report.checked == 2

    def test_stale_manifest_entry_fails(self) -> None:
        report = self._run({"a.py": b"1"}, {"a.py": b"1"}, {"ours": ["gone.py"]})
        assert "'gone.py', which is not in the adapter" in report.problems[0]

    def test_adapter_without_pin_is_skipped_with_a_note(self) -> None:
        report = self._run({}, {"a.py": b"1"}, dockerfile="FROM scratch\n")
        assert report.problems == []
        assert "skipped" in report.note

    def test_non_github_source_is_skipped(self) -> None:
        dockerfile = (
            'LABEL org.opencontainers.image.source="https://huggingface.co/o/r" '
            f'org.opencontainers.image.revision="{COMMIT}"\n'
        )
        report = self._run({}, {"a.py": b"1"}, dockerfile=dockerfile)
        assert "skipped" in report.note

    def test_manifest_source_overrides_labels(self) -> None:
        report = self._run(
            {"a.py": b"1"},
            {"a.py": b"1"},
            {"source": {"repo": "o/other", "commit": "b" * 40}},
            dockerfile="FROM scratch\n",
        )
        assert report.source == "o/other@" + "b" * 12
        assert report.problems == []

    def test_ours_directory_prefix(self) -> None:
        report = self._run(
            {"a.py": b"1"}, {"a.py": b"1", "mine/x.py": b"x"}, {"ours": ["mine/"]}
        )
        assert report.problems == []

    def _run_also(
        self,
        other: dict[str, bytes],
        local: dict[str, bytes],
        also: object | None = None,
    ):
        trees = {
            ("o/r", COMMIT): checker.Tree({"a.py": sha(b"1")}, True),
            ("o/other", "b" * 40): checker.Tree(
                {p: sha(b) for p, b in other.items()}, True
            ),
        }
        manifest = {
            "ours": [],
            "also": [{"repo": "o/other", "commit": "b" * 40, "files": ["other/"]}]
            if also is None
            else also,
        }
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            adapter = root / "adapters/x"
            adapter.mkdir(parents=True)
            (adapter / "Dockerfile").write_text("FROM scratch\n" + LABELS)
            (adapter / "vendored-upstream.json").write_text(json.dumps(manifest))
            for name, data in {"a.py": b"1", **local}.items():
                target = adapter / name
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(data)
            return checker.check_adapter(
                adapter, root, lambda repo, commit: trees[(repo, commit)]
            )

    def test_also_source_files_match_their_own_upstream(self) -> None:
        report = self._run_also({"other/b.py": b"2"}, {"other/b.py": b"2"})
        assert report.problems == []
        assert report.checked == 2

    def test_also_source_drift_and_missing_files_fail(self) -> None:
        drifted = self._run_also({"other/b.py": b"2"}, {"other/b.py": b"3"})
        assert (
            "other/b.py: differs from upstream o/other other/b.py at " + "b" * 12
            in drifted.problems[0]
        )
        missing = self._run_also({}, {"other/b.py": b"2"})
        assert "differs from upstream o/other" in missing.problems[0]

    def test_also_prefix_without_files_fails(self) -> None:
        report = self._run_also({}, {})
        assert "'other/', which is not in the adapter" in report.problems[0]

    def test_a_manifest_off_contract_is_one_guard_problem(self) -> None:
        good = {"repo": "o/other", "commit": "b" * 40, "files": ["other/"]}
        cases = {
            "not a list": {"repo": "o/other"},
            "entry not an object": ["o/other"],
            "short commit": [{**good, "commit": "abc"}],
            "files empty": [{**good, "files": []}],
            "files item wrong type": [{**good, "files": [1]}],
        }
        for name, also in cases.items():
            with self.subTest(name):
                report = self._run_also({}, {}, also=also)
                assert len(report.problems) == 1
                assert "vendored-upstream.json is not valid" in report.problems[0]
        misspelt = self._run({"a.py": b"1"}, {"a.py": b"1"}, {"our": ["wrapper.sh"]})
        assert len(misspelt.problems) == 1


if __name__ == "__main__":
    unittest.main()


def test_a_placed_copy_of_the_base_file_is_no_change(tmp_path: Path) -> None:
    placed = tmp_path / "adapters/a/LICENSE"
    placed.parent.mkdir(parents=True)
    placed.write_bytes(b"licence")
    blob = hashlib.sha1(b"blob 7\0licence").hexdigest()  # Git's blob id
    entries = {
        "adapters/a/LICENSE": ("100644", blob),
        "adapters/a/edited": ("100644", blob),  # placed with other bytes below
        "adapters/a/missing": ("100644", blob),  # not placed: judged as changed
    }
    (tmp_path / "adapters/a/edited").write_bytes(b"licence, edited")
    assert checker.moved_out_of_git(tmp_path, entries) == {"adapters/a/LICENSE"}
    placed.chmod(0o755)  # a mode change is a change
    assert checker.moved_out_of_git(tmp_path, entries) == set()

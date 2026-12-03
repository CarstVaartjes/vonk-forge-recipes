"""An added Model display licence id must be SPDX-shaped and a display speed figure attributed; old lines are not judged."""

from __future__ import annotations

import importlib.machinery
import importlib.util
import shutil
import sys
from pathlib import Path

import pytest
from repo_root import ROOT

from recipe_tooling.qualification.documents import model
from vonk_forge_contracts.model import ModelSource

LOADER = importlib.machinery.SourceFileLoader(
    "check_display_licences", str(ROOT / "tools/check-display-licences")
)
SPEC = importlib.util.spec_from_loader(LOADER.name, LOADER)
assert SPEC is not None
guard = importlib.util.module_from_spec(SPEC)
sys.modules[LOADER.name] = guard
LOADER.exec_module(guard)


@pytest.mark.parametrize(
    "value",
    [
        "Apache-2.0",
        "LicenseRef-OpenMDW-1.1",
        "NOASSERTION",
        "LicenseRef-A AND LicenseRef-B",
    ],
)
def test_spdx_ids_licence_refs_and_expressions_pass(value: str) -> None:
    assert guard.valid(value)


@pytest.mark.parametrize(
    "value",
    ["other", "apache-2.0", "LTX-2 Community License Agreement", "LicenseRef-a_b"],
)
def test_unknown_miscased_and_spaced_ids_fail(value: str) -> None:
    assert not guard.valid(value)


def test_only_added_display_model_lines_are_judged(tmp_path: Path) -> None:
    (tmp_path / "display/models").mkdir(parents=True)
    (tmp_path / "display/models/a.json").write_text(
        '{\n  "license": {\n    "spdx": "other",\n    "spdx": "lfm1.0"\n  }\n}\n'
    )
    (tmp_path / "display/recipes").mkdir(parents=True)
    (tmp_path / "display/recipes/b.json").write_text('    "spdx": "other"\n')
    diff = (
        '+++ b/display/models/a.json\n@@ -4,0 +4 @@\n+    "spdx": "lfm1.0"\n'
        '+++ b/display/recipes/b.json\n@@ -0,0 +1 @@\n+    "spdx": "other"\n'
    )
    problems = guard.check(tmp_path, diff)
    assert [p.split(":")[:2] for p in problems] == [["display/models/a.json", "4"]]


@pytest.mark.parametrize(
    "text",
    [
        "It decodes at 45 tok/s.",
        "Runs 26-30 tokens per second.",
        "TTFT p50 246 ms.",
        "Benchmarked here: 45 tok/s.",
        "Measured by the Vonk sweep: 45 tok/s.",
        "2.5x faster than before.",
    ],
)
def test_unattributed_speed_figures_are_rejected(text: str) -> None:
    assert guard.scan_speed(f'  "description": "{text}"\n', {1})


@pytest.mark.parametrize(
    "text",
    [
        "Upstream claims 45 tok/s. Other text.",
        "The creator reports about 30 tokens per second.",
        "A 24 fps video with 48 kHz audio.",
    ],
)
def test_attributed_figures_and_format_rates_pass(text: str) -> None:
    assert not guard.scan_speed(f'  "description": "{text}"\n', {1})


def test_attribution_is_per_sentence_and_only_added_lines_count(tmp_path: Path) -> None:
    (tmp_path / "display/recipes").mkdir(parents=True)
    (tmp_path / "display/recipes/r.json").write_text(
        '"a": "Runs 9 tok/s."\n"b": "Upstream claims 3 tok/s. It does 12 tok/s."\n'
    )
    diff = '+++ b/display/recipes/r.json\n@@ -2,0 +2 @@\n+"b": "x"\n'
    problems = guard.check(tmp_path, diff)
    assert [p.split(":")[:2] for p in problems] == [["display/recipes/r.json", "2"]]


def test_licence_link_must_name_readme_or_a_downloaded_file_at_the_models_revision(
    tmp_path: Path,
) -> None:
    (tmp_path / "models").mkdir()
    shutil.copy(ROOT / "models/bria-rmbg-1-4.json", tmp_path / "models/x.json")
    source = model("x", tmp_path).source
    assert isinstance(source, ModelSource)
    own = f"{source.repository}/blob/{source.revision}"
    urls = [
        f"{own}/README.md",
        f"{own}/MyConfig.py",
        f"{own}/LICENSE",
        f"https://huggingface.co/o/other/blob/{source.revision}/LICENSE",
    ]
    (tmp_path / "display/models").mkdir(parents=True)
    (tmp_path / "display/models/x.json").write_text(
        "".join(f'    "url": "{u}"\n' for u in urls)
    )
    diff = "+++ b/display/models/x.json\n@@ -0,0 +1,4 @@\n"
    problems = guard.check(tmp_path, diff)
    assert [p.split(":")[1] for p in problems] == ["3"]

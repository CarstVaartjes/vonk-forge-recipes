"""New raw reads of Recipe, Model or display JSON fail; contract reads and old lines pass."""

from __future__ import annotations

import subprocess
import sys
import textwrap
from pathlib import Path

from added_diff import added_diff, moved_diff
from repo_root import ROOT

from recipe_tooling.checks import document_reads as guard

RAW_RECIPE = """
import json
def f(s):
    return json.loads((ROOT / "recipes" / f"{s}.json").read_text())["runtime"]
"""
RAW_MODEL = """
import json
def f(base):
    p = base / "models" / "m.json"
    doc = json.loads(p.read_text())
    return doc["identity"]
"""
RAW_PARAMETER = """
from typing import Any
def f(document: dict[str, Any]):
    return document.get("metadata")
"""
RAW_DISPLAY = """
import json
def f():
    return json.load(open("display/recipes/x.json"))
"""
RAW_FORMATTED = """
import json
def f(root, slug):
    return json.load(open(f"{root}/recipes/{slug}.json"))
"""
RAW_JOINED = """
import json
def f(root, slug):
    a = json.load(open(root + "/recipes/x.json"))
    b = json.load(open(str(root) + "/models/" + slug))
    return a, b, json.load(open(root + f"/display/{slug}.json"))
"""
CONTRACT = """
import json
from vonk_forge_contracts import read_recipe
def f(path, recipe):
    parsed = read_recipe(json.loads(path.read_text()))
    return parsed.runtime.engine, recipe.runtime.engine
"""
UNRELATED = """
def f(entry, roles):
    return entry["status"], roles != ["metadata"], {"a": 1}.get("title")
"""
LAUNCHER_COPY = """
def start(tmp_path, launcher):
    models = tmp_path / "models/draft"
    text = launcher.read_text()
    for old, new in (("/models/draft", str(models)),):
        text = text.replace(old, new)
    return text
"""
CONTAINER_READ = """
from pathlib import Path
def f(launcher, cache):
    text = launcher.read_text().replace("/models/draft", "x")
    bundle = cache / ".cache/vonk-forge-recipes/tools"
    return text, (bundle / "features.json").read_text(), open("/models/x/config.json")
"""
PACKAGE_READ = """
def packages(catalog, package_dir):
    for row in catalog["recipes"]:
        payload = (package_dir / row["package"]["path"]).read_bytes()
        yield payload
    for row in catalog.get("recipes", []):
        yield (package_dir / row["package"]["path"]).read_bytes()
"""
RAW_KEYED = """
import json
def f(files):
    return json.loads(files["recipes/a.json"])["runtime"]
"""
OLD_RAW = "import json\nx = json.loads(open('recipes/a.json').read())['runtime']\n"


def _check(tmp_path: Path, files: dict[str, str], old: dict[str, str] | None = None):
    """Judge ``files`` appended to the ``old`` files of the same names."""
    before = old or {}
    after = {
        name: before.get(name, "") + textwrap.dedent(text)
        for name, text in files.items()
    }
    for name, text in after.items():
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(text)
    skipped = {name: len(text.splitlines()) for name, text in before.items()}
    return guard.check(tmp_path, added_diff(after, old_lines=skipped))


def test_added_raw_recipe_read_fails(tmp_path: Path) -> None:
    problems = _check(tmp_path, {"tools/new.py": RAW_RECIPE})
    assert [p.split(":")[1] for p in problems] == ["4", "4"]
    assert "raw load read" in problems[0]
    assert "raw subscript read" in problems[1]


def test_added_raw_model_read_fails(tmp_path: Path) -> None:
    problems = _check(tmp_path, {"spark_sweep/new.py": RAW_MODEL})
    assert any(":5: raw load" in p for p in problems)
    assert any(":6: raw subscript" in p for p in problems)


def test_annotated_document_parameter_fails(tmp_path: Path) -> None:
    problems = _check(tmp_path, {"scripts/new.py": RAW_PARAMETER})
    assert [p.split(":")[1] for p in problems] == ["4"]


def test_added_display_read_fails(tmp_path: Path) -> None:
    problems = _check(tmp_path, {"tests/test_new.py": RAW_DISPLAY})
    assert problems
    assert all(":4: raw load" in p for p in problems)


def test_a_formatted_document_path_fails(tmp_path: Path) -> None:
    assert _check(tmp_path, {"tools/new.py": RAW_FORMATTED})


def test_a_concatenated_document_path_fails(tmp_path: Path) -> None:
    problems = _check(tmp_path, {"tools/new.py": RAW_JOINED})
    assert {p.split(":")[1] for p in problems} == {"4", "5", "6"}


def test_a_path_valued_key_is_a_document_read(tmp_path: Path) -> None:
    problems = _check(tmp_path, {"tools/new.py": RAW_KEYED})
    assert any(":4: raw load" in p for p in problems)


def test_extensionless_python_tool_is_checked(tmp_path: Path) -> None:
    problems = _check(
        tmp_path, {"tools/new-tool": "#!/usr/bin/env python3" + RAW_RECIPE}
    )
    assert problems


def test_contract_reads_and_unrelated_subscripts_pass(tmp_path: Path) -> None:
    files = {"tools/ok.py": CONTRACT, "tools/other.py": UNRELATED}
    assert _check(tmp_path, files) == []


def test_a_reassigned_name_is_no_document_read(
    tmp_path: Path,
) -> None:
    """A launcher read whose text a test rewrites for ``/models/draft`` reads no document:
    the name the read is assigned to is not read there."""
    assert _check(tmp_path, {"tests/test_launcher.py": LAUNCHER_COPY}) == []


def test_a_container_path_or_a_longer_name_is_no_document_path(tmp_path: Path) -> None:
    assert _check(tmp_path, {"tests/test_launcher.py": CONTAINER_READ}) == []


def test_a_key_of_a_built_index_is_no_document_path(tmp_path: Path) -> None:
    """``catalog["recipes"]`` is a key of a loaded index, not a path under ``recipes/``."""
    assert _check(tmp_path, {"tests/test_packages.py": PACKAGE_READ}) == []


def test_exempt_paths_pass(tmp_path: Path) -> None:
    files = {
        "src/recipe_tooling/qualification/documents.py": RAW_RECIPE,
        "tests/documents.py": RAW_MODEL,
        "adapters/x/a.py": RAW_RECIPE,
        "contracts/src/vonk_forge_contracts/r.py": RAW_RECIPE,
    }
    assert _check(tmp_path, files) == []


def test_unchanged_raw_reads_pass_and_only_added_lines_count(tmp_path: Path) -> None:
    old = {"tools/old.py": OLD_RAW}
    assert _check(tmp_path, {"tools/old.py": "y = 1\n"}, old) == []


def test_cli_reads_the_diff_from_stdin_and_exits_one_on_a_hit(tmp_path: Path) -> None:
    text = textwrap.dedent(RAW_RECIPE)
    (tmp_path / "tools").mkdir()
    (tmp_path / "tools/new.py").write_text(text)
    run = subprocess.run(
        [
            sys.executable,
            str(ROOT / "tools/recipes-cli"),
            "check-document-reads",
            "--diff",
            "-",
            "--root",
            str(tmp_path),
        ],
        input=added_diff({"tools/new.py": text}),
        capture_output=True,
        text=True,
        check=False,
    )
    assert run.returncode == 1
    assert "tools/new.py:4" in run.stdout


def test_a_deleted_launcher_moved_into_a_module_is_no_new_read(tmp_path: Path) -> None:
    body = textwrap.dedent(RAW_RECIPE)
    diff = moved_diff(tmp_path, "tools/old-tool", "src/moved.py", body)
    assert guard.check(tmp_path, diff) == []

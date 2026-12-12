"""The sweep writes status.html next to status.json, in public/ for the tailnet."""

from __future__ import annotations

import json
import re
from pathlib import Path

from sweep_fakes import FakeModel, FakeRecipe, make_sweep

from spark_sweep.report import write_status
from spark_sweep.status_page import PLACEHOLDER, render_status_page

DIGEST = "d" * 64


def page_data(page: str) -> dict:
    blob = re.search(
        r'<script type="application/json" id="data">(.*?)</script>', page, re.DOTALL
    )
    assert blob
    return json.loads(blob.group(1))


def test_the_page_renders_one_row_per_qualified_recipe(tmp_path: Path) -> None:
    status = {
        "qualification": {
            "vonk-forge/a-vllm-single": {"status": "Working"},
            "vonk-forge/b-sglang-dual": {"status": "Untested"},
        },
        "lanes": {
            "spark-1": [{"recipe": "vonk-forge/b-sglang-dual", "phase": "start"}]
        },
        "queue": [{"recipe": "vonk-forge/a-vllm-single"}],
    }
    data = page_data(render_status_page(status, root=tmp_path))
    rows = {row["slug"]: row for row in data["rows"]}
    assert set(rows) == {"a-vllm-single", "b-sglang-dual"}
    assert rows["b-sglang-dual"]["sparks"] == 2
    assert rows["b-sglang-dual"]["status"] != "Untested"  # on a lane: testing now
    assert data["queue"] == ["a-vllm-single"]


def test_write_status_puts_both_files_in_public(tmp_path: Path) -> None:
    recipes = [FakeRecipe("a", (DIGEST,), content="a" * 64, local="cached")]
    sweep, _, _ = make_sweep(tmp_path, recipes, [FakeModel("m1")])
    write_status(sweep)
    public = tmp_path / "public"
    assert (public / "status.json").read_text() == (
        tmp_path / "status.json"
    ).read_text()
    page = (public / "status.html").read_text()
    assert PLACEHOLDER not in page
    assert page_data(page)["rows"] is not None

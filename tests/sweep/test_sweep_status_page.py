"""The sweep writes status.html next to status.json, in public/ for the tailnet."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from sweep_fakes import FakeModel, FakeRecipe, make_sweep

from spark_sweep.report import write_status
from spark_sweep.status_page import PLACEHOLDER
from vonk_forge_contracts import QualificationStatus

DIGEST = "d" * 64


def page_data(page: str) -> dict[str, Any]:
    blob = re.search(
        r'<script type="application/json" id="data">(.*?)</script>', page, re.DOTALL
    )
    assert blob
    return json.loads(blob.group(1))


def test_status_html_follows_the_listing(tmp_path: Path) -> None:
    recipes = [
        FakeRecipe("a", (DIGEST,), content="a" * 64, local="cached"),
        FakeRecipe("b", (DIGEST,), content="b" * 64, local="cached", node_count=2),
    ]
    sweep, _, _ = make_sweep(tmp_path, recipes, [FakeModel(DIGEST)])
    # Before the first listing pass: status.json as before, no page.
    write_status(sweep)
    assert (tmp_path / "status.json").exists()
    assert not (tmp_path / "public" / "status.html").exists()

    sweep.refresh_catalog()
    write_status(sweep)
    public = tmp_path / "public"
    assert (public / "status.json").read_text() == (
        tmp_path / "status.json"
    ).read_text()
    page = (public / "status.html").read_text()
    assert PLACEHOLDER not in page
    data = page_data(page)
    assert set(data["groups"]) == set(QualificationStatus)
    rows = {row["slug"]: row for row in data["rows"]}
    assert set(rows) == {"a", "b"}
    assert rows["b"]["sparks"] == 2

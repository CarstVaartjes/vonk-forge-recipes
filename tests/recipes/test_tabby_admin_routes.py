"""Every TabbyAPI image closes the admin routes that disabled authentication leaves open."""

import ast
import asyncio
import re
import subprocess
import sys
import tarfile
from pathlib import Path
from typing import Any

import pytest
from repo_root import ROOT

ADAPTER = ROOT / "adapters/minicpm/vcruz305-exl3-single"
STEP = ADAPTER / "patch-tabby-admin.py"


class Refused(Exception):
    def __init__(self, status: int, detail: str) -> None:
        super().__init__(detail)
        self.status = status


def _checks(auth: Path) -> dict[str, Any]:
    """The two route checks of an auth.py, with auth disabled as the recipes launch it."""
    tree = ast.parse(auth.read_text())
    tree.body = [
        node
        for node in tree.body
        if isinstance(node, ast.AsyncFunctionDef)
        and node.name in {"check_api_key", "check_admin_key"}
    ]
    loaded: dict[str, Any] = {
        "DISABLE_AUTH": True,
        "Header": lambda default: default,
        "HTTPException": Refused,
    }
    exec(compile(tree, str(auth), "exec"), loaded)  # noqa: S102 - the pinned source
    return loaded


def test_admin_routes_are_refused_and_user_routes_stay_open(tmp_path: Path) -> None:
    auth = tmp_path / "common/auth.py"
    auth.parent.mkdir()
    with tarfile.open(ADAPTER / "vendor/tabby.tar.gz") as bundle:
        name = next(n for n in bundle.getnames() if n.endswith("/common/auth.py"))
        source = bundle.extractfile(name)
        assert source is not None
        auth.write_bytes(source.read())
    step = [sys.executable, str(STEP), str(tmp_path)]
    subprocess.run(step, check=True)

    checks = _checks(auth)
    asyncio.run(checks["check_api_key"]())
    with pytest.raises(Refused) as refused:
        asyncio.run(checks["check_admin_key"](x_admin_key="any"))
    assert refused.value.status == 403
    # Source the step does not know fails the build.
    assert subprocess.run(step, capture_output=True, check=False).returncode != 0


def test_every_tabbyapi_image_runs_the_step() -> None:
    images = {
        path: text
        for path in (ROOT / "adapters").rglob("Dockerfile*")
        if "tabbyapi" in (text := path.read_text()).lower()
    }
    assert images
    run = re.compile(rf"python3? \S*{re.escape(STEP.name)} ")
    assert [path for path, text in images.items() if not run.search(text)] == []

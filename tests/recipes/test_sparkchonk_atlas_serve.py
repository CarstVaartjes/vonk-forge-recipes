"""Enntity's SparkChonk (Atlas) wrapper, run on the recipe's own arguments against a stand-in front end.

``atlas-serve`` runs the creator's ``install/run.py`` with the recipe's mode, context and lanes, and serves the
creator's handler on the Controller's host in place of ``serving.serve()``'s loopback bind. The stand-ins mirror only
the creator interface the wrapper relies on (``serving.ThreadingHTTPServer`` and ``serve``); the image build runs
``atlas-serve --check`` against the real ones.
"""

import importlib.machinery
import importlib.util
import json
import os
import sys
from pathlib import Path

import pytest
from repo_root import ROOT

from recipe_tooling.qualification.documents import recipe

ADAPTER = ROOT / "adapters/mistral/enntity-atlas-sparkchonk"
SLUG = "mistral-5-nano-95b-a7b-preview-enntity-atlas-single"

STAND_IN_SERVING = """
import json, os, sys

class ThreadingHTTPServer:
    def __init__(self, address, handler):
        self.address = address

    def serve_forever(self):
        with open(os.environ["STAND_IN_RECORD"], "w") as record:
            json.dump({"bind": list(self.address), "argv": sys.argv}, record)

def serve(runner):
    ThreadingHTTPServer(BIND, None).serve_forever()
"""

STAND_IN_RUN = """
import types
from serving import serve

if __name__ == "__main__":
    serve(types.SimpleNamespace(args=types.SimpleNamespace(port=int(__import__("sys").argv[-1]))))
"""


def _wrapper(install: Path, bind: str, monkeypatch: pytest.MonkeyPatch):
    install.mkdir()
    (install / "serving.py").write_text(STAND_IN_SERVING.replace("BIND", bind))
    (install / "run.py").write_text(STAND_IN_RUN)
    monkeypatch.delitem(sys.modules, "serving", raising=False)
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setattr(sys, "argv", list(sys.argv))
    loader = importlib.machinery.SourceFileLoader(
        "sparkchonk_atlas_serve", str(ADAPTER / "atlas-serve")
    )
    spec = importlib.util.spec_from_loader(loader.name, loader)
    assert spec is not None
    module = importlib.util.module_from_spec(spec)
    loader.exec_module(module)
    monkeypatch.setattr(module, "INSTALL", str(install))
    return module


def _recipe_argv() -> list[str]:
    """The recipe's arguments as the Controller renders them, plus the bind it adds (canonical.py)."""
    document = recipe(SLUG)
    assert document.runtime.entrypoint == ["/opt/vonk/bin/atlas-serve"]
    rendered: list[str] = []
    for argument in document.runtime.arguments:
        value = (
            getattr(document.settings, argument.setting).value
            if argument.setting
            else argument.value
        )
        rendered += [f"--{argument.name}", str(value)]
    return [*rendered, "--host", "0.0.0.0"]


def test_the_creator_front_end_serves_the_recipe_launch_on_the_platform_bind(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    wrapper = _wrapper(
        tmp_path / "install", '("127.0.0.1", runner.args.port)', monkeypatch
    )
    monkeypatch.setenv("STAND_IN_RECORD", str(tmp_path / "record.json"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.delenv("CUDA_CACHE_PATH", raising=False)
    monkeypatch.setattr(os, "environ", dict(os.environ))
    argv = _recipe_argv()
    wrapper.main(argv)
    record = json.loads((tmp_path / "record.json").read_text())
    assert record["bind"] == ["0.0.0.0", 8893]
    launched = record["argv"]
    assert launched[0] == str(tmp_path / "install/run.py")
    assert (
        launched[launched.index("--context") + 1]
        == argv[argv.index("--max-seq-len") + 1]
    )
    assert launched[launched.index("--lanes") + 1] == argv[argv.index("--lanes") + 1]
    assert launched[launched.index("--mode") + 1] == "spark"
    assert launched[launched.index("--weights") + 1] == "/models"
    assert (tmp_path / "cache/cuda").is_dir()


def test_a_front_end_that_no_longer_binds_loopback_refuses(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    wrapper = _wrapper(
        tmp_path / "install", '("0.0.0.0", runner.args.port)', monkeypatch
    )
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.setattr(os, "environ", dict(os.environ))
    with pytest.raises(SystemExit, match="no longer binds"):
        wrapper.main(_recipe_argv())

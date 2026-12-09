"""Our own tests that live in an adapter directory run here.

pytest does not recurse into ``adapters/`` (most tests there are the creators' and
need their engine image). A test an adapter declares as ours in its
``vendored-upstream.json`` sits next to the wrapper it tests and needs only the
standard library and pytest, so this suite loads each such file by path and runs
every one of its test functions, resolving the pytest fixtures it asks for.
"""

from __future__ import annotations

import importlib.util
import inspect
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest
from repo_root import ROOT

from recipe_tooling.vendored_manifest import VendoredManifest


def _our_test_sources() -> list[Path]:
    sources: list[Path] = []
    for path in sorted((ROOT / "adapters").rglob("vendored-upstream.json")):
        manifest = VendoredManifest.model_validate_json(path.read_text("utf-8"))
        sources += [
            path.parent / name
            for name in manifest.ours
            if Path(name).name.startswith("test_") and name.endswith(".py")
        ]
    return sources


def _test_functions() -> Iterator[object]:
    for source in _our_test_sources():
        adapter = source.parent.relative_to(ROOT / "adapters").as_posix()
        spec = importlib.util.spec_from_file_location(
            f"adapter_source_{adapter.replace('/', '_').replace('-', '_')}", source
        )
        assert spec
        assert spec.loader
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        for name, function in inspect.getmembers(module, inspect.isfunction):
            if name.startswith("test_") and function.__module__ == module.__name__:
                yield pytest.param(function, id=f"{adapter}::{name}")


CASES = list(_test_functions())


def test_the_adapters_declare_test_sources() -> None:
    assert CASES


@pytest.mark.parametrize("test", CASES)
def test_adapter_source_test_passes(
    test: Callable[..., object], request: pytest.FixtureRequest
) -> None:
    fixtures = inspect.signature(test).parameters
    test(**{name: request.getfixturevalue(name) for name in fixtures})

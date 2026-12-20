"""Enntity's SparkGlimmer (Atlas) wrapper: the recipe's own arguments become the kit's `spark serve` command line."""

import importlib.machinery
import importlib.util
from pathlib import Path

import pytest
from repo_root import ROOT

from recipe_tooling.qualification.documents import recipe

ADAPTER = ROOT / "adapters/llm/enntity-atlas-sparkglimmer"
SLUG = "muse-glimmer-1-5-30b-nvfp4-enntity-atlas-single"


def _wrapper():
    loader = importlib.machinery.SourceFileLoader(
        "sparkglimmer_atlas_serve", str(ADAPTER / "atlas-serve")
    )
    spec = importlib.util.spec_from_loader(loader.name, loader)
    assert spec is not None
    module = importlib.util.module_from_spec(spec)
    loader.exec_module(module)
    return module


def _recipe_argv() -> list[str]:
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


def test_the_recipe_launch_is_the_kits_spark_serve_on_the_platform_bind(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    wrapper = _wrapper()
    launched: list[list[str]] = []
    monkeypatch.setattr(wrapper.os, "chdir", lambda path: None)
    monkeypatch.setattr(wrapper.os, "execv", lambda path, argv: launched.append(argv))
    wrapper.main(_recipe_argv())
    (argv,) = launched
    assert argv[:3] == [wrapper.BINARY, "serve", "/models"]

    def value(flag: str) -> str:
        return argv[argv.index(flag) + 1]

    assert value("--bind") == "0.0.0.0"
    assert value("--port") == "8895"
    assert value("--max-seq-len") == "1048576"
    assert value("--max-num-seqs") == value("--max-batch-size") == "1"
    assert value("--kv-cache-dtype") == "bf16"
    assert "--no-auto-swap" in argv


def test_an_argument_the_wrapper_does_not_place_refuses() -> None:
    with pytest.raises(SystemExit):
        _wrapper().main([*_recipe_argv(), "--gpu-memory-utilization", "0.5"])


def test_check_refuses_a_missing_muse_template_and_passes_when_present(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    wrapper = _wrapper()
    binary = tmp_path / "spark"
    binary.write_text("")
    binary.chmod(0o755)
    template = tmp_path / "muse_glimmer.jinja"
    monkeypatch.setattr(wrapper, "BINARY", str(binary))
    monkeypatch.setattr(wrapper, "TEMPLATE", str(template))
    with pytest.raises(SystemExit):
        wrapper.main(["--check"])
    template.write_text("{{ messages }}")
    wrapper.main(["--check"])

"""Enntity's SparkLing (Atlas) wrapper, run on both recipes' own arguments against stand-ins for the kit's files.

The stand-ins mirror only the creator interface the wrapper relies on: ``serve.py`` (``default_drafter``,
``default_precision``, ``launch`` and ``main``) and ``prepare_sante_draft.py`` (``assemble``, which hard-links the files
it does not change, writes the target's config with one prediction layer, and keeps a view that is already there). The
image build runs ``atlas-serve --check`` against the real ``serve.py``; no test runs the real ``assemble``.
"""

import importlib.machinery
import importlib.util
import json
import os
import sys
import types
from pathlib import Path

import pytest
from repo_root import ROOT

from recipe_tooling.qualification.documents import recipe

WRAPPER = ROOT / "adapters/_shared/sparkling-atlas-serve"
LING = "ling-3-2-air-nvfp4a16-mtp-enntity-atlas-single"
SANTE = "lingsante-3-1-air-vl-nvfp4-mtp-enntity-atlas-single"

STAND_IN_SERVE = """
import json, os
from pathlib import Path

def default_drafter(mode, model, quant):
    return "mtp" if model == "ling-3.2-air" else "ling-mtp"

def default_precision(mode, model, quant):
    return "nvfp4"

def launch(environ, profile):
    window = 131072 if environ["SPARKLING_MODEL"] == "sante-air-vl" else 262144
    env = {**environ, "CUDA_CACHE_PATH": "/atlas-cuda-cache"}
    if environ["SPARKLING_PREFIX_CACHE_GB"] != "0":
        env["ATLAS_KV_NVME_DIR"] = "/prefix-cache/ns/kv"
        env["ATLAS_SSM_TIER_SWAP_DIR"] = "/prefix-cache/ns/ssm"
    argv = ["/usr/local/bin/spark", "serve", f"--model-from-path={environ['MODEL_PATH']}", "--max-num-seqs=8",
            "--max-batch-size=8", f"--max-seq-len={window}", "--bind=127.0.0.1", "--port=1",
            f"--model-name={environ['SERVED_MODEL_NAME']}"]
    if environ["SPARKLING_DISPLAY_CARVEOUT"] != "0":
        argv.insert(1, "display-carveout")
    return argv, env

def main():
    argv, env = launch(os.environ, {})
    assert (Path(env["MODEL_PATH"]) / "config.json").is_file()
    for name in ("ATLAS_KV_NVME_DIR", "ATLAS_SSM_TIER_SWAP_DIR"):
        assert name not in env or os.path.isdir(env[name]), env[name]
    os.execve(argv[0], argv, env)
"""

STAND_IN_PREPARE = """
import json, os

def assemble(target, donor, out):
    config = json.loads((target / "config.json").read_text())
    layers = json.loads((donor / "config.json").read_text())["text_config"]
    if config["text_config"]["num_nextn_predict_layers"] != 0 or layers["num_nextn_predict_layers"] != 1:
        raise ValueError("expected Air-VL NVFP4 and a compatible Ling predictor")
    if out.is_dir():
        return
    out.mkdir(parents=True)
    os.link((target / "weights").resolve(), out / "weights")
    config["text_config"]["num_nextn_predict_layers"] = 1
    (out / "config.json").write_text(json.dumps(config))
"""


def _config(name: str, layers: int) -> str:
    return json.dumps(
        {"name": name, "text_config": {"num_nextn_predict_layers": layers}}
    )


@pytest.fixture
def wrapper(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    kit, models = tmp_path / "kit", tmp_path / "models"
    (kit / "profiles").mkdir(parents=True)
    (kit / "serve.py").write_text(STAND_IN_SERVE)
    (kit / "prepare.py").write_text(STAND_IN_PREPARE)
    (kit / "profiles/default.json").write_text(json.dumps({}))
    for name, layers in (("target", 0), ("drafter", 1)):
        (models / name).mkdir(parents=True)
        (models / name / "config.json").write_text(_config(name, layers))
    (models / "target/weights").write_text("weights")
    execs: list[tuple[list[str], dict[str, str]]] = []
    monkeypatch.setattr(
        os, "execve", lambda path, argv, env: execs.append((argv, dict(env)))
    )
    monkeypatch.setattr(
        os, "environ", {**os.environ, "XDG_CACHE_HOME": str(tmp_path / "cache")}
    )
    monkeypatch.delenv("CUDA_CACHE_PATH", raising=False)
    monkeypatch.setattr(sys, "argv", ["atlas-serve"])
    loader = importlib.machinery.SourceFileLoader("sparkling_atlas_serve", str(WRAPPER))
    spec = importlib.util.spec_from_loader(loader.name, loader)
    assert spec is not None
    module = importlib.util.module_from_spec(spec)
    loader.exec_module(module)
    monkeypatch.setattr(module, "SERVE", kit / "serve.py")
    monkeypatch.setattr(module, "PREPARE", kit / "prepare.py")
    monkeypatch.setattr(module, "TARGET", models / "target")
    monkeypatch.setattr(module, "DRAFTER", models / "drafter")
    return types.SimpleNamespace(
        main=module.main, execs=execs, kit=kit, models=models, cache=tmp_path / "cache"
    )


def _recipe_argv(slug: str) -> list[str]:
    document = recipe(slug)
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


@pytest.mark.parametrize("slug", [LING, SANTE])
def test_the_recipe_serves_its_context_and_concurrency_on_the_platform_bind(
    wrapper, slug: str
) -> None:
    launch = _recipe_argv(slug)
    wrapper.main(launch)
    [(argv, env)] = wrapper.execs
    given = dict(zip(launch[::2], launch[1::2], strict=True))
    assert {
        "--bind=0.0.0.0",
        f"--port={given['--port']}",
        f"--model-name={given['--served-model-name']}",
        f"--max-seq-len={given['--max-seq-len']}",
        f"--max-num-seqs={given['--max-num-seqs']}",
        f"--max-batch-size={given['--max-num-seqs']}",
    } <= set(argv)
    assert "display-carveout" not in argv
    for name in ("CUDA_CACHE_PATH", "ATLAS_KV_NVME_DIR", "ATLAS_SSM_TIER_SWAP_DIR"):
        path = Path(env[name])
        assert path.is_relative_to(wrapper.cache)
        assert path.is_dir()


def test_ling_serves_its_own_checkpoint(wrapper) -> None:
    wrapper.main(_recipe_argv(LING))
    [(_argv, env)] = wrapper.execs
    assert Path(env["MODEL_PATH"]) == wrapper.models / "target"


def test_lingsante_serves_a_fresh_view_over_the_read_only_weights_at_every_start(
    wrapper,
) -> None:
    wrapper.main(_recipe_argv(SANTE))
    view = Path(wrapper.execs[0][1]["MODEL_PATH"])
    (view / "config.json").write_text("left over by an interrupted start")
    wrapper.main(_recipe_argv(SANTE))
    assert Path(wrapper.execs[1][1]["MODEL_PATH"]) == view
    assert (view / "config.json").read_text() == _config("target", 1)
    assert (view / "weights").is_symlink()
    assert (view / "weights").samefile(wrapper.models / "target/weights")
    assert (wrapper.models / "target/config.json").read_text() == _config("target", 0)


def test_a_context_above_what_the_kit_serves_execs_nothing(wrapper) -> None:
    argv = _recipe_argv(SANTE)
    argv[argv.index("--max-seq-len") + 1] = "262144"
    with pytest.raises(SystemExit) as refused:
        wrapper.main(argv)
    assert refused.value.code
    assert wrapper.execs == []


@pytest.mark.parametrize("model", ["ling-3.2-air", "sante-air-vl"])
def test_the_build_check_passes_the_kits_launch_and_fails_its_drift(
    wrapper, model: str
) -> None:
    wrapper.main(["--check", model])
    serve = wrapper.kit / "serve.py"
    serve.write_text(serve.read_text().replace('"--bind=127.0.0.1", ', ""))
    with pytest.raises(SystemExit) as refused:
        wrapper.main(["--check", model])
    assert refused.value.code
    assert wrapper.execs == []

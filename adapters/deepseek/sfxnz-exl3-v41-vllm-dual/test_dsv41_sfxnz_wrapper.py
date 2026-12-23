from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path

ADAPTER = Path(__file__).parent
RECIPE = (
    ADAPTER.parents[2] / "recipes/deepseek-v4-1-flash-exl3-sfxnz-vllm-dual.json"
)


def _wrapper():
    spec = importlib.util.spec_from_file_location(
        "dsv41_wrapper", ADAPTER / "dsv41-vllm-wrapper.py"
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_entrypoint_and_runtime_metadata_are_declared() -> None:
    dockerfile = (ADAPTER / "Dockerfile").read_text()
    assert 'ai.vonkforge.runtime-interface="v1"' in dockerfile
    recipe = json.loads(RECIPE.read_text())
    assert recipe["runtime"]["entrypoint"] == ["/opt/vonk/bin/vllm"]


def test_upstream_patch_directory_is_baked_at_the_bind_mount_paths() -> None:
    dockerfile = (ADAPTER / "Dockerfile").read_text()
    assert "COPY docker/patch /opt/dsv41-patch\n" in dockerfile
    assert (
        "COPY docker/patch/sitecustomize.py /usr/lib/python3.12/sitecustomize.py"
        in dockerfile
    )


def test_switches_rewrite_arguments_like_upstream_run_sh(monkeypatch) -> None:
    wrapper = _wrapper()
    base = [
        "--speculative-config",
        "{}",
        "--compilation-config",
        "{}",
        "--mm-encoder-tp-mode",
        "data",
        "--mm-processor-cache-gb",
        "0.25",
        "--skip-mm-profiling",
        "--block-size",
        "64",
    ]
    for name in ("DSV41_SPECULATION", "ENFORCE_EAGER", "LANGUAGE_MODEL_ONLY"):
        monkeypatch.delenv(name, raising=False)
    untouched = list(base)
    wrapper.apply_switches(untouched, headless=False)
    assert untouched == base

    worker = list(base)
    wrapper.apply_switches(worker, headless=True)
    assert worker == [*base[:6], "--skip-mm-profiling", "--block-size", "64",
                      "--mm-processor-cache-gb", "0"]

    monkeypatch.setenv("DSV41_SPECULATION", "off")
    monkeypatch.setenv("ENFORCE_EAGER", "1")
    monkeypatch.setenv("LANGUAGE_MODEL_ONLY", "1")
    rewritten = list(base)
    wrapper.apply_switches(rewritten, headless=True)
    assert rewritten == [
        "--block-size",
        "64",
        "--enforce-eager",
        "--language-model-only",
    ]


def test_the_build_applies_the_patches_with_the_environment_the_recipe_runs() -> None:
    """The root is read-only: a rewrite that differs from the build's would fail the start."""
    block = re.search(r"RUN env \\\n(.*?)python3 -c", (ADAPTER / "Dockerfile").read_text(), re.DOTALL)
    assert block
    built = dict(re.findall(r"^\s+(\w+)=(\S+) \\$", block.group(1), re.MULTILINE))
    runs = {e["name"]: e["value"] for e in json.loads(RECIPE.read_text())["runtime"]["environment"]}
    assert built and built == {name: runs[name] for name in built}
    assert {name for name in runs if name.startswith("DSV41_")} - set(built) == {
        "DSV41_PATCH_STRICT",  # only ends a start
        "DSV41_SERVE_MODEL",  # only the boot cache's key
    }


def test_the_kv_budget_is_the_same_number_everywhere() -> None:
    """The kit refuses to start when KV_CACHE_MEMORY differs from vLLM's own budget."""
    runtime = json.loads(RECIPE.read_text())["runtime"]
    arguments = {a["name"]: a["value"] for a in runtime["arguments"]}
    environment = {e["name"]: e["value"] for e in runtime["environment"]}
    budget = str(arguments["kv-cache-memory"])
    assert environment["KV_CACHE_MEMORY"] == environment["DSV41_KV_PREALLOC_BYTES"] == budget


def test_the_launcher_derives_what_run_sh_derives(monkeypatch) -> None:
    wrapper = _wrapper()
    for name in ("DSV41_ENGRAM_RMAX", "DSV41_ENGRAM_PREFETCH_CAP", "DSV41_BOOT_RUNTIME_ID"):
        monkeypatch.setenv(name, "")

    def derived(requests: str, *speculation: str) -> tuple[str, str, str]:
        wrapper.derive_environment(["--max-num-seqs", requests, *speculation])
        env = wrapper.os.environ
        return env["DSV41_ENGRAM_RMAX"], env["DSV41_ENGRAM_PREFETCH_CAP"], env["DSV41_BOOT_RUNTIME_ID"]

    five = derived("4", "--speculative-config", '{"num_speculative_tokens": 5}')
    three = derived("4", "--speculative-config", '{"num_speculative_tokens": 3}')
    assert five[:2] == ("4", "24")
    assert three[:2] == ("4", "16")
    assert derived("8")[:2] == ("8", "8")
    assert five[2] != three[2]
    assert derived("4", "--speculative-config", '{"num_speculative_tokens": 5}') == five

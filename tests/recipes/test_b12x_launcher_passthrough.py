"""b12x image launchers hand the authored vLLM command, placement included, to the engine on every rank."""

from __future__ import annotations

import os
import runpy
import shutil
import sys

import pytest
from repo_root import ROOT

from recipe_tooling.qualification.recipe_source import read_recipe_document
from vonk_forge_contracts import RecipeDefinition

RECIPES = (
    "deepseek-v4-1-flash-eugr-vllm-four",
    "deepseek-v4-1-flash-eugr-vllm-triple",
    "deepseek-v4-flash-0731-eugr-vllm-dual",
    "deepseek-v4-flash-vision-exp-eugr-vllm-dual",
    "glm-5-3-flash-nvfp4-spark-eugr-vllm-dual",
    "glm-5-3-flash-fp4-b12x-reederey87-vllm-dual",
    "qwen3-8-flash-next-nvfp4-eugr-vllm-single",
    "qwen3-8-flash-next-nvfp4-eugr-vllm-dual",
)


def recipe(slug: str) -> RecipeDefinition:
    return RecipeDefinition.model_validate(
        read_recipe_document(ROOT / "recipes" / f"{slug}.json")
    )


@pytest.mark.parametrize(
    ("slug", "rank"),
    [
        (slug, rank)
        for slug in RECIPES
        for rank in range(recipe(slug).topology.node_count)
    ],
)
def test_launcher_passes_the_authored_command(
    monkeypatch: pytest.MonkeyPatch, slug: str, rank: int
) -> None:
    document = recipe(slug)
    context = ROOT / document.execution.build.context.path
    wrapper = next(
        path
        for name in ("vllm-wrapper.py", "vllm-wrapper", "vllm-serve")
        if (path := context / name).is_file()
    )
    arguments = list(document.runtime.entrypoint[1:])
    for argument in document.runtime.arguments:
        value = argument.value
        if argument.setting is not None:
            value = getattr(document.settings, argument.setting).value
        if isinstance(value, bool):
            if value:
                arguments.append(f"--{argument.name}")
        else:
            arguments.extend((f"--{argument.name}", str(value)))
    nodes = document.topology.node_count
    if nodes > 1:
        arguments += ["--nnodes", str(nodes), "--node-rank", str(rank)]
        arguments += ["--distributed-executor-backend", "mp"]
    if rank:
        arguments.append("--headless")
    for name, value in {
        "VONK_LOCAL_ADDR": f"192.0.2.{rank + 1}",
        "VONK_MASTER_ADDR": "192.0.2.1",
        "VONK_MASTER_PORT": "29500",
        "NCCL_SOCKET_IFNAME": "fabric0",
        "NCCL_IB_HCA": "mlx5_0",
        "NCCL_IB_GID_INDEX": "3",
        "TP_SOCKET_IFNAME": "fabric0",
        "GLOO_SOCKET_IFNAME": "fabric0",
    }.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(sys, "argv", [str(wrapper), *arguments])
    monkeypatch.setattr(shutil, "which", lambda *args, **kwargs: "/fake/vllm")
    calls: list[tuple[str, ...]] = []
    monkeypatch.setattr(os, "execv", lambda executable, argv: calls.append(tuple(argv)))
    runpy.run_path(str(wrapper), run_name="__main__")
    assert len(calls) == 1
    argv = calls[0]
    # The authored command reaches vLLM in order (the launcher may only append placement).
    position = argv.index(arguments[0])
    assert list(argv[position : position + len(arguments)]) == arguments
    assert argv.count("--load-format") == 1

"""Keep the failed CUDA overlay out of the ADay777 recovery baseline."""

import ast
from types import SimpleNamespace
from typing import Any

import pytest
from repo_root import ROOT

from recipe_tooling.qualification.memory_need.args import argument_value
from recipe_tooling.qualification.memory_need.evidence import hardware_proven
from recipe_tooling.qualification.recipe_source import read_recipe_document
from vonk_forge_contracts import RecipeDefinition, document_sha256

SLUG = "qwen3-8-27b-aday777-abliterated-drowzeys-vllm-single"
BACKEND = (
    ROOT
    / "adapters/qwen/drowzeys-aday777-single/recipe/build/a4q2_backend_flashinfer.py"
)


def test_aday777_avoids_failed_cuda_paths(monkeypatch: pytest.MonkeyPatch) -> None:
    recipe = RecipeDefinition.model_validate(
        read_recipe_document(ROOT / "recipes" / f"{SLUG}.json")
    )
    assert not recipe.options, "Choices must not re-enable the unqualified paths"
    assert argument_value(recipe, "enforce-eager") is True
    assert argument_value(recipe, "speculative-config") is None
    assert argument_value(recipe, "enable-flashinfer-autotune") is None
    assert argument_value(recipe, "kv-cache-dtype") == "fp8"

    # Execute the vendored backend's actual A4Q routing expression on the CPU.
    # This is a routing regression, not a reproduction of an asynchronous GPU
    # illegal access: the retained run log lost the original kernel frames.
    tree = ast.parse(BACKEND.read_text())
    gate = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "_vllm_nvfp4_a4q_enabled"
    )
    namespace: dict[str, Any] = {"__builtins__": __builtins__}
    exec(  # noqa: S102 - execute only the pinned, repository-owned routing gate
        compile(ast.Module(body=[gate], type_ignores=[]), str(BACKEND), "exec"),
        namespace,
    )
    routing = next(
        node.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Assign)
        and any(
            isinstance(target, ast.Attribute) and target.attr == "a4q_prefill"
            for target in node.targets
        )
    )
    monkeypatch.delenv("VLLM_NVFP4_A4Q", raising=False)
    for entry in recipe.runtime.environment:
        monkeypatch.setenv(entry.name, str(entry.value))
    state = SimpleNamespace(
        use_fa2_nvfp4_kv=argument_value(recipe, "kv-cache-dtype") == "nvfp4",
        head_dim=256,
        use_dcp=False,
    )
    namespace["self"] = state
    expression = compile(ast.Expression(body=routing), str(BACKEND), "eval")
    assert eval(expression, namespace) is False  # noqa: S307 - evaluates an expression taken from the repository's own adapter source
    # Inject the old settings: prove the same engine expression selects the
    # custom QK CUDA kernel with this checkpoint's geometry.
    monkeypatch.setenv("VLLM_NVFP4_A4Q", "1")
    state.use_fa2_nvfp4_kv = True
    assert eval(expression, namespace) is True  # noqa: S307 - evaluates an expression taken from the repository's own adapter source


@pytest.mark.live_evidence
def test_proven_drowzeys_siblings_remain_at_hardware_identity() -> None:
    # The AEON recipe left this list when it was restored to the creator's
    # memory values (2026-10-29): the sweep re-proves it at its new digest.
    for slug in ("qwen3-8-27b-nvfp4-drowzeys-vllm-single",):
        document = read_recipe_document(ROOT / "recipes" / f"{slug}.json")
        assert hardware_proven(
            RecipeDefinition.model_validate(document), document_sha256(document)
        )

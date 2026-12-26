"""The OpenJev front turns the engine's answers into decisions the platform contract accepts."""

from __future__ import annotations

import importlib.util
import json
from types import ModuleType

import pytest
from repo_root import ROOT

from recipe_tooling.qualification.documents import model, recipe
from vonk_forge_contracts.systemone import (
    SystemOneRequest,
    SystemOneResponse,
    validate_decision_result,
)

FRONT = ROOT / "adapters/qwen/tu95-openjev-single/openjev_front.py"

REQUEST = {
    "state": "Write a Python function that merges two sorted lists.",
    "questions": {
        "kind": {"type": "choice", "criteria": {"code": "Code", "math": "Maths"}},
        "reasoning": {"type": "noul"},
        "difficulty": {"type": "score", "criteria": ["easy", "medium", "hard"]},
    },
}
# openjev_server.py's own shapes: a boolean noul, legends by option code, an entropy-based confidence.
NATIVE = {
    "id": "sys1-0",
    "object": "systemone.response",
    "model": "qwen4-35b-a3b-openjev",
    "created": 1,
    "answers": {
        "kind": {
            "type": "choice",
            "choice": "code",
            "probabilities": {"code": 0.93, "math": 0.07},
            "confidence": 0.63,
            "legend": {"A": "code", "B": "math"},
        },
        "reasoning": {
            "type": "noul",
            "noul": False,
            "value": False,
            "probabilities": {"no": 0.641234, "yes": 0.358766},
            "confidence": 0.06,
            "legend": {"A": "no", "B": "yes"},
        },
        "difficulty": {
            "type": "score",
            "score": 0.8,
            "top_level": "1",
            "probabilities": {"0": 0.316667, "1": 0.566667, "2": 0.116667},
            "confidence": 0.14,
            "legend": {"A": "0", "B": "1", "C": "2"},
        },
    },
    "usage": {"input_tokens": 212, "output_tokens": 0, "total_tokens": 212},
}


@pytest.fixture
def front(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    # The front imports the shared relay and completion by name, as it does in the image.
    monkeypatch.syspath_prepend(str(ROOT / "adapters/_shared"))
    spec = importlib.util.spec_from_file_location("openjev_front", FRONT)
    assert spec
    assert spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_server_gets_the_delta_the_recipe_mounts(front: ModuleType) -> None:
    # The server ignores a missing delta file and answers with the plain base model.
    document = recipe("qwen4-35b-a3b-openjev-tu95-pytorch-single")
    [binding] = [b for b in document.models if b.id == "swift-delta"]
    paths = {file.id: file.path for file in model(binding.model.slug).files}
    mounted = {f"{f.mount.target}/{paths[f.file_id]}" for f in binding.files}

    command = front.engine_command(8192)

    assert command[command.index("--swift-delta") + 1] in mounted


def test_the_engines_answer_becomes_a_valid_decision(front: ModuleType) -> None:
    served = SystemOneResponse.model_validate_json(
        front.complete(json.dumps(REQUEST).encode(), json.dumps(NATIVE).encode())
    )

    validate_decision_result(SystemOneRequest.model_validate(REQUEST), served)
    assert served.answers["reasoning"].noul == pytest.approx(0.358766)

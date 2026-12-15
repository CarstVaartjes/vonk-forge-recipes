"""tessera's native Clef-2 decision answer, completed by the recipe's front, is a valid
platform decision result."""

from __future__ import annotations

import importlib.util
import json

import pytest
from repo_root import ROOT

from vonk_forge_contracts.systemone import (
    SystemOneRequest,
    SystemOneResponse,
    validate_decision_result,
)

FRONT = ROOT / "adapters/llm/kindlingai-tessera-clef2-single/systemone_front.py"

REQUEST = {
    "model": "clef-2",
    "state": "Write a Python function that merges two sorted lists.",
    "questions": {
        "kind": {
            "type": "choice",
            "criteria": {
                "code": "Writing or fixing code",
                "math": "Mathematics",
                "chat": "Else",
            },
        },
        "reasoning": {"type": "noul", "instructions": "Does this need several steps?"},
        "difficulty": {"type": "score", "criteria": ["easy", "medium", "hard"]},
    },
}
# tessera v0.8.0 joint_decide (frontend/routes/src/decide.rs): noul holds only round4(p_true);
# choice and score probabilities and confidence are rounded to four places (here 0.9999
# and 1.0001 of mass); output_tokens is 0.
NATIVE = {
    "model": "clef-2",
    "answers": {
        "kind": {
            "type": "choice",
            "choice": "code",
            "confidence": 0.9333,
            "probabilities": {"code": 0.9333, "math": 0.0333, "chat": 0.0333},
        },
        "reasoning": {"type": "noul", "noul": 0.6412},
        "difficulty": {
            "type": "score",
            "score": 0.8001,
            "confidence": 0.5667,
            "legend": {"0": "easy", "1": "medium", "2": "hard"},
            "probabilities": {"0": 0.3167, "1": 0.5667, "2": 0.1167},
        },
    },
    "usage": {"input_tokens": 212, "output_tokens": 0},
}


def test_tessera_answer_completes_to_a_valid_decision(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The front imports the shared completion by name, as it does in the image.
    monkeypatch.syspath_prepend(str(ROOT / "adapters/_shared"))
    spec = importlib.util.spec_from_file_location("clef2_systemone_front", FRONT)
    assert spec
    assert spec.loader
    front = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(front)

    body = front.complete(json.dumps(REQUEST).encode(), json.dumps(NATIVE).encode())

    response = SystemOneResponse.model_validate_json(body)
    validate_decision_result(SystemOneRequest.model_validate(REQUEST), response)
    assert response.answers["reasoning"].probabilities == pytest.approx(
        {"yes": 0.6412, "no": 0.3588}
    )

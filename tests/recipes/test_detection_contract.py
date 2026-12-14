"""A detection route: its example, its payloads and its API block."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError
from repo_root import ROOT

from recipe_tooling.qualification.api_checks import check_recipe_api
from vonk_forge_contracts import RecipeApi, RecipeDefinition
from vonk_forge_contracts.detection import DetectionRequest, DetectionResponse

EXAMPLES = ROOT / "contracts/src/vonk_forge_contracts/examples"


def _json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _example() -> tuple[dict[str, Any], dict[str, Any]]:
    return (
        _json(EXAMPLES / "recipe-detection.json"),
        _json(EXAMPLES / "recipe-api-detection.json"),
    )


def test_the_detection_example_is_checked_like_any_recipe() -> None:
    document, api = _example()
    check_recipe_api(
        RecipeDefinition.model_validate(document), RecipeApi.model_validate(api)
    )


def test_the_shared_exchange_parses_and_keeps_the_engine_extensions() -> None:
    exchange = _json(EXAMPLES / "api-vectors/detection-exchange.json")
    DetectionRequest.model_validate_json(json.dumps(exchange["request"]))
    answer = exchange["response"]
    parsed = DetectionResponse.model_validate_json(json.dumps(answer))
    assert parsed.detections[0].keypoints is not None
    assert len(parsed.detections[0].keypoints) == 17
    assert parsed.model_dump()["timing_ms"] == answer["timing_ms"]
    overconfident = {**answer["detections"][0], "confidence": 1.5}
    with pytest.raises(ValidationError, match="confidence"):
        DetectionResponse.model_validate_json(
            json.dumps({**answer, "detections": [overconfident]})
        )


def test_a_detection_block_states_unique_classes_and_sizes_on_the_grid() -> None:
    _, raw = _example()
    for wrong in (
        {"classes": ["person", "person"]},
        {"image_size": 650},
        {"endpoints": ["/v1/detect"]},
    ):
        with pytest.raises(ValidationError):
            RecipeApi.model_validate({**raw, "api": {**raw["api"], **wrong}})

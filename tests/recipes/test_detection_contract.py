"""A detection route: its check, its payloads, its API block and its Models."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from documents import model_display, recipe
from pydantic import ValidationError
from repo_root import ROOT

from recipe_tooling.qualification.api_checks import (
    RecipeApiError,
    check_api_models,
    check_recipe_api,
    served_capabilities,
)
from vonk_forge_contracts import CapabilityName, RecipeApi, RecipeDefinition
from vonk_forge_contracts.detection import DetectionRequest, DetectionResponse

EXAMPLES = ROOT / "contracts/src/vonk_forge_contracts/examples"


def _json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _example() -> tuple[dict[str, Any], dict[str, Any]]:
    return (
        _json(EXAMPLES / "recipe-detection.json"),
        _json(EXAMPLES / "recipe-api-detection.json"),
    )


def _with_check(document: dict[str, Any], **request: Any) -> dict[str, Any]:
    check = document["validation"]["serving"]["checks"][1]
    check["request"] = {**check["request"], **request}
    return document


def test_the_detection_example_is_checked_like_any_recipe() -> None:
    document, api = _example()
    check_recipe_api(
        RecipeDefinition.model_validate(document), RecipeApi.model_validate(api)
    )


def test_a_detection_check_posts_an_image_to_v1_detect() -> None:
    document, _ = _example()
    body = document["validation"]["serving"]["checks"][1]["request"]["body"]
    with pytest.raises(ValidationError, match="require /v1/detect"):
        RecipeDefinition.model_validate(_with_check(document, path="/v1/embeddings"))
    document, _ = _example()
    with pytest.raises(ValidationError, match="image"):
        RecipeDefinition.model_validate(
            _with_check(document, body={"model": body["model"]})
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


def _model(capabilities: list[str]) -> Any:
    slug = recipe("qwen3-8-27b-mia-tensorfold-single").models[0].model.slug
    return model_display(slug).model_copy(
        update={"modalities": ["image"], "capabilities": capabilities}
    )


def test_a_detection_route_needs_a_model_with_its_task_capability() -> None:
    document, raw = _example()
    recipe_model = RecipeDefinition.model_validate(document)
    pose = RecipeApi.model_validate(raw)
    with pytest.raises(RecipeApiError, match="pose-estimation"):
        check_api_models(recipe_model, pose, [_model(["object-detection"])])
    check_api_models(recipe_model, pose, [_model(["pose-estimation"])])
    detect = RecipeApi.model_validate({**raw, "api": {**raw["api"], "task": "detect"}})
    check_api_models(recipe_model, detect, [_model(["object-detection"])])


def test_a_detection_route_serves_detection_not_image_understanding() -> None:
    _, raw = _example()
    served = served_capabilities(
        [CapabilityName.POSE_ESTIMATION], RecipeApi.model_validate(raw)
    )
    assert served == (CapabilityName.POSE_ESTIMATION,)

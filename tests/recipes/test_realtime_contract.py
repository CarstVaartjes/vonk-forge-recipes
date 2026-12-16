"""A realtime route: its example, its shared exchange and its API block."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError
from repo_root import ROOT

from recipe_tooling.qualification.api_checks import (
    KIND_MODES,
    RecipeApiError,
    accepted_modalities,
    check_recipe_api,
    served_capabilities,
)
from vonk_forge_contracts import RealtimeApi, RecipeApi, RecipeDefinition
from vonk_forge_contracts.shown import CapabilityName

EXAMPLES = ROOT / "contracts/src/vonk_forge_contracts/examples"


def _json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _example() -> tuple[dict[str, Any], dict[str, Any]]:
    return (
        _json(EXAMPLES / "recipe-realtime.json"),
        _json(EXAMPLES / "recipe-api-realtime.json"),
    )


def _with(**fields: Any) -> dict[str, Any]:
    _, api = _example()
    return {**api, "api": {**api["api"], **fields}}


def test_the_realtime_example_is_checked_like_any_recipe() -> None:
    document, api = _example()
    check_recipe_api(
        RecipeDefinition.model_validate(document), RecipeApi.model_validate(api)
    )
    assert "realtime" in KIND_MODES["generation"]


def test_the_shared_exchange_is_one_manual_commit_session() -> None:
    exchange = _json(EXAMPLES / "api-vectors/realtime-exchange.json")
    steps = exchange["steps"]
    assert steps[0]["from"] == "server"
    assert steps[0]["event"]["type"] == "session.created"
    assert steps[1]["event"]["session"] == {"turn_detection": None}
    types = [step["event"]["type"] for step in steps]
    assert types.index("input_audio_buffer.commit") < types.index("response.create")
    assert types[-1] == "response.done"
    assert steps[-1]["event"]["response"]["status"] == "completed"
    assert "error" not in types


@pytest.mark.parametrize(
    "wrong",
    [
        {"voices": []},
        {"output_formats": []},
        {"audio_output": False},
        {"voices": ["default", "default"]},
        {"input_formats": ["pcm16", "pcm16"]},
        {"turn_detection": ["server_vad", "server_vad"]},
        {"endpoints": ["/v1/realtime"]},
    ],
)
def test_a_realtime_block_is_consistent(wrong: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        RecipeApi.model_validate(_with(**wrong))


def test_a_transcription_only_block_has_no_audio_output_or_tools() -> None:
    only = {
        "conversation": False,
        "audio_output": False,
        "output_formats": [],
        "voices": [],
    }
    with pytest.raises(ValidationError, match="transcription-only"):
        RecipeApi.model_validate(_with(**only))
    api = RecipeApi.model_validate(_with(**only, tools={"kind": "none"}))
    assert isinstance(api.api, RealtimeApi)
    assert accepted_modalities(api.api).text is False
    assert accepted_modalities(api.api).audio is True


def test_a_realtime_context_is_the_recipes_setting() -> None:
    document, _ = _example()
    api = RecipeApi.model_validate(_with(max_context_tokens={"value": 4096}))
    with pytest.raises(RecipeApiError, match="context_tokens"):
        check_recipe_api(RecipeDefinition.model_validate(document), api)


def test_realtime_serves_tools_but_never_reasoning() -> None:
    _, raw = _example()
    model = [CapabilityName.CHAT, CapabilityName.TOOL_USE, CapabilityName.REASONING]
    served = served_capabilities(model, RecipeApi.model_validate(raw))
    assert CapabilityName.TOOL_USE in served
    assert CapabilityName.REASONING not in served
    without = RecipeApi.model_validate(_with(tools={"kind": "none"}))
    assert CapabilityName.TOOL_USE not in served_capabilities(model, without)

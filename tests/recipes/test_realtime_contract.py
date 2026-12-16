"""A realtime route: its example, its shared exchange and its API block."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError
from repo_root import ROOT

from recipe_tooling.qualification.api_checks import (
    RecipeApiError,
    accepted_modalities,
    check_api_models,
    check_recipe_api,
    served_capabilities,
)
from vonk_forge_contracts import ModelDisplay, RealtimeApi, RecipeApi, RecipeDefinition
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


def test_the_shared_exchange_commits_before_it_asks_for_a_reply() -> None:
    steps = _json(EXAMPLES / "api-vectors/realtime-exchange.json")["steps"]
    types = [step["event"]["type"] for step in steps]
    assert types.index("input_audio_buffer.commit") < types.index("response.create")
    assert all("event_id" in s["event"] for s in steps if s["from"] == "server")


@pytest.mark.parametrize(
    "wrong",
    [
        {"voices": []},
        {"output_formats": []},
        {"audio_output": False},
        {"voices": ["default", "default"]},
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
    with pytest.raises(ValidationError):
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


def test_realtime_needs_models_that_hear_speak_chat_and_call_tools() -> None:
    document, raw = _example()
    definition = RecipeDefinition.model_validate(document)
    api = RecipeApi.model_validate(raw)
    base = ModelDisplay.model_validate(_json(EXAMPLES / "model-display.json"))
    listener = base.model_copy(
        update={
            "modalities": ["text", "audio"],
            "capabilities": [
                CapabilityName.CHAT,
                CapabilityName.SPEECH_RECOGNITION,
                CapabilityName.AUDIO_UNDERSTANDING,
            ],
        }
    )
    speaker = base.model_copy(update={"capabilities": [CapabilityName.TEXT_TO_SPEECH]})
    with pytest.raises(RecipeApiError):
        check_api_models(definition, api, [listener])
    tooling = listener.model_copy(
        update={
            "capabilities": [*listener.capabilities, CapabilityName.TOOL_USE],
        }
    )
    with pytest.raises(RecipeApiError):
        check_api_models(definition, api, [tooling])
    with pytest.raises(RecipeApiError):
        check_api_models(definition, api, [listener, speaker])
    check_api_models(definition, api, [tooling, speaker])

"""Generate small synthetic variants used for contract review.

``model-definition.json``, ``recipe-source-build.json`` and their displays
(``model-display.json``, ``recipe-display-source-build.json``) and the API facts
``recipe-api-source-build.json`` are the authored seeds. This tool points the build recipe at the model's document digest and
derives the job and dual-node variants from it, plus the Git LFS model variant,
each with its display.
"""

from __future__ import annotations

import argparse
import base64
import copy
import json
import math
import struct
from typing import Any

from recipe_tooling.paths import REPO_ROOT
from recipe_tooling.qualification.api_checks import (
    check_recipe_api,
)
from vonk_forge_contracts import (
    ModelDefinition,
    ModelDisplay,
    RecipeApi,
    RecipeDefinition,
    RecipeDisplay,
    document_sha256,
    require_api_of,
    require_display_of,
)
from vonk_forge_contracts.detection import DetectionRequest, DetectionResponse

ROOT = REPO_ROOT

EXAMPLES = ROOT / "contracts/src/vonk_forge_contracts/examples"


def _read(name: str) -> dict[str, Any]:
    return json.loads((EXAMPLES / name).read_text(encoding="utf-8"))


def _write(name: str, document: dict[str, Any]) -> None:
    (EXAMPLES / name).parent.mkdir(parents=True, exist_ok=True)
    (EXAMPLES / name).write_text(
        json.dumps(document, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def _lfs_model(model: dict[str, Any]) -> dict[str, Any]:
    """The seed model re-sourced to one real Git LFS object at a pinned commit."""

    lfs = copy.deepcopy(model)
    lfs["identity"]["slug"] = "synthetic-tiny-lfs"
    lfs["files"] = [
        {
            "id": "weights",
            "path": "motionbricks/out/G1-clip.ckpt",
            "roles": ["weights"],
            "sha256": "84afc7c229473351a24b0a7d79fc47be9dbb81bd12774285f2f60a3c0e9028df",
            "size_bytes": 7761041,
        }
    ]
    lfs["source"] = {
        "provider": "github-lfs",
        "repository": "https://github.com/NVlabs/GR00T-WholeBodyControl",
        "revision": "45c03facbf848e0c743091b7d9c17952096ff908",
    }
    return lfs


def _invalid(
    name: str,
    contract: str,
    error_contains: str,
    document: dict[str, Any],
    *,
    producer_only: bool = False,
) -> None:
    """One refused vector: the document and the contract error it must raise.

    ``producer_only`` marks a vector only strict ``model_validate`` refuses; the
    lenient readers consumers use ignore the unknown field.
    """

    _write(f"invalid/{name}.json", document)
    expect: dict[str, Any] = {"contract": contract, "error_contains": error_contains}
    if producer_only:
        expect["producer_only"] = True
    _write(f"invalid/{name}.expect.json", expect)


def _with_identity_family(model: dict[str, Any]) -> dict[str, Any]:
    """The Model document with the family it carried before contracts 5.0.0."""

    document = copy.deepcopy(model)
    document["identity"]["family"] = {"publisher": "vonk-forge", "slug": "synthetic"}
    return document


def _with_display_facts(
    model: dict[str, Any], display: dict[str, Any]
) -> dict[str, Any]:
    """The Model document with the facts that belong to its display written back."""

    return {
        **model,
        **{name: display[name] for name in ("modalities", "capabilities", "license")},
    }


def _display_vectors(
    recipes: dict[str, dict[str, Any]],
    models: dict[str, dict[str, Any]],
    recipe_displays: dict[str, dict[str, Any]],
    model_displays: dict[str, dict[str, Any]],
) -> None:
    for name, display in recipe_displays.items():
        require_display_of(
            RecipeDisplay.model_validate(display),
            RecipeDefinition.model_validate(recipes[name]).identity,
        )
        _write(f"recipe-display-{name}.json", display)
    for name, display in model_displays.items():
        require_display_of(
            ModelDisplay.model_validate(display),
            ModelDefinition.model_validate(models[name]).identity,
        )
        _write(f"model-display{name}.json", display)
    recipe_display = recipe_displays["source-build"]
    model_display = model_displays[""]
    _invalid(
        "recipe-with-metadata",
        "RecipeDefinition",
        "Extra inputs are not permitted",
        {**recipes["source-build"], "metadata": {"title": "x"}},
        producer_only=True,
    )
    _invalid(
        "model-with-identity-family",
        "ModelDefinition",
        "Extra inputs are not permitted",
        _with_identity_family(models[""]),
        producer_only=True,
    )
    _invalid(
        "model-with-display-facts",
        "ModelDefinition",
        "Extra inputs are not permitted",
        _with_display_facts(models[""], model_display),
        producer_only=True,
    )
    _invalid(
        "recipe-display-with-runtime",
        "RecipeDisplay",
        "Extra inputs are not permitted",
        {**recipe_display, "runtime": {"engine": "vllm"}},
        producer_only=True,
    )
    identity = recipe_display["identity"]
    assert isinstance(identity, dict)
    _invalid(
        "recipe-display-identity-extra-key",
        "RecipeDisplay",
        "Extra inputs are not permitted",
        {**recipe_display, "identity": {**identity, "extra": "x"}},
        producer_only=True,
    )
    _invalid(
        "recipe-display-kind-recipe",
        "RecipeDisplay",
        "recipe-display",
        {**recipe_display, "kind": "recipe"},
    )
    _invalid(
        "recipe-display-empty-title",
        "RecipeDisplay",
        "at least 1 character",
        {**recipe_display, "title": ""},
    )
    _invalid(
        "recipe-display-title-too-long",
        "RecipeDisplay",
        "at most 120 characters",
        {**recipe_display, "title": "x" * 121},
    )
    _invalid(
        "recipe-display-bad-alignment",
        "RecipeDisplay",
        "Input should be",
        {**recipe_display, "alignment": "wild"},
    )
    _invalid(
        "recipe-display-identity-mismatch",
        "require_display_of",
        "display identity differs from its document",
        {"document": recipes["job"], "display": recipe_display},
    )
    _invalid(
        "model-display-identity-mismatch",
        "require_display_of",
        "display identity differs from its document",
        {"document": models["-github-lfs"], "display": model_display},
    )
    _invalid(
        "model-display-duplicate-tag",
        "ModelDisplay",
        "tags must be unique",
        {**model_display, "tags": ["synthetic", "synthetic"]},
    )
    _invalid(
        "model-display-bad-variant-kind",
        "ModelDisplay",
        "Input should be",
        {
            **model_display,
            "lineage": {**model_display["lineage"], "variant_kind": "fork"},
        },
    )
    _invalid(
        "model-display-bad-tag",
        "ModelDisplay",
        "String should match pattern",
        {**model_display, "tags": ["Bad Tag"]},
    )


def _options_recipe(build: dict[str, Any]) -> dict[str, Any]:
    """The seed with a context-bound vLLM argument and a vision option."""

    options = copy.deepcopy(build)
    options["identity"]["slug"] = "synthetic-tiny-build-options"
    options["runtime"]["arguments"] += [
        {"name": "max-model-len", "setting": "context_tokens"},
    ]
    options["options"] = [
        {
            "name": "vision",
            "label": "Images",
            "help": "Serve text only, or accept images as well.",
            "choices": [
                {
                    "value": "text-only",
                    "label": "Text only",
                    "help": "The language model alone.",
                    "default": True,
                    "args": [{"name": "language-model-only", "value": True}],
                },
                {
                    "value": "images",
                    "label": "Images",
                    "help": "Up to four images per prompt.",
                    "args": [
                        {"name": "language-model-only", "value": False},
                        {"name": "limit-mm-per-prompt", "value": '{"image":4}'},
                    ],
                },
            ],
        }
    ]
    return options


def _option_memory_example(options: dict[str, Any]) -> None:
    """A choice with its own role memory, and the refused ways to declare one."""

    recipe = copy.deepcopy(options)
    recipe["identity"]["slug"] = "synthetic-tiny-build-option-memory"
    images = recipe["options"][0]["choices"][1]
    images["memory"] = {
        "entrypoint": {"peak_bytes": 120000000, "reserve_bytes": 1000000}
    }
    RecipeDefinition.model_validate(recipe)
    _write("recipe-option-memory.json", recipe)

    def refused(name: str, error: str, index: int, memory: dict[str, Any]) -> None:
        document = copy.deepcopy(options)
        document["options"][0]["choices"][index]["memory"] = memory
        _invalid(name, "RecipeDefinition", error, document)

    peak = {"peak_bytes": 120000000, "reserve_bytes": 1000000}
    refused(
        "recipe-option-memory-on-default",
        "a default choice runs on the roles' own memory",
        0,
        {"entrypoint": peak},
    )
    refused(
        "recipe-option-memory-unknown-role",
        "option choice memory names unknown role 'worker'",
        1,
        {"worker": peak},
    )
    refused(
        "recipe-option-memory-load-not-above-peak",
        "load_peak_bytes must exceed peak_bytes when declared",
        1,
        {"entrypoint": {**peak, "load_peak_bytes": 120000000}},
    )


def _api_for(recipe: dict[str, Any], seed: dict[str, Any]) -> dict[str, Any]:
    identity = RecipeDefinition.model_validate(recipe).identity
    return {**seed, "identity": {**seed["identity"], "slug": identity.slug}}


def _decision_example(build: dict[str, Any], seed: dict[str, Any]) -> None:
    """A synthetic ``/v1/systemone`` recipe and its decision-mode API document."""

    decision = copy.deepcopy(build)
    decision["identity"]["slug"] = "synthetic-tiny-build-decision"
    decision["settings"]["kind"] = "decision"
    decision["runtime"]["arguments"] += [
        {"name": "max-model-len", "setting": "context_tokens"}
    ]
    decision["validation"] = {
        "serving": {
            "interface": "openai",
            "checks": [
                {
                    "name": "health",
                    "kind": "openai.health",
                    "request": {
                        "transport": "http",
                        "method": "GET",
                        "path": "/v1/models",
                    },
                    "assertions": ["endpoint.healthy"],
                },
                {
                    "name": "decide",
                    "kind": "openai.systemone",
                    "request": {
                        "transport": "http",
                        "method": "POST",
                        "path": "/v1/systemone",
                        "body": {
                            "model": "synthetic-tiny",
                            "state": "Is this easy?",
                            "questions": {
                                "easy": {"type": "noul", "instructions": "Easy?"}
                            },
                        },
                    },
                    "assertions": ["decision.probabilities"],
                },
                {
                    "name": "decide-packed",
                    "kind": "openai.systemone",
                    "request": {
                        "transport": "http",
                        "method": "POST",
                        "path": "/v1/systemone",
                        "body": {
                            "model": "synthetic-tiny",
                            "state": "Is this easy?",
                            "questions": {
                                "easy": {"type": "noul", "instructions": "Easy?"}
                            },
                            "read_kwargs": {
                                "decision_attention_layout": "state_sees_no_questions"
                            },
                        },
                    },
                    "assertions": ["decision.probabilities"],
                },
            ],
        }
    }
    api = {
        **_api_for(decision, seed),
        "api": {
            "mode": "decision",
            "max_input_tokens": None,
            "input_modalities": {
                "text": True,
                "image": True,
                "video": False,
                "audio": False,
                "pdf": False,
            },
            "decision_attention_layouts": ["state_sees_no_questions"],
        },
    }
    recipe_model = RecipeDefinition.model_validate(decision)
    api_model = RecipeApi.model_validate(api)
    check_recipe_api(recipe_model, api_model)
    _write("recipe-decision.json", decision)
    _write("recipe-api-decision.json", api)


def _audio_examples(build: dict[str, Any], seed: dict[str, Any]) -> None:
    """Synthetic transcription and speech recipes, their API documents, refusals.

    The recipe contract has no audio serving check yet, so both keep the seed's
    chat check.
    """

    speech_in = copy.deepcopy(build)
    speech_in["identity"]["slug"] = "synthetic-tiny-build-transcription"
    speech_in["runtime"]["environment"] += [
        {"name": "VLLM_MAX_AUDIO_CLIP_FILESIZE_MB", "value": "25"},
        {"name": "VLLM_MAX_AUDIO_DECODE_DURATION_S", "value": "600"},
    ]
    block = {
        "mode": "audio_transcription",
        "input_formats": ["flac", "mp3", "ogg", "wav"],
        "max_file_bytes": 25 * 1024 * 1024,
        "max_audio_seconds": 600,
        "languages": ["en", "nl"],
        "response_formats": ["json", "text", "verbose_json"],
        "prompt": True,
        "timestamp_granularities": ["segment"],
        "temperature": True,
    }
    api = {**_api_for(speech_in, seed), "api": block}
    check_recipe_api(
        RecipeDefinition.model_validate(speech_in), RecipeApi.model_validate(api)
    )
    _write("recipe-transcription.json", speech_in)
    _write("recipe-api-transcription.json", api)
    _invalid(
        "recipe-api-transcription-file-limit-differs",
        "check_recipe_api",
        "max_file_bytes must be 26214400, as VLLM_MAX_AUDIO_CLIP_FILESIZE_MB sets",
        {
            "recipe": speech_in,
            "api": {**api, "api": {**block, "max_file_bytes": 1048576}},
        },
    )
    _invalid(
        "recipe-api-transcription-duplicate-format",
        "RecipeApi",
        "input_formats must be unique",
        {**api, "api": {**block, "input_formats": ["wav", "wav"]}},
    )
    speech_out = copy.deepcopy(build)
    speech_out["identity"]["slug"] = "synthetic-tiny-build-speech"
    spoken = {
        "mode": "audio_speech",
        "voices": ["alloy", "echo"],
        "response_formats": ["mp3", "wav"],
        "instructions": False,
        "speed": True,
        "max_input_chars": 4096,
    }
    spoken_api = {**_api_for(speech_out, seed), "api": spoken}
    check_recipe_api(
        RecipeDefinition.model_validate(speech_out),
        RecipeApi.model_validate(spoken_api),
    )
    _write("recipe-speech.json", speech_out)
    _write("recipe-api-speech.json", spoken_api)
    _invalid(
        "recipe-api-speech-no-voices",
        "RecipeApi",
        "at least 1 item",
        {**spoken_api, "api": {**spoken, "voices": []}},
    )


def _embedding_example(build: dict[str, Any], seed: dict[str, Any]) -> None:
    """A synthetic ``/v1/embeddings`` recipe, its API document and a refusal."""

    embedding = copy.deepcopy(build)
    embedding["identity"]["slug"] = "synthetic-tiny-build-embedding"
    embedding["runtime"]["engine"] = "gr8"
    embedding["settings"] = {"kind": "embedding", "knobs": {}}
    embedding["validation"] = {
        "serving": {
            "interface": "openai",
            "checks": [
                {
                    "name": "health",
                    "kind": "openai.health",
                    "request": {
                        "transport": "http",
                        "method": "GET",
                        "path": "/v1/models",
                    },
                    "assertions": ["endpoint.healthy"],
                },
                {
                    "name": "embed",
                    "kind": "openai.embedding",
                    "request": {
                        "transport": "http",
                        "method": "POST",
                        "path": "/v1/embeddings",
                        "body": {"model": "synthetic-tiny", "input": ["hello"]},
                    },
                    "assertions": ["embedding.nonempty"],
                },
            ],
        }
    }
    block = {
        "mode": "embedding",
        "max_input_tokens": 8192,
        "input_modalities": {
            "text": True,
            "image": False,
            "video": False,
            "audio": False,
            "pdf": False,
        },
        "output_dimensions": 1024,
        "matryoshka_min_dimensions": 32,
        "encoding_formats": ["float", "base64"],
    }
    api = {**_api_for(embedding, seed), "api": block}
    check_recipe_api(
        RecipeDefinition.model_validate(embedding), RecipeApi.model_validate(api)
    )
    _write("recipe-embedding.json", embedding)
    _write("recipe-api-embedding.json", api)
    _invalid(
        "recipe-api-embedding-matryoshka-above-native",
        "RecipeApi",
        "matryoshka_min_dimensions exceeds output_dimensions",
        {**api, "api": {**block, "matryoshka_min_dimensions": 2048}},
    )


# The 64x64 PNG of the qualification fixture ``generic-image-png``.
_TINY_PNG_URI = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAEAAAABACAIAAAAlC+aJAAAACXBIWXMAAAABAAAAAQBPJcTWAAAAYElEQVR4nO3PwQkAIBDAMAX3H/lwCB9BaCZo96y/HR3wqgGtAa0BrQGtAa0BrQGtAa0BrQGtAa0BrQGtAa0BrQGtAa0BrQGtAa0BrQGtAa0BrQGtAa0BrQGtAa0BrQHtAgK6AfwYG1VIAAAAAElFTkSuQmCC"


def _detection_example(build: dict[str, Any], seed: dict[str, Any]) -> None:
    """A synthetic ``/v1/detect`` recipe, its API document and a refusal."""

    detection = copy.deepcopy(build)
    detection["identity"]["slug"] = "synthetic-tiny-build-detection"
    detection["runtime"]["engine"] = "tessera"
    detection["settings"] = {"kind": "detection", "knobs": {}}
    detection["validation"] = {
        "serving": {
            "interface": "openai",
            "checks": [
                {
                    "name": "health",
                    "kind": "openai.health",
                    "request": {
                        "transport": "http",
                        "method": "GET",
                        "path": "/v1/models",
                    },
                    "assertions": ["endpoint.healthy"],
                },
                {
                    "name": "detect",
                    "kind": "openai.detect",
                    "request": {
                        "transport": "http",
                        "method": "POST",
                        "path": "/v1/detect",
                        "body": {"model": "synthetic-tiny", "image": _TINY_PNG_URI},
                    },
                    "assertions": ["detection.result"],
                },
            ],
        }
    }
    block = {
        "mode": "detection",
        "task": "pose",
        "image_size": 640,
        "max_image_size": 2048,
        "classes": ["person"],
    }
    api = {**_api_for(detection, seed), "api": block}
    check_recipe_api(
        RecipeDefinition.model_validate(detection), RecipeApi.model_validate(api)
    )
    _write("recipe-detection.json", detection)
    _write("recipe-api-detection.json", api)
    detect = detection["validation"]["serving"]["checks"][1]
    for name, error, request in (
        (
            "recipe-serving-detect-not-v1-detect",
            "detection checks require /v1/detect and detection.result",
            {**detect["request"], "path": "/v1/embeddings"},
        ),
        (
            "recipe-serving-detect-without-image",
            "image\n  Field required",
            {**detect["request"], "body": {"model": "synthetic-tiny"}},
        ),
    ):
        refused = copy.deepcopy(detection)
        refused["validation"]["serving"]["checks"][1] = {**detect, "request": request}
        _invalid(name, "RecipeDefinition", error, refused)
    # The one exchange both repositories read: a pose request in the gateway's JSON
    # form and the answer tessera v0.7.7 writes for it (``timing_ms`` is its own).
    exchange = {
        "request": {
            "model": "synthetic-tiny",
            "image": _TINY_PNG_URI,
            "conf": 0.25,
            "classes": ["person"],
        },
        "response": {
            "model": "synthetic-tiny",
            "image": {"width": 64, "height": 64},
            "detections": [
                {
                    "label": "person",
                    "class_id": 0,
                    "confidence": 0.875,
                    "box": {"x1": 8.5, "y1": 4.0, "x2": 40.25, "y2": 60.0},
                    "keypoints": [[24.0, 10.5, 0.9375]] * 17,
                }
            ],
            "timing_ms": {
                "decode": 0.25,
                "preprocess": 0.5,
                "inference": 3.5,
                "postprocess": 0.25,
                "total": 4.5,
            },
        },
    }
    DetectionRequest.model_validate(exchange["request"])
    DetectionResponse.model_validate(exchange["response"])
    _write("api-vectors/detection-exchange.json", exchange)
    _invalid(
        "recipe-api-detection-image-size-above-max",
        "RecipeApi",
        "image_size exceeds max_image_size",
        {**api, "api": {**block, "image_size": 4096}},
    )


def _tone(samples: int, hertz: int) -> str:
    """Base64 PCM16LE mono at 24 kHz: a short sine, the same bytes every run."""

    frames = (
        round(8192 * math.sin(2 * math.pi * hertz * n / 24_000)) for n in range(samples)
    )
    return base64.b64encode(
        b"".join(struct.pack("<h", frame) for frame in frames)
    ).decode("ascii")


def _realtime_exchange() -> list[dict[str, Any]]:
    """One manual-commit session as tessera v0.8.1 answers it, in order.

    Every event is OpenAI's own Realtime shape (GA names), so this repository
    keeps no model of the protocol: a reader looks at ``type`` and the few
    fields it names. A manual commit never replies by itself, so the client
    sends ``response.create`` after the transcript: no pacing, no VAD timing.
    """

    heard = _tone(480, 220)
    spoken = _tone(12_000, 440)  # 0.5 s
    session = {"id": "sess_synthetic", "object": "realtime.session"}
    item = "item_synthetic"
    response = {"id": "resp_synthetic", "object": "realtime.response"}
    steps: list[tuple[str, dict[str, Any]]] = [
        ("server", {"type": "session.created", "session": session}),
        (
            "client",
            {"type": "session.update", "session": {"turn_detection": None}},
        ),
        ("server", {"type": "session.updated", "session": session}),
        ("client", {"type": "input_audio_buffer.append", "audio": heard}),
        ("client", {"type": "input_audio_buffer.append", "audio": heard}),
        ("client", {"type": "input_audio_buffer.commit"}),
        (
            "server",
            {
                "type": "conversation.item.input_audio_transcription.delta",
                "item_id": item,
                "content_index": 0,
                "delta": "hello there",
            },
        ),
        ("server", {"type": "input_audio_buffer.committed", "item_id": item}),
        (
            "server",
            {
                "type": "conversation.item.input_audio_transcription.completed",
                "item_id": item,
                "content_index": 0,
                "transcript": "hello there",
            },
        ),
        ("client", {"type": "response.create"}),
        ("server", {"type": "response.created", "response": response}),
        (
            "server",
            {
                "type": "response.output_audio_transcript.delta",
                "response_id": response["id"],
                "delta": "Hi",
            },
        ),
        (
            "server",
            {
                "type": "response.output_audio.delta",
                "response_id": response["id"],
                "delta": spoken,
            },
        ),
        (
            "server",
            {
                "type": "response.output_audio_transcript.done",
                "response_id": response["id"],
                "transcript": "Hi",
            },
        ),
        (
            "server",
            {"type": "response.output_audio.done", "response_id": response["id"]},
        ),
        (
            "server",
            {
                "type": "response.done",
                "response": {**response, "status": "completed"},
            },
        ),
    ]
    return [
        {
            "from": origin,
            "event": {**event, "event_id": f"event_{n}"}
            if origin == "server"
            else event,
        }
        for n, (origin, event) in enumerate(steps)
    ]


def _realtime_example(build: dict[str, Any], seed: dict[str, Any]) -> None:
    """A synthetic ``/v1/realtime`` recipe, its API document, the shared exchange."""

    realtime = copy.deepcopy(build)
    realtime["identity"]["slug"] = "synthetic-tiny-build-realtime"
    realtime["runtime"]["engine"] = "tessera"
    realtime["runtime"]["arguments"] += [
        {"name": "max-model-len", "setting": "context_tokens"}
    ]
    # The contract refuses a health-only check list and no WebSocket serving kind
    # exists yet, so the checks are health plus a plain text chat: tessera's live
    # process also answers chat.
    realtime["validation"] = {
        "serving": {
            "interface": "openai",
            "checks": [
                {
                    "name": "health",
                    "kind": "openai.health",
                    "request": {
                        "transport": "http",
                        "method": "GET",
                        "path": "/v1/models",
                    },
                    "assertions": ["endpoint.healthy"],
                },
                {
                    "name": "chat",
                    "kind": "openai.chat",
                    "request": {
                        "transport": "http",
                        "method": "POST",
                        "path": "/v1/chat/completions",
                        "body": {
                            "model": "$MODEL",
                            "max_tokens": 16,
                            "messages": [{"role": "user", "content": "Say hello."}],
                        },
                    },
                    "assertions": ["chat.nonempty", "chat.output-cap"],
                },
            ],
        }
    }
    block = {
        "mode": "realtime",
        "max_context_tokens": {"setting": "context_tokens"},
        "conversation": True,
        "input_formats": ["pcm16", "g711_ulaw", "g711_alaw"],
        "audio_output": True,
        "output_formats": ["pcm16"],
        "voices": ["default"],
        "languages": ["en", "nl"],
        "turn_detection": ["server_vad"],
        "tools": {"kind": "supported", "tool_choice": [], "parallel_calls": True},
        "interruptions": True,
        "echo_cancellation": False,
    }
    api = {**_api_for(realtime, seed), "api": block}
    check_recipe_api(
        RecipeDefinition.model_validate(realtime), RecipeApi.model_validate(api)
    )
    _write("recipe-realtime.json", realtime)
    _write("recipe-api-realtime.json", api)
    _write(
        "api-vectors/realtime-exchange.json",
        {"steps": _realtime_exchange()},
    )
    _invalid(
        "recipe-api-realtime-voices-without-audio-output",
        "RecipeApi",
        "voices and output_formats are listed exactly when audio_output is true",
        {**api, "api": {**block, "audio_output": False}},
    )
    _invalid(
        "recipe-api-realtime-transcription-with-tools",
        "RecipeApi",
        "a transcription-only realtime route has no audio output or tools",
        {
            **api,
            "api": {
                **block,
                "conversation": False,
                "audio_output": False,
                "output_formats": [],
                "voices": [],
            },
        },
    )


def _job_api_examples(build: dict[str, Any], seed: dict[str, Any]) -> None:
    """Synthetic ``video_generation`` and ``image_generation`` job pairs."""

    video_recipe = copy.deepcopy(build)
    video_recipe["identity"]["slug"] = "synthetic-video-job"
    video_recipe["interfaces"] = [
        {
            "adapter": "video-job",
            "input": {
                "required": True,
                "media_types": ["image/png", "text/plain"],
                "max_bytes": 1048576,
                "slots": [
                    {
                        "id": "prompt",
                        "label": "Prompt",
                        "description": "Text prompt",
                        "media_types": ["text/plain"],
                        "extensions": [".txt"],
                        "min_files": 1,
                        "max_files": 1,
                        "max_file_bytes": 16384,
                        "max_total_bytes": 16384,
                    },
                    {
                        "id": "first-image",
                        "label": "First frame",
                        "description": "Optional first frame",
                        "media_types": ["image/png"],
                        "extensions": [".png"],
                        "min_files": 0,
                        "max_files": 1,
                        "max_file_bytes": 524288,
                        "max_total_bytes": 524288,
                    },
                    {
                        "id": "last-image",
                        "label": "Last frame",
                        "description": "Optional last frame",
                        "media_types": ["image/png"],
                        "extensions": [".png"],
                        "min_files": 0,
                        "max_files": 1,
                        "max_file_bytes": 524288,
                        "max_total_bytes": 524288,
                    },
                    {
                        "id": "references",
                        "label": "References",
                        "description": "Optional references",
                        "media_types": ["image/png"],
                        "extensions": [".png"],
                        "min_files": 0,
                        "max_files": 4,
                        "max_file_bytes": 524288,
                        "max_total_bytes": 1048576,
                    },
                ],
            },
            "output": {
                "max_total_bytes": 1048576,
                "slots": [
                    {
                        "id": "video",
                        "label": "Video",
                        "description": "MP4 output",
                        "media_types": ["video/mp4"],
                        "extensions": [".mp4"],
                        "min_files": 1,
                        "max_files": 1,
                        "max_file_bytes": 1048576,
                        "max_total_bytes": 1048576,
                    }
                ],
            },
        }
    ]
    video_recipe["validation"] = {
        "serving": {
            "interface": "video-job",
            "checks": [
                {
                    "name": "video",
                    "kind": "video-job.output",
                    "request": {
                        "transport": "job",
                        "fixture": "prompt.txt",
                        "input_slots": {"prompt": "prompt.txt"},
                        "output_slot": "video",
                    },
                    "assertions": ["inference.completed", "artifact.output"],
                }
            ],
        }
    }
    video_recipe["settings"] = {
        "kind": "job",
        "knobs": {
            "width": {
                "value": 960,
                "change_effect": "none",
                "minimum": 64,
                "maximum": 2048,
                "step": 32,
            },
            "height": {
                "value": 544,
                "change_effect": "none",
                "minimum": 64,
                "maximum": 2048,
                "step": 32,
            },
            "num-frames": {
                "value": 124,
                "change_effect": "none",
                "minimum": 124,
                "maximum": 345,
                "step": 17,
            },
            "seed": {
                "value": 0,
                "change_effect": "none",
                "minimum": 0,
                "maximum": 2147483647,
            },
        },
    }
    video_recipe["runtime"]["engine"] = "diffusers"
    video_recipe["runtime"]["arguments"] = [
        {"name": "width", "setting": "width", "value": None},
        {"name": "height", "setting": "height", "value": None},
        {"name": "num-frames", "setting": "num-frames", "value": None},
        {"name": "seed", "setting": "seed", "value": None},
    ]

    image_recipe = copy.deepcopy(build)
    image_recipe["identity"]["slug"] = "synthetic-image-generation-job"
    image_recipe["interfaces"] = [
        {
            "adapter": "image-job",
            "input": {
                "required": True,
                "media_types": ["image/png", "text/plain"],
                "max_bytes": 1048576,
                "slots": [
                    {
                        "id": "prompt",
                        "label": "Prompt",
                        "description": "Text prompt",
                        "media_types": ["text/plain"],
                        "extensions": [".txt"],
                        "min_files": 1,
                        "max_files": 1,
                        "max_file_bytes": 16384,
                        "max_total_bytes": 16384,
                    },
                    {
                        "id": "image",
                        "label": "Reference image",
                        "description": "Optional edit input",
                        "media_types": ["image/png"],
                        "extensions": [".png"],
                        "min_files": 0,
                        "max_files": 2,
                        "max_file_bytes": 524288,
                        "max_total_bytes": 1048576,
                    },
                ],
            },
            "output": {
                "max_total_bytes": 1048576,
                "slots": [
                    {
                        "id": "image",
                        "label": "Image",
                        "description": "PNG output",
                        "media_types": ["image/png"],
                        "extensions": [".png"],
                        "min_files": 1,
                        "max_files": 1,
                        "max_file_bytes": 1048576,
                        "max_total_bytes": 1048576,
                    }
                ],
            },
        }
    ]
    image_recipe["validation"] = {
        "serving": {
            "interface": "image-job",
            "checks": [
                {
                    "name": "image",
                    "kind": "image-job.output",
                    "request": {
                        "transport": "job",
                        "fixture": "prompt.txt",
                        "input_slots": {"prompt": "prompt.txt"},
                        "output_slot": "image",
                    },
                    "assertions": ["inference.completed", "artifact.output"],
                }
            ],
        }
    }
    image_recipe["settings"] = {"kind": "job", "knobs": {}}
    image_recipe["runtime"]["engine"] = "image-job"
    image_recipe["runtime"]["arguments"] = []

    video_api = {
        **_api_for(video_recipe, seed),
        "api": {
            "mode": "video_generation",
            "prompt_slot": "prompt",
            "output_slot": "video",
            "first_frame_slot": "first-image",
            "last_frame_slot": "last-image",
            "reference_slot": "references",
            "references_exclude_frames": True,
            "size": {
                "kind": "width_height_knobs",
                "width_knob": "width",
                "height_knob": "height",
            },
            "length": {"kind": "frames_knob", "knob": "num-frames", "fps": 24},
            "seed_knob": "seed",
        },
    }
    image_api = {
        **_api_for(image_recipe, seed),
        "api": {
            "mode": "image_generation",
            "prompt_slot": "prompt",
            "image_slot": "image",
            "output_slot": "image",
            "size": {"kind": "fixed", "width": 1024, "height": 1024},
            "seed_knob": None,
        },
    }
    check_recipe_api(
        RecipeDefinition.model_validate(video_recipe),
        RecipeApi.model_validate(video_api),
    )
    check_recipe_api(
        RecipeDefinition.model_validate(image_recipe),
        RecipeApi.model_validate(image_api),
    )
    _write("recipe-video-generation.json", video_recipe)
    _write("recipe-image-generation.json", image_recipe)
    _write("recipe-api-video-generation.json", video_api)
    _write("recipe-api-image-generation.json", image_api)
    _invalid(
        "recipe-api-video-duplicate-slots",
        "RecipeApi",
        "input slots must be unique",
        {
            **video_api,
            "api": {**video_api["api"], "last_frame_slot": "first-image"},
        },
    )
    _invalid(
        "recipe-api-video-exclude-without-references",
        "RecipeApi",
        "references_exclude_frames needs both reference_slot and a frame slot",
        {
            **video_api,
            "api": {**video_api["api"], "reference_slot": None},
        },
    )


def _api_vectors(
    build: dict[str, Any], options: dict[str, Any], seed: dict[str, Any]
) -> None:
    """The option-aware API example, its application vectors and the refusals."""

    block = {**seed["api"], "max_input_tokens": None}
    images = {
        **block,
        "input_modalities": {**block["input_modalities"], "image": True},
    }
    api_options = {
        **_api_for(options, {**seed, "api": block}),
        "option_choices": [{"option": "vision", "value": "images", "api": images}],
    }
    for recipe, api in ((build, seed), (options, api_options)):
        recipe_model = RecipeDefinition.model_validate(recipe)
        api_model = RecipeApi.model_validate(api)
        require_api_of(api_model, recipe_model.identity)
        check_recipe_api(recipe_model, api_model)
    _write("recipe-options.json", options)
    _write("recipe-api-options.json", api_options)
    _decision_example(build, seed)
    _audio_examples(build, seed)
    _embedding_example(build, seed)
    _detection_example(build, seed)
    _realtime_example(build, seed)
    _job_api_examples(build, seed)
    options_model = RecipeDefinition.model_validate(options)
    options_api = RecipeApi.model_validate(api_options)
    vectors = []
    for choices in ({}, {"vision": "text-only"}, {"vision": "images"}):
        applied = options_api.for_choices(options_model, choices)
        vectors.append({"choices": choices, "api": applied.model_dump(mode="json")})
    _write(
        "api-vectors/option-choices.json",
        {
            "recipe": "recipe-options.json",
            "api": "recipe-api-options.json",
            "vectors": vectors,
        },
    )

    def refuse(name: str, contract: str, error: str, recipe: Any, api: Any) -> None:
        document = api if contract == "RecipeApi" else {"recipe": recipe, "api": api}
        _invalid(name, contract, error, document)

    def with_block(**changes: Any) -> dict[str, Any]:
        return {**seed, "api": {**block, **changes}}

    refuse(
        "recipe-api-missing-field",
        "RecipeApi",
        "streaming",
        options,
        {**seed, "api": {k: v for k, v in block.items() if k != "streaming"}},
    )
    refuse(
        "recipe-api-effort-default-not-a-level",
        "RecipeApi",
        "effort default must be one of its levels",
        options,
        with_block(
            reasoning={
                "kind": "always-on",
                "effort": {
                    "kind": "levels",
                    "via": "top_level",
                    "key": "reasoning_effort",
                    "levels": ["low", "high"],
                    "default": "max",
                },
            }
        ),
    )
    refuse(
        "recipe-api-two-options-carry-blocks",
        "RecipeApi",
        "at most one option may carry API blocks",
        options,
        {
            **api_options,
            "option_choices": [
                *api_options["option_choices"],
                {"option": "other", "value": "x", "api": images},
            ],
        },
    )
    refuse(
        "recipe-api-image-with-language-model-only",
        "check_recipe_api",
        "image input conflicts with --language-model-only",
        options,
        _api_for(options, {**api_options, "api": images}),
    )
    unbound = copy.deepcopy(options)
    unbound["runtime"]["arguments"][-1] = {"name": "max-model-len", "value": 1024}
    refuse(
        "recipe-api-context-unbound",
        "check_recipe_api",
        "must be bound to the context_tokens setting",
        unbound,
        api_options,
    )
    missing = copy.deepcopy(options)
    missing["runtime"]["arguments"] = [
        a for a in missing["runtime"]["arguments"] if a["name"] != "max-model-len"
    ]
    refuse(
        "recipe-api-context-argument-missing",
        "check_recipe_api",
        "no context argument (--max-model-len) is bound to context_tokens",
        missing,
        api_options,
    )
    refuse(
        "recipe-api-default-output-names-missing-argument",
        "check_recipe_api",
        "default_output_tokens names --max-tokens, which has no integer value",
        options,
        _api_for(
            options,
            {
                **seed,
                "api": {**block, "default_output_tokens": {"argument": "max-tokens"}},
            },
        ),
    )
    refuse(
        "recipe-api-identity-mismatch",
        "check_recipe_api",
        "api identity differs from its recipe",
        options,
        seed,
    )


def _audio_serving_example(build: dict[str, Any]) -> None:
    """A synthetic recipe whose checks upload audio and request speech, and refusals."""

    audio = copy.deepcopy(build)
    audio["identity"]["slug"] = "synthetic-tiny-build-audio-serving"
    seeded = audio["validation"]["serving"]["checks"][0]
    heard = {
        "name": "transcribe",
        "kind": "openai.transcription",
        "request": {
            "transport": "http-multipart",
            "method": "POST",
            "path": "/v1/audio/transcriptions",
            "fields": {
                "model": "synthetic-tiny",
                "language": "en",
                "response_format": "json",
            },
            "file": {
                "field": "file",
                "fixture": "qualification/fixtures/jfk-inaugural-10s.wav",
                "media_type": "audio/wav",
            },
        },
        "assertions": ["transcription.nonempty"],
    }
    spoken = {
        "name": "speak",
        "kind": "openai.speech",
        "request": {
            "transport": "http",
            "method": "POST",
            "path": "/v1/audio/speech",
            "body": {
                "model": "synthetic-tiny",
                "input": "The road ahead is closed. Turn back.",
                "voice": "alloy",
                "response_format": "wav",
            },
        },
        "assertions": ["speech.audio"],
    }
    audio["validation"]["serving"]["checks"] = [seeded, heard, spoken]
    RecipeDefinition.model_validate(audio)
    _write("recipe-audio-serving.json", audio)

    def refused(name: str, error: str, check: dict[str, Any]) -> None:
        document = copy.deepcopy(audio)
        document["validation"]["serving"]["checks"] = [seeded, check]
        _invalid(name, "RecipeDefinition", error, document)

    refused(
        "recipe-serving-transcription-over-json",
        "serving request transport must match serving kind",
        {**heard, "request": spoken["request"]},
    )
    refused(
        "recipe-serving-multipart-for-chat",
        "serving request transport must match serving kind",
        {**heard, "kind": "openai.chat", "assertions": ["chat.nonempty"]},
    )
    refused(
        "recipe-serving-transcription-without-assertion",
        "serving assertion is not applicable to its check kind",
        {**heard, "assertions": ["chat.nonempty"]},
    )
    for field, value in (("voice", 7), ("input", ["x"])):
        refused(
            f"recipe-serving-speech-{field}-not-text",
            "speech checks require input, voice, response_format wav",
            {
                **spoken,
                "request": {
                    **spoken["request"],
                    "body": {**spoken["request"]["body"], field: value},
                },
            },
        )
    refused(
        "recipe-serving-speech-not-wav",
        "speech checks require input, voice, response_format wav",
        {
            **spoken,
            "request": {
                **spoken["request"],
                "body": {**spoken["request"]["body"], "response_format": "mp3"},
            },
        },
    )


def main(argv: list[str] | None = None) -> int:
    argparse.ArgumentParser(description=__doc__).parse_args(argv)
    model = _read("model-definition.json")
    ModelDefinition.model_validate(model)
    lfs = _lfs_model(model)
    ModelDefinition.model_validate(lfs)
    _write("model-definition-github-lfs.json", lfs)
    build = _read("recipe-source-build.json")
    build["identity"]["slug"] = "synthetic-tiny-build"
    build["models"][0]["model"]["content_sha256"] = document_sha256(model)

    job = copy.deepcopy(build)
    job["identity"]["slug"] = "synthetic-image-job"
    job["interfaces"] = [
        {
            "adapter": "image-job",
            "output": {
                "max_total_bytes": 1048576,
                "slots": [
                    {
                        "id": "image",
                        "label": "Image",
                        "description": "PNG output",
                        "media_types": ["image/png"],
                        "extensions": [".png"],
                        "min_files": 1,
                        "max_files": 1,
                        "max_file_bytes": 1048576,
                        "max_total_bytes": 1048576,
                    }
                ],
            },
        }
    ]
    job["validation"] = {
        "serving": {
            "interface": "image-job",
            "checks": [
                {
                    "name": "image",
                    "kind": "image-job.output",
                    "request": {
                        "transport": "job",
                        "fixture": "blank",
                        "output_slot": "image",
                    },
                    "assertions": ["inference.completed", "artifact.output"],
                }
            ],
        },
    }
    job["settings"] = {
        "kind": "job",
        "knobs": {
            "num-frames": {
                "value": 141,
                "change_effect": "none",
                "minimum": 13,
                "maximum": 345,
                "step": 8,
            },
            "style": {
                "value": "street",
                "change_effect": "none",
                "allowed_values": ["street", "studio"],
            },
        },
    }
    job["runtime"]["arguments"] += [
        {"name": "num-frames", "setting": "num-frames", "value": None},
        {"name": "style", "setting": "style", "value": None},
    ]
    job["runtime"]["engine"] = "image-job"

    dual = copy.deepcopy(build)
    dual["identity"]["slug"] = "synthetic-tiny-build-dual"
    role = copy.deepcopy(dual["topology"]["roles"][0])
    role.update(name="worker", endpoint_owner=False)
    dual["topology"].update(
        node_count=2,
        roles=[dual["topology"]["roles"][0], role],
        parallelism={"tensor": 2, "pipeline": 1, "data": 1, "backend": "nccl"},
        start_order=["worker", "entrypoint"],
    )
    dual["models"][0]["files"][0]["roles"] = ["entrypoint", "worker"]
    for name, document in (
        ("recipe-source-build.json", build),
        ("recipe-job.json", job),
        ("recipe-dual.json", dual),
    ):
        RecipeDefinition.model_validate(document)
        _write(name, document)
    build_display = _read("recipe-display-source-build.json")
    model_display = _read("model-display.json")
    _display_vectors(
        {"source-build": build, "job": job, "dual": dual},
        {"": model, "-github-lfs": lfs},
        {
            "source-build": build_display,
            "job": {
                **build_display,
                "identity": {
                    **build_display["identity"],
                    "slug": "synthetic-image-job",
                },
                "title": "Synthetic image job",
                "description": "Synthetic image job example.",
                "knobs": {
                    "num-frames": {
                        "label": "Frames",
                        "description": "Video length in frames.",
                        "unit": "frames",
                    },
                    "style": {"label": "Style"},
                },
            },
            "dual": {
                **build_display,
                "identity": {
                    **build_display["identity"],
                    "slug": "synthetic-tiny-build-dual",
                },
                "title": "Synthetic Tiny build (two nodes)",
            },
        },
        {
            "": model_display,
            "-github-lfs": {
                **model_display,
                "identity": {**model_display["identity"], "slug": "synthetic-tiny-lfs"},
                "description": "A Git LFS model used only for contract examples.",
            },
        },
    )
    _audio_serving_example(build)
    options = _options_recipe(build)
    _api_vectors(build, options, _read("recipe-api-source-build.json"))
    _option_memory_example(options)
    return 0

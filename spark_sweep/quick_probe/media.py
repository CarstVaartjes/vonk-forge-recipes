"""Lanes of the other served modes: an image question, embeddings, speech, transcription.

Each sends one fixed request (embeddings: a warm batch first, unscored) and scores the
whole answer's time. The image and the clip are the qualification fixtures the smoke
cases use; the texts are the probe's own (``corpus``).
"""

from __future__ import annotations

import base64
from pathlib import Path
from typing import Any

from vonk_forge_contracts import QuickProbeGap, QuickProbeLane
from vonk_forge_contracts.api import AudioSpeechApi
from vonk_forge_contracts.quick_probe import (
    LatencyMeasure,
    QuickProbeLaneResult,
    RealTimeMeasure,
    ThroughputMeasure,
)
from vonk_forge_contracts.recipe import wav_facts

from ..smoke import encode_multipart
from . import corpus
from .bodies import answer_body
from .budget import Budget
from .client import ProbeClient, ProbeGapError
from .decode import ms
from .plan import EMBEDDING_BATCH, ProbePlan

FIXTURES = Path(__file__).resolve().parents[2] / "qualification" / "fixtures"
IMAGE = FIXTURES / "digit7.png"
CLIP = FIXTURES / "jfk-inaugural-10s.wav"
MEDIA_SECONDS = 90.0


def _result(lane: QuickProbeLane, measure: Any) -> list[QuickProbeLaneResult]:
    return [QuickProbeLaneResult(lane=lane, measure=measure)]


def vision(
    plan: ProbePlan, client: ProbeClient, budget: Budget
) -> list[QuickProbeLaneResult]:
    image = base64.b64encode(IMAGE.read_bytes()).decode()
    message = {
        "role": "user",
        "content": [
            {"type": "text", "text": corpus.VISION_TASK},
            {
                "type": "image_url",
                "image_url": {"url": f"data:image/png;base64,{image}"},
            },
        ],
    }
    reply = client.post_json(
        "/chat/completions", answer_body(plan, [message]), budget.timeout(MEDIA_SECONDS)
    )
    if not isinstance(reply.document, dict):
        raise ProbeGapError(QuickProbeGap.INVALID_REPLY, "not a chat completion")
    usage = reply.document.get("usage")
    tokens = usage.get("completion_tokens") if isinstance(usage, dict) else None
    return _result(
        QuickProbeLane.VISION,
        LatencyMeasure(
            latency_ms=ms(reply.seconds),
            output_tokens=tokens if isinstance(tokens, int) else None,
        ),
    )


def embedding(
    plan: ProbePlan, client: ProbeClient, budget: Budget
) -> list[QuickProbeLaneResult]:
    texts = corpus.embedding_texts(EMBEDDING_BATCH)
    body = {"model": plan.alias, "input": texts}
    client.post_json(
        "/embeddings", {**body, "input": texts[:1]}, budget.timeout(MEDIA_SECONDS)
    )
    reply = client.post_json("/embeddings", body, budget.timeout(MEDIA_SECONDS))
    data = reply.document.get("data") if isinstance(reply.document, dict) else None
    if not isinstance(data, list) or len(data) != len(texts):
        raise ProbeGapError(QuickProbeGap.INVALID_REPLY, "not one embedding per text")
    if reply.seconds <= 0:
        raise ProbeGapError(QuickProbeGap.INVALID_REPLY, "no measurable time")
    return _result(
        QuickProbeLane.EMBEDDING,
        ThroughputMeasure(
            items=len(texts),
            items_per_second=round(len(texts) / reply.seconds, 2),
            latency_ms=ms(reply.seconds),
        ),
    )


def _real_time(
    lane: QuickProbeLane, audio: float, seconds: float
) -> list[QuickProbeLaneResult]:
    return _result(
        lane,
        RealTimeMeasure(
            audio_seconds=round(audio, 3),
            latency_ms=ms(seconds),
            real_time_factor=round(seconds / audio, 3),
        ),
    )


def speech(
    plan: ProbePlan, client: ProbeClient, budget: Budget
) -> list[QuickProbeLaneResult]:
    api = plan.api
    assert isinstance(api, AudioSpeechApi)
    body = {
        "model": plan.alias,
        "input": corpus.SPEECH_TEXT[: api.max_input_chars],
        "voice": api.voices[0],
        "response_format": "wav",
    }
    reply = client.post_json("/audio/speech", body, budget.timeout(MEDIA_SECONDS))
    facts = wav_facts(reply.raw)
    if facts is None or facts.seconds <= 0:
        raise ProbeGapError(QuickProbeGap.INVALID_REPLY, "the answer is no WAV")
    return _real_time(QuickProbeLane.SPEECH, facts.seconds, reply.seconds)


def transcription(
    plan: ProbePlan, client: ProbeClient, budget: Budget
) -> list[QuickProbeLaneResult]:
    clip = CLIP.read_bytes()
    facts = wav_facts(clip)
    assert facts is not None  # the committed fixture decodes
    data, kind = encode_multipart(
        {
            "fields": {"model": plan.alias, "response_format": "json"},
            "file": {
                "field": "file",
                "name": CLIP.name,
                "media_type": "audio/wav",
                "data": base64.b64encode(clip).decode(),
            },
        }
    )
    reply = client.post_bytes(
        "/audio/transcriptions", data, kind, budget.timeout(MEDIA_SECONDS)
    )
    text = reply.document.get("text") if isinstance(reply.document, dict) else None
    if not isinstance(text, str) or not text.strip():
        raise ProbeGapError(QuickProbeGap.NO_OUTPUT, "no transcript")
    return _real_time(QuickProbeLane.TRANSCRIPTION, facts.seconds, reply.seconds)

"""Every closed set a reader keeps unknown words of (``KeepUnrecognised``).

The contract owns these words. A producer refuses a word this release does not
list; a consumer reader keeps it as an ``UnrecognisedWord`` and does not act on
it, so a newer minor may add a member. A new capability is a member of
:class:`CapabilityName`, its entry in one of the role tuples (``_UNDERSTANDING``,
``_GENERATORS``, ``_OTHER``) and a ``CAPABILITY_TEXT`` row. The
sets the platform executes live in :mod:`vonk_forge_contracts.executed`.
``tools/check-closed-sets`` keeps every closed set in one of the two modules.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Literal


class CapabilityRole(StrEnum):
    # The Model reads a non-text input modality (image, audio or video).
    UNDERSTANDING = "understanding"
    # The Model produces or edits something other than text or code.
    GENERATOR = "generator"
    # Everything else: text and code output, serving features, classifiers.
    OTHER = "other"


class CapabilityName(StrEnum):
    THREE_D_GENERATION = "3d-generation"
    AUDIO_GENERATION = "audio-generation"
    AUDIO_UNDERSTANDING = "audio-understanding"
    BACKGROUND_REMOVAL = "background-removal"
    CHAT = "chat"
    CODE_GENERATION = "code-generation"
    DECISION = "decision"
    EMBEDDING = "embedding"
    IMAGE_EDITING = "image-editing"
    IMAGE_GENERATION = "image-generation"
    IMAGE_UNDERSTANDING = "image-understanding"
    IMAGE_UPSCALING = "image-upscaling"
    MATERIAL_ESTIMATION = "material-estimation"
    MOTION_CAPTURE = "motion-capture"
    MOTION_GENERATION = "motion-generation"
    OBJECT_DETECTION = "object-detection"
    OCR = "ocr"
    PARAMETRIC_BODY_MODEL = "parametric-body-model"
    PERSON_DETECTION = "person-detection"
    POSE_ESTIMATION = "pose-estimation"
    REASONING = "reasoning"
    RETOPOLOGY = "retopology"
    SEGMENTATION = "segmentation"
    SPECULATIVE_DECODING = "speculative-decoding"
    SPEECH_RECOGNITION = "speech-recognition"
    TEXT_GENERATION = "text-generation"
    TEXT_TO_SPEECH = "text-to-speech"
    TOOL_USE = "tool-use"
    VIDEO_GENERATION = "video-generation"
    VIDEO_UNDERSTANDING = "video-understanding"
    VOICE_CLONING = "voice-cloning"
    VOICE_DESIGN = "voice-design"

    @property
    def role(self) -> CapabilityRole:
        return CAPABILITY_ROLES[self]


_UNDERSTANDING = (
    CapabilityName.AUDIO_UNDERSTANDING,
    CapabilityName.IMAGE_UNDERSTANDING,
    CapabilityName.VIDEO_UNDERSTANDING,
)
_GENERATORS = (
    CapabilityName.THREE_D_GENERATION,
    CapabilityName.AUDIO_GENERATION,
    CapabilityName.BACKGROUND_REMOVAL,
    CapabilityName.IMAGE_EDITING,
    CapabilityName.IMAGE_GENERATION,
    CapabilityName.IMAGE_UPSCALING,
    CapabilityName.MATERIAL_ESTIMATION,
    CapabilityName.MOTION_CAPTURE,
    CapabilityName.MOTION_GENERATION,
    CapabilityName.PARAMETRIC_BODY_MODEL,
    CapabilityName.RETOPOLOGY,
    CapabilityName.TEXT_TO_SPEECH,
    CapabilityName.VIDEO_GENERATION,
    CapabilityName.VOICE_CLONING,
    CapabilityName.VOICE_DESIGN,
)
_OTHER = (
    CapabilityName.CHAT,
    CapabilityName.CODE_GENERATION,
    CapabilityName.DECISION,
    CapabilityName.EMBEDDING,
    CapabilityName.OBJECT_DETECTION,
    CapabilityName.OCR,
    CapabilityName.PERSON_DETECTION,
    CapabilityName.POSE_ESTIMATION,
    CapabilityName.REASONING,
    CapabilityName.SEGMENTATION,
    CapabilityName.SPECULATIVE_DECODING,
    CapabilityName.SPEECH_RECOGNITION,
    CapabilityName.TEXT_GENERATION,
    CapabilityName.TOOL_USE,
)

# The one classification; every name has an explicit entry.
CAPABILITY_ROLES: dict[CapabilityName, CapabilityRole] = {
    **dict.fromkeys(_UNDERSTANDING, CapabilityRole.UNDERSTANDING),
    **dict.fromkeys(_GENERATORS, CapabilityRole.GENERATOR),
    **dict.fromkeys(_OTHER, CapabilityRole.OTHER),
}


class CapabilityCategory(StrEnum):
    LANGUAGE = "language"
    CODE = "code"
    VISION = "vision"
    IMAGE = "image"
    VIDEO = "video"
    AUDIO = "audio"
    THREE_D = "3d"
    OTHER = "other"


Modality = Literal["text", "image", "audio", "video", "3d", "embeddings"]


#: How a Model's weights relate to its release: the vendor's own released
#: checkpoint (``base``), the same weights in another format or bit-width
#: (``quantization``), or different weights such as a prune, distill or tune
#: (``derivative``).
VariantKind = Literal["base", "quantization", "derivative"]


Alignment = Literal[
    "standard", "abliterated", "derisked", "other-modified", "unspecified"
]


Endpoint = Literal[
    "/v1/chat/completions", "/v1/completions", "/v1/responses", "/v1/messages"
]


# The upload formats of OpenAI's transcription endpoint.
AudioInputFormat = Literal[
    "flac", "m4a", "mp3", "mp4", "mpeg", "mpga", "ogg", "wav", "webm"
]


TranscriptionResponseFormat = Literal[
    "json", "text", "srt", "verbose_json", "vtt", "diarized_json"
]


# OpenAI createSpeech response formats.
SpeechResponseFormat = Literal["mp3", "opus", "aac", "flac", "wav", "pcm"]


TimestampGranularity = Literal["word", "segment"]


# OpenAI createEmbedding encoding formats.
EmbeddingEncodingFormat = Literal["float", "base64"]


# What a detection route finds, as the engine names its task: boxes of a fixed
# class list (``detect``), boxes with body keypoints (``pose``), or boxes of the
# classes the request names in free text (``open_vocab``).
DetectionTask = Literal["detect", "pose", "open_vocab"]


# The audio formats of OpenAI's Realtime WebSocket: ``pcm16`` is PCM16LE mono at
# 24 kHz, the two G.711 laws run at 8 kHz.
RealtimeAudioFormat = Literal["pcm16", "g711_ulaw", "g711_alaw"]


# How a realtime route ends the user's turn by itself. A manual commit is always
# served and is not listed.
TurnDetectionKind = Literal["server_vad", "semantic_vad"]


ToolChoice = Literal["auto", "none", "required", "named"]


ReasoningDefault = Literal["on", "off", "model"]


RequestPlacement = Literal["chat_template_kwargs", "top_level"]


class DecisionAttentionLayout(StrEnum):
    """How a decision engine reads the state against the questions.

    The request names it at ``read_kwargs.decision_attention_layout``, as vLLM's
    NemotronForDecision does. A route serves the default and the layouts its API
    block lists (``DecisionApi.decision_attention_layouts``).
    """

    # The default, accurate read: the context is read once per question, the
    # state and its question attending to each other. Every decision route serves it.
    STATE_SEES_OWN_QUESTION = "state_sees_own_question"
    # The fast, packed read: the context is read once for all questions (the state
    # attends to itself, each question to the state and itself).
    STATE_SEES_NO_QUESTIONS = "state_sees_no_questions"


class QualificationStatus(StrEnum):
    WORKING = "Working"
    RECHECK = "Re-check: worked before"
    FIX_TO_VERIFY = "Fix to verify"
    FAILED_RECIPE = "Failed: recipe"
    BLOCKED_PLATFORM = "Blocked: platform"
    UNTESTED = "Untested"
    CANNOT_TEST = "Can't test here"
    TESTING = "Testing now"
    NOT_YET_VERIFIED = "Not yet verified"


class QualificationOutcome(StrEnum):
    PASSED = "passed"
    FAILED = "failed"


class QualificationBlame(StrEnum):
    RECIPE = "recipe"
    PLATFORM = "platform"


class QualificationCauseCode(StrEnum):
    HARDWARE_PASS = "qualification.hardware_pass"
    RECIPE_FAILURE = "qualification.recipe_failure"
    PLATFORM_FAILURE = "qualification.platform_failure"
    RUNTIME_EXIT = "recipe.runtime_exit"
    RUNTIME_OOM = "recipe.runtime_oom"
    MODEL_INTEGRITY = "model.digest_mismatch"
    RECIPE_INTEGRITY = "recipe.digest_mismatch"
    INVALID_DEFINITION = "recipe.invalid_definition"
    INVALID_DOCUMENT = "recipe.invalid_document"
    INVALID_OPTION = "recipe.invalid_option"
    BUILD_POLICY = "dockerfile.heredoc_forbidden"
    SERVING_ASSERTION = "qualification.serving_assertion"
    JOB_FAILURE = "qualification.job_failure"


class QualificationSummary(StrEnum):
    PASSED = "Hardware checks passed"
    RECIPE_FAILED = "Recipe checks failed; needs fix"
    PLATFORM_FAILED = "Platform issue under fix"
    RUNTIME_EXIT = "Recipe runtime exited; needs fix"
    RUNTIME_OOM = "Recipe runtime exceeded available memory; needs fix"
    MODEL_INTEGRITY = "Model content integrity check failed; needs fix"
    INVALID_RECIPE = "Recipe definition or build policy check failed; needs fix"
    SERVING_ASSERTION = "Serving checks failed; needs fix"
    JOB_FAILURE = "Artifact job failed; needs fix"


class QualificationQualityNote(StrEnum):
    ANSWER_VARIANCE = "Model output differed from the expected answer"
    # The route's facts claim structured output, but a ``json_schema`` request was
    # refused or answered outside the schema: the capability fact needs correcting.
    STRUCTURED_OUTPUT_NOT_HONOURED = "Route did not honour response_format"
    CARRIED = "Carried from the identical document before the display split"
    CARRIED_MODEL_FACTS = (
        "Carried from the identical execution document before the Model facts split"
    )
    # A document whose execution bytes did not change, re-digested by a contract
    # move (only its Model pins differ): its evidence is the old digest's.
    CARRIED_IDENTICAL_EXECUTION = "Carried from the identical execution document"


class QualificationChange(StrEnum):
    RECIPE = "recipe"
    IMAGE = "image"
    SOURCE = "source"
    MODEL = "model"


class QualificationUnverifiedReason(StrEnum):
    NEVER_TESTED = "never tested"
    NEEDS_SPARKS = "needs more Sparks"
    PLATFORM_ISSUE = "platform issue under fix"
    INCOMPLETE_PROVENANCE = "historical platform or runtime identity unavailable"


class QualificationHardware(StrEnum):
    GB10 = "GB10"


class QualificationTopology(StrEnum):
    SINGLE = "single"
    MULTI = "multi"


PublishedStatus = Literal[
    QualificationStatus.WORKING,
    QualificationStatus.RECHECK,
    QualificationStatus.FIX_TO_VERIFY,
    QualificationStatus.FAILED_RECIPE,
    QualificationStatus.NOT_YET_VERIFIED,
]


# Which request field a context limit applies to.
ContextBasis = Literal["context", "slot_context"]


class QuickProbeSuite(StrEnum):
    """The probe's version. A new prompt, size or lane is a new suite."""

    QUICK_1 = "quick-1"


class QuickProbeLane(StrEnum):
    """One measured aspect of a serving recipe."""

    DECODE_CODE = "decode-code"  # a code answer: warm decode rate
    DECODE_PROSE = "decode-prose"  # a prose answer: warm decode rate
    PREFILL_8K = "prefill-8k"  # an ~8K-token prompt, then the same bytes again
    PREFILL_32K = "prefill-32k"  # an ~32K-token prompt, then the same bytes again
    NEEDLE_32K = "needle-32k"  # one fact hidden in the 32K prompt, asked back
    BURST_C4 = "burst-c4"  # up to four mid-size requests started one second apart
    TOOL_CALL = "tool-call"  # one request that should answer with a tool call
    VISION = "vision"  # one request with a small image
    EMBEDDING = "embedding"  # one batch of short texts
    SPEECH = "speech"  # one paragraph spoken
    TRANSCRIPTION = "transcription"  # one fixed ten-second clip transcribed


class QuickProbeGap(StrEnum):
    """Why a lane has no measure: never the recipe's verdict."""

    BUDGET = "budget"  # the probe's time ran out before the lane finished
    REFUSED = "refused"  # the route answered with a final HTTP error
    BUSY = "busy"  # the route answered with a temporary HTTP error
    NO_ANSWER = "no-answer"  # no answer: a transport error or a timeout
    NO_OUTPUT = "no-output"  # an answer without the output the lane measures
    INVALID_REPLY = "invalid-reply"  # a 2xx body that is not the shape asked for
    ENDED = "ended"  # the run or the lane ended before the lane finished

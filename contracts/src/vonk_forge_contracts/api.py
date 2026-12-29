"""The API facts of a Recipe's served route, as its own small contract.

A ``RecipeApi`` states what a client may rely on when it calls the route a
recipe serves: token limits, input modalities, reasoning control, tool use,
structured output and endpoints, or for an audio route the uploads, voices and
responses its LiteLLM audio endpoint takes. It never carries execution data, and it has no
digest of its own: the signed index that transports it is verified at ingress.

The document lives in ``api/recipes/<slug>.json``, never in the Recipe, so the
recipe's ``content_sha256`` (its execution identity) and every qualification
record keyed by it stay as they are. A document is optional at contract level;
a route without one publishes no gateway facts.

A block is named by the LiteLLM ``model_info.mode`` its route publishes
(``chat``, ``audio_transcription``, ``audio_speech``, ``embedding``,
``realtime``, ``video_generation``, ``image_generation``; ``decision`` and
``detection`` are ours, as LiteLLM has no equivalent). An audio, embedding,
detection, realtime, video or image mode has its endpoint(s) fixed by mode, so
its block carries no ``endpoints`` field: the consumer derives it from the mode.

Every field a block was born with is required: "not applicable" is written down
(``false``, ``{"kind": "none"}``, ``null``), never left out. A field added later is
born optional and absent when unset (``DecisionApi.decision_attention_layouts``),
so documents written before it stay valid. A block is discriminated by
``mode``. An option choice that changes any API fact carries its own complete
block in ``option_choices``; it replaces the base block as a whole, the way the
choice's runtime arguments replace base arguments (``RecipeApi.for_choices``).

Strict ``model_validate`` is for this repository's files and output (an unknown
``mode`` is refused); a consumer reader keeps one as ``UnrecognisedApiBlock``, a
marker with no facts, as it keeps any word the block cannot stand without;
``read_recipe_api`` ignores unknown fields and is only for consumers of a
published index. ``require_api_of`` is the one identity rule. The facts that
must agree with a recipe's runtime or its Models are checked in ``api_checks``.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Annotated, Any, Literal, get_args

from pydantic import (
    BaseModel,
    ConfigDict,
    Discriminator,
    Field,
    GetCoreSchemaHandler,
    GetJsonSchemaHandler,
    StrictBool,
    StrictInt,
    StrictStr,
    Tag,
    TypeAdapter,
    ValidationInfo,
    field_validator,
    model_validator,
)
from pydantic.json_schema import JsonSchemaValue
from pydantic_core import core_schema

from vonk_forge_contracts.recipe import (
    Identifier,
    RecipeDefinition,
    RecipeIdentity,
    Scalar,
)
from vonk_forge_contracts.shown import (
    AudioInputFormat,
    ContextBasis,
    DecisionAttentionLayout,
    DetectionTask,
    EmbeddingEncodingFormat,
    Endpoint,
    RealtimeAudioFormat,
    ReasoningDefault,
    RequestPlacement,
    SpeechResponseFormat,
    TimestampGranularity,
    ToolChoice,
    TranscriptionResponseFormat,
    TurnDetectionKind,
)
from vonk_forge_contracts.systemone import DecisionAttentionLayoutWord
from vonk_forge_contracts.unrecognised import (
    KeepUnrecognised,
    UnrecognisedWord,
    is_reading,
)


class _ApiContract(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


# The largest upload a transcription route may declare. The gateway's edge
# admits exactly this much on /v1/audio/transcriptions, so any declared limit
# is the engine's to enforce, never an edge refusal.
MAX_AUDIO_FILE_BYTES = 268_435_456
Iso639_1 = Annotated[StrictStr, Field(pattern=r"^[a-z]{2}$")]
VoiceName = Annotated[StrictStr, Field(min_length=1, max_length=64)]
_Key = Annotated[StrictStr, Field(min_length=1, max_length=64)]
# An OpenAI request parameter name the route refuses: a non-empty, stripped
# ASCII identifier (``max_completion_tokens``, ``top_p``, ...).
_ParameterWord = Annotated[
    StrictStr,
    Field(min_length=1, max_length=64, pattern=r"^[A-Za-z_][A-Za-z0-9_.-]*$"),
]
# A word a newer minor may add: a consumer reader keeps it (``UnrecognisedWord``)
# and does not act on it. Discriminators (``kind``) stay closed; a reader keeps an
# unknown API ``mode`` as an ``UnrecognisedApiBlock`` marker. Lists
# of these words carry no length cap (their uniqueness bounds them), so a newer
# minor's extra word never overflows an older reader's list.
_EndpointWord = Annotated[Endpoint | UnrecognisedWord, KeepUnrecognised]
_AudioInputWord = Annotated[AudioInputFormat | UnrecognisedWord, KeepUnrecognised]
_TranscriptionFormatWord = Annotated[
    TranscriptionResponseFormat | UnrecognisedWord, KeepUnrecognised
]
_SpeechFormatWord = Annotated[SpeechResponseFormat | UnrecognisedWord, KeepUnrecognised]
_GranularityWord = Annotated[TimestampGranularity | UnrecognisedWord, KeepUnrecognised]
_EmbeddingFormatWord = Annotated[
    EmbeddingEncodingFormat | UnrecognisedWord, KeepUnrecognised
]
_DetectionTaskWord = Annotated[DetectionTask | UnrecognisedWord, KeepUnrecognised]
_RealtimeFormatWord = Annotated[
    RealtimeAudioFormat | UnrecognisedWord, KeepUnrecognised
]
_TurnDetectionWord = Annotated[TurnDetectionKind | UnrecognisedWord, KeepUnrecognised]
_ToolChoiceWord = Annotated[ToolChoice | UnrecognisedWord, KeepUnrecognised]
_ReasoningDefaultWord = Annotated[ReasoningDefault | UnrecognisedWord, KeepUnrecognised]
_PlacementWord = Annotated[RequestPlacement | UnrecognisedWord, KeepUnrecognised]
_RemainingWord = Annotated[ContextBasis | UnrecognisedWord, KeepUnrecognised]


class ApiTokenValue(_ApiContract):
    value: StrictInt = Field(ge=1)


class ApiTokenSetting(_ApiContract):
    """Bound to the recipe setting of the same name, as ``RecipeRuntimeArgument``."""

    setting: Literal["context_tokens"]


ApiTokenBound = ApiTokenValue | ApiTokenSetting


class ApiTokenArgument(_ApiContract):
    """The server default is the value of this runtime argument.

    The number is never copied here: it is read from the recipe's arguments (as
    the option choice in force sets them), so it cannot drift from the launch.
    """

    argument: StrictStr = Field(pattern=r"^[A-Za-z][A-Za-z0-9_-]{0,63}$")


class ApiRemainingContext(_ApiContract):
    """No server default: the request may use what the context still holds."""

    remaining: _RemainingWord


class ApiInputModalities(_ApiContract):
    text: StrictBool
    image: StrictBool
    video: StrictBool
    audio: StrictBool
    pdf: StrictBool


class ApiReasoningEffortLevels(_ApiContract):
    """The request names one of ``levels`` at ``key``; another value may be refused.

    ``default`` is the level in force when the request names none. Only the
    names a client chooses from are listed: an engine's own numeric scale behind
    them (an integer or float alias) is not.
    """

    kind: Literal["levels"]
    via: _PlacementWord
    key: _Key
    levels: list[_Key] = Field(min_length=1, max_length=16)
    default: _Key

    @model_validator(mode="after")
    def default_is_a_level(self) -> ApiReasoningEffortLevels:
        if len(self.levels) != len(set(self.levels)):
            raise ValueError("effort levels must be unique")
        if self.default not in self.levels:
            raise ValueError("effort default must be one of its levels")
        return self


class ApiReasoningEffortText(_ApiContract):
    """The route takes any string at ``key`` (the template writes it into the prompt).

    ``default`` is the text in force when the request sets none; ``null`` when
    then no effort is written and the checkpoint decides.
    """

    kind: Literal["text"]
    via: _PlacementWord
    key: _Key
    default: _Key | None


ApiReasoningEffort = Annotated[
    ApiReasoningEffortLevels | ApiReasoningEffortText, Field(discriminator="kind")
]


class ApiReasoningNone(_ApiContract):
    kind: Literal["none"]


class ApiReasoningAlwaysOn(_ApiContract):
    """No request turns reasoning off; the checkpoint may still skip it on a turn."""

    kind: Literal["always-on"]
    effort: ApiReasoningEffort | None


class ApiReasoningSwitch(_ApiContract):
    """Thinking can be turned on and off per request.

    ``keys`` are the alternative request keys the route reads (any one works);
    ``default`` is what the route does when the request says nothing, and
    ``model`` when the checkpoint decides.
    """

    kind: Literal["switch"]
    via: _PlacementWord
    keys: list[_Key] = Field(min_length=1, max_length=4)
    on: Scalar
    off: Scalar
    default: _ReasoningDefaultWord
    effort: ApiReasoningEffort | None

    @model_validator(mode="after")
    def distinct_values(self) -> ApiReasoningSwitch:
        if len(self.keys) != len(set(self.keys)):
            raise ValueError("switch keys must be unique")
        if self.on == self.off:
            raise ValueError("switch on and off values must differ")
        return self


ApiReasoning = Annotated[
    ApiReasoningNone | ApiReasoningAlwaysOn | ApiReasoningSwitch,
    Field(discriminator="kind"),
]


class ApiToolsNone(_ApiContract):
    kind: Literal["none"]


class ApiToolsSupported(_ApiContract):
    """Function calling works.

    ``tool_choice`` lists the choices the route enforces. ``none`` is always
    honoured, so it is implied and never listed. An empty list means non-auto
    choices are accepted but not enforced (a prompt nudge, or ignored). An
    unlisted value may be refused (HTTP 400).
    """

    kind: Literal["supported"]
    tool_choice: list[_ToolChoiceWord]
    parallel_calls: StrictBool

    @field_validator("tool_choice")
    @classmethod
    def unique_choices(
        cls, value: list[ToolChoice | UnrecognisedWord]
    ) -> list[ToolChoice | UnrecognisedWord]:
        if len(value) != len(set(value)):
            raise ValueError("tool_choice values must be unique")
        return value


ApiTools = Annotated[ApiToolsNone | ApiToolsSupported, Field(discriminator="kind")]


class ChatApi(_ApiContract):
    mode: Literal["chat"]
    max_output_tokens: ApiTokenBound
    default_output_tokens: ApiTokenValue | ApiTokenArgument | ApiRemainingContext
    # Null: the prompt may fill the context. A number is the engine's own lower
    # prompt cap (TRT-LLM without chunked prefill, a llama.cpp slot's share).
    max_input_tokens: StrictInt | None = Field(ge=1)
    input_modalities: ApiInputModalities
    audio_output: StrictBool
    reasoning: ApiReasoning
    tools: ApiTools
    structured_output: StrictBool
    system_messages: StrictBool
    streaming: StrictBool
    endpoints: list[_EndpointWord] = Field(min_length=1)
    # Request parameters this route refuses (HTTP 400); the gateway leaves them
    # out of ``supported_openai_params``. Absent or empty: none are declared.
    refused_request_parameters: list[_ParameterWord] = Field(default_factory=list)

    @model_validator(mode="after")
    def text_in_and_unique_endpoints(self) -> ChatApi:
        if not self.input_modalities.text:
            raise ValueError("a chat route takes text input")
        if len(self.endpoints) != len(set(self.endpoints)):
            raise ValueError("endpoints must be unique")
        _unique(list(self.refused_request_parameters), "refused_request_parameters")
        return self


class DecisionApi(_ApiContract):
    """A route serving ``POST /v1/systemone``; it has no chat-shaped facts.

    ``decision_attention_layouts`` lists the layouts the route serves besides the
    default ``state_sees_own_question``, which every decision route serves and
    none lists. The gateway refuses a request that names an unlisted layout.
    """

    mode: Literal["decision"]
    max_input_tokens: StrictInt | None = Field(ge=1)
    input_modalities: ApiInputModalities
    decision_attention_layouts: list[DecisionAttentionLayoutWord] = Field(
        default_factory=list
    )

    @model_validator(mode="after")
    def consistent(self) -> DecisionApi:
        if not self.input_modalities.text:
            raise ValueError("a decision route takes text input")
        _unique(list(self.decision_attention_layouts), "decision_attention_layouts")
        if DecisionAttentionLayout.STATE_SEES_OWN_QUESTION in (
            self.decision_attention_layouts
        ):
            raise ValueError("the default layout is always served and never listed")
        return self


def _unique(values: list[str], label: str) -> None:
    if len(values) != len(set(values)):
        raise ValueError(f"{label} must be unique")


class AudioTranscriptionApi(_ApiContract):
    """A route serving ``POST /v1/audio/transcriptions``: one audio upload in.

    The input is audio by mode, so the block has no modalities or token limits.
    ``max_file_bytes`` and ``max_audio_seconds`` are the engine's own upload and
    decode limits (``null``: the engine states no duration limit); ``languages``
    are the ISO 639-1 values of OpenAI's ``language`` parameter the engine
    accepts. ``prompt`` and ``temperature`` say whether the engine honours those
    OpenAI parameters; no ``timestamp_granularities`` means none are offered.
    """

    mode: Literal["audio_transcription"]
    input_formats: list[_AudioInputWord] = Field(min_length=1)
    max_file_bytes: StrictInt = Field(ge=1, le=MAX_AUDIO_FILE_BYTES)
    max_audio_seconds: StrictInt | None = Field(ge=1)
    languages: list[Iso639_1] = Field(min_length=1, max_length=256)
    response_formats: list[_TranscriptionFormatWord] = Field(min_length=1)
    prompt: StrictBool
    timestamp_granularities: list[_GranularityWord]
    temperature: StrictBool

    @model_validator(mode="after")
    def unique_lists(self) -> AudioTranscriptionApi:
        _unique(list(self.input_formats), "input_formats")
        _unique(self.languages, "languages")
        _unique(list(self.response_formats), "response_formats")
        _unique(list(self.timestamp_granularities), "timestamp_granularities")
        return self


class AudioSpeechApi(_ApiContract):
    """A route serving ``POST /v1/audio/speech``: text in, audio bytes out.

    ``voices`` are the values of OpenAI's ``voice`` parameter; the first is the
    route's health-check voice. ``instructions`` and ``speed`` say whether the
    engine honours those OpenAI parameters. ``max_input_chars`` bounds ``input``.
    """

    mode: Literal["audio_speech"]
    voices: list[VoiceName] = Field(min_length=1, max_length=256)
    response_formats: list[_SpeechFormatWord] = Field(min_length=1)
    instructions: StrictBool
    speed: StrictBool
    max_input_chars: StrictInt = Field(ge=1)

    @model_validator(mode="after")
    def unique_lists(self) -> AudioSpeechApi:
        _unique(self.voices, "voices")
        _unique(list(self.response_formats), "response_formats")
        return self


class EmbeddingApi(_ApiContract):
    """A route serving ``POST /v1/embeddings``: input in, one vector per input out.

    The mode fixes the endpoint, so the block has no ``endpoints`` field.
    ``max_input_tokens`` is the engine's sequence limit (an embedding recipe's
    settings have no ``context_tokens``). ``input_modalities`` states what the
    route takes through the gateway. ``output_dimensions`` is the native vector
    size; ``matryoshka_min_dimensions`` is ``null`` when the request's
    ``dimensions`` is not honoured, else the smallest size the engine truncates
    to (any size from it up to ``output_dimensions``).
    """

    mode: Literal["embedding"]
    max_input_tokens: StrictInt = Field(ge=1)
    input_modalities: ApiInputModalities
    output_dimensions: StrictInt = Field(ge=1)
    matryoshka_min_dimensions: StrictInt | None = Field(ge=1)
    encoding_formats: list[_EmbeddingFormatWord] = Field(min_length=1)

    @model_validator(mode="after")
    def consistent(self) -> EmbeddingApi:
        if not self.input_modalities.text:
            raise ValueError("an embedding route takes text input")
        if (
            self.matryoshka_min_dimensions is not None
            and self.matryoshka_min_dimensions > self.output_dimensions
        ):
            raise ValueError("matryoshka_min_dimensions exceeds output_dimensions")
        _unique(list(self.encoding_formats), "encoding_formats")
        return self


class DetectionApi(_ApiContract):
    """A route serving ``POST /v1/detect``: one image in, labelled boxes out.

    The mode fixes the endpoint and the input (one image, JSON with a ``data:``
    URI: ``vonk_forge_contracts.detection``). ``task`` is what the route finds
    (``pose`` adds body keypoints; ``open_vocab`` finds the classes a request
    names in free text). ``image_size`` is the square letterbox side the engine
    uses when a request names none; ``max_image_size`` the largest a request's
    ``imgsz`` may name (a multiple of 32). ``classes`` are the labels the route
    finds, for ``open_vocab`` the ones it finds when a request names none.
    """

    mode: Literal["detection"]
    task: _DetectionTaskWord
    image_size: StrictInt = Field(ge=32, multiple_of=32)
    max_image_size: StrictInt = Field(ge=32, multiple_of=32)
    classes: list[Annotated[StrictStr, Field(min_length=1, max_length=128)]] = Field(
        min_length=1, max_length=4096
    )

    @model_validator(mode="after")
    def consistent(self) -> DetectionApi:
        if self.image_size > self.max_image_size:
            raise ValueError("image_size exceeds max_image_size")
        _unique(self.classes, "classes")
        return self


class RealtimeApi(_ApiContract):
    """A route serving the OpenAI Realtime WebSocket at ``GET /v1/realtime``.

    The mode fixes the endpoint, so the block has no ``endpoints``. The session
    count is the recipe's ``concurrency`` setting and is not copied here. A
    manual ``input_audio_buffer.commit`` is always served; ``turn_detection``
    lists the server-side kinds. ``conversation`` false: transcription sessions
    only (no replies, so no audio output and no tools). ``input_formats`` and
    ``output_formats`` are OpenAI's names: ``pcm16`` is 24 kHz PCM16LE mono.
    ``voices`` hold the ``voice`` values, the first the default. Reasoning is a
    per-request choice, not a fact of the route. ``echo_cancellation`` is a
    published fact for clients and never gates the recipe.
    """

    mode: Literal["realtime"]
    max_context_tokens: ApiTokenBound
    conversation: StrictBool
    input_formats: list[_RealtimeFormatWord] = Field(min_length=1)
    audio_output: StrictBool
    output_formats: list[_RealtimeFormatWord]
    voices: list[VoiceName] = Field(max_length=256)
    languages: list[Iso639_1] = Field(min_length=1, max_length=256)
    turn_detection: list[_TurnDetectionWord]
    tools: ApiTools
    interruptions: StrictBool
    echo_cancellation: StrictBool

    @model_validator(mode="after")
    def consistent(self) -> RealtimeApi:
        if not self.conversation and (self.audio_output or self.tools.kind != "none"):
            raise ValueError(
                "a transcription-only realtime route has no audio output or tools"
            )
        if self.audio_output != bool(self.voices) or self.audio_output != bool(
            self.output_formats
        ):
            raise ValueError(
                "voices and output_formats are listed exactly when audio_output is true"
            )
        _unique(list(self.input_formats), "input_formats")
        _unique(list(self.output_formats), "output_formats")
        _unique(self.voices, "voices")
        _unique(self.languages, "languages")
        _unique(list(self.turn_detection), "turn_detection")
        return self


class ApiJobSizeWidthHeight(_ApiContract):
    """Width and height come from two integer knobs on the job recipe."""

    kind: Literal["width_height_knobs"]
    width_knob: Identifier
    height_knob: Identifier

    @model_validator(mode="after")
    def distinct_knobs(self) -> ApiJobSizeWidthHeight:
        if self.width_knob == self.height_knob:
            raise ValueError("width_knob and height_knob must differ")
        return self


class ApiJobSizeKnob(_ApiContract):
    """Size comes from one string enum knob of ``WxH`` values on the job recipe."""

    kind: Literal["size_knob"]
    knob: Identifier


class ApiJobSizeFixed(_ApiContract):
    """The job recipe produces one fixed width and height."""

    kind: Literal["fixed"]
    width: StrictInt = Field(ge=1)
    height: StrictInt = Field(ge=1)


ApiJobSize = Annotated[
    ApiJobSizeWidthHeight | ApiJobSizeKnob | ApiJobSizeFixed,
    Field(discriminator="kind"),
]


class ApiVideoLengthFrames(_ApiContract):
    """Clip length comes from an integer frame-count knob at a fixed ``fps``."""

    kind: Literal["frames_knob"]
    knob: Identifier
    fps: StrictInt = Field(ge=1, le=240)


class ApiVideoLengthSeconds(_ApiContract):
    """Clip length comes directly from an integer duration knob in seconds."""

    kind: Literal["seconds_knob"]
    knob: Identifier


class ApiVideoLengthFixed(_ApiContract):
    """The job recipe produces one fixed clip duration in seconds."""

    kind: Literal["fixed_seconds"]
    seconds: StrictInt = Field(ge=1)


ApiVideoLength = Annotated[
    ApiVideoLengthFrames | ApiVideoLengthSeconds | ApiVideoLengthFixed,
    Field(discriminator="kind"),
]


def _size_knobs(size: ApiJobSize) -> list[str]:
    if isinstance(size, ApiJobSizeWidthHeight):
        return [size.width_knob, size.height_knob]
    if isinstance(size, ApiJobSizeKnob):
        return [size.knob]
    return []


def _length_knobs(length: ApiVideoLength) -> list[str]:
    if isinstance(length, ApiVideoLengthFrames | ApiVideoLengthSeconds):
        return [length.knob]
    return []


class VideoGenerationApi(_ApiContract):
    """A ``video-job`` recipe served through ``/v1/videos*`` on the gateway.

    Slot limits, media types, knob ranges and defaults live on the recipe
    itself and are never copied here: this block names only the semantic
    mapping from standard video requests onto those slots and knobs.
    """

    mode: Literal["video_generation"]
    prompt_slot: Identifier
    output_slot: Identifier
    first_frame_slot: Identifier | None
    last_frame_slot: Identifier | None
    reference_slot: Identifier | None
    references_exclude_frames: StrictBool
    size: ApiJobSize
    length: ApiVideoLength
    seed_knob: Identifier | None

    @model_validator(mode="after")
    def consistent(self) -> VideoGenerationApi:
        slots = [
            slot
            for slot in (
                self.prompt_slot,
                self.first_frame_slot,
                self.last_frame_slot,
                self.reference_slot,
            )
            if slot is not None
        ]
        _unique(slots, "input slots")
        if self.references_exclude_frames and (
            self.reference_slot is None
            or (self.first_frame_slot is None and self.last_frame_slot is None)
        ):
            raise ValueError(
                "references_exclude_frames needs both reference_slot and a frame slot"
            )
        knobs = [
            *_size_knobs(self.size),
            *_length_knobs(self.length),
            *([self.seed_knob] if self.seed_knob is not None else []),
        ]
        _unique(knobs, "knobs")
        return self


class ImageGenerationApi(_ApiContract):
    """An ``image-job`` recipe served through ``/v1/images/*`` on the gateway.

    Whether ``/v1/images/generations`` or ``/v1/images/edits`` is admitted
    comes from ``image_slot`` and its ``min_files`` on the recipe; output
    formats come from ``output_slot.media_types``.
    """

    mode: Literal["image_generation"]
    prompt_slot: Identifier
    image_slot: Identifier | None
    output_slot: Identifier
    size: ApiJobSize
    seed_knob: Identifier | None

    @model_validator(mode="after")
    def consistent(self) -> ImageGenerationApi:
        if self.image_slot is not None and self.image_slot == self.prompt_slot:
            raise ValueError("image_slot and prompt_slot must differ")
        knobs = [
            *_size_knobs(self.size),
            *([self.seed_knob] if self.seed_knob is not None else []),
        ]
        _unique(knobs, "knobs")
        return self


ApiBlock = Annotated[
    ChatApi
    | DecisionApi
    | AudioTranscriptionApi
    | AudioSpeechApi
    | EmbeddingApi
    | DetectionApi
    | RealtimeApi
    | VideoGenerationApi
    | ImageGenerationApi,
    Field(discriminator="mode"),
]


def _mode_of(block: type[BaseModel]) -> str:
    """The one mode word a block class declares (its ``mode`` literal)."""
    return str(get_args(block.model_fields["mode"].annotation)[0])


_KNOWN_MODES = frozenset(_mode_of(block) for block in get_args(get_args(ApiBlock)[0]))


class UnrecognisedApiBlock:
    """A block whose ``mode`` a newer contract minor added: the word, no facts.

    Only a consumer reader yields one (the rule for a word a block cannot stand
    without, since no neutral value exists); a producer's strict validation
    refuses the mode with the one error below. A consumer treats it as a block
    with no usable facts, so the route publishes none. It is no model, so no
    published schema names it.
    """

    __slots__ = ("mode",)

    def __init__(self, mode: UnrecognisedWord) -> None:
        self.mode = mode

    def __eq__(self, other: object) -> bool:
        return isinstance(other, UnrecognisedApiBlock) and self.mode == other.mode

    def __hash__(self) -> int:
        return hash(self.mode)

    def model_dump(self, **_options: object) -> dict[str, str]:
        """The block as every other one dumps: its word and nothing else."""
        return {"mode": str(self.mode)}

    def __repr__(self) -> str:
        return f"UnrecognisedApiBlock(mode={self.mode!r})"

    @classmethod
    def __get_pydantic_core_schema__(
        cls, source: type[Any], handler: GetCoreSchemaHandler
    ) -> core_schema.CoreSchema:
        def validate(value: object, info: ValidationInfo) -> UnrecognisedApiBlock:
            if isinstance(value, cls) and is_reading(info):
                return value
            mode = value.get("mode") if isinstance(value, dict) else None
            if is_reading(info) and isinstance(mode, str) and mode not in _KNOWN_MODES:
                return cls(UnrecognisedWord(mode))
            raise ValueError(f"unknown API mode {mode!r}")

        return core_schema.with_info_plain_validator_function(
            validate,
            serialization=core_schema.plain_serializer_function_ser_schema(
                lambda block: block.model_dump()
            ),
        )


def _mode_tag(value: object) -> str:
    """The union member for a block: its mode if known, else the marker."""
    mode = (
        value.get("mode") if isinstance(value, dict) else getattr(value, "mode", None)
    )
    return mode if isinstance(mode, str) and mode in _KNOWN_MODES else "unrecognised"


class _PublishedAsKnownModes:
    """The published schema names only the modes this release defines."""

    def __get_pydantic_json_schema__(
        self, schema: core_schema.CoreSchema, handler: GetJsonSchemaHandler
    ) -> JsonSchemaValue:
        return handler(TypeAdapter(ApiBlock).core_schema)


# The block as a consumer reader holds it: an unknown mode becomes a marker.
# A producer's strict validation refuses it, and a known mode reports its
# errors at the same location as ``ApiBlock``.
ReadApiBlock = Annotated[
    Annotated[ChatApi, Tag(_mode_of(ChatApi))]
    | Annotated[DecisionApi, Tag(_mode_of(DecisionApi))]
    | Annotated[AudioTranscriptionApi, Tag(_mode_of(AudioTranscriptionApi))]
    | Annotated[AudioSpeechApi, Tag(_mode_of(AudioSpeechApi))]
    | Annotated[EmbeddingApi, Tag(_mode_of(EmbeddingApi))]
    | Annotated[DetectionApi, Tag(_mode_of(DetectionApi))]
    | Annotated[RealtimeApi, Tag(_mode_of(RealtimeApi))]
    | Annotated[VideoGenerationApi, Tag(_mode_of(VideoGenerationApi))]
    | Annotated[ImageGenerationApi, Tag(_mode_of(ImageGenerationApi))]
    | Annotated[UnrecognisedApiBlock, Tag("unrecognised")],
    Discriminator(_mode_tag),
    _PublishedAsKnownModes(),
]


class RecipeApiOptionChoice(_ApiContract):
    """The complete block that applies when ``option`` is set to ``value``."""

    option: Identifier
    value: Identifier
    api: ReadApiBlock


class RecipeApi(_ApiContract):
    kind: Literal["recipe-api"] = "recipe-api"
    identity: RecipeIdentity
    api: ReadApiBlock
    option_choices: list[RecipeApiOptionChoice] = Field(max_length=64)

    @model_validator(mode="after")
    def consistent_choices(self) -> RecipeApi:
        keys = [(c.option, c.value) for c in self.option_choices]
        if len(keys) != len(set(keys)):
            raise ValueError("option choices must be unique")
        if len({option for option, _ in keys}) > 1:
            raise ValueError("at most one option may carry API blocks")
        if any(c.api.mode != self.api.mode for c in self.option_choices):
            raise ValueError("an option choice cannot change the API mode")
        return self

    def for_choices(
        self, recipe: RecipeDefinition, choices: Mapping[str, str] | None = None
    ) -> ApiBlock:
        """The block in force for these option choices (unnamed options default).

        The same resolution as ``RecipeDefinition.with_option_choices``: it
        raises ``RecipeOptionError`` for an unknown option or value, and a
        choice's block replaces the base block as a whole.
        """

        resolved = recipe.resolve_options(choices)
        block = self.api
        for entry in self.option_choices:
            if resolved.get(entry.option) == entry.value:
                block = entry.api
                break
        if isinstance(block, UnrecognisedApiBlock):
            raise TypeError(f"the API mode {block.mode!r} is newer than this release")
        return block


def read_recipe_api(document: Mapping[str, object]) -> RecipeApi:
    """Parse a published RecipeApi, ignoring fields a newer minor added."""

    return RecipeApi.model_validate(document, extra="ignore")


def require_api_of(api: RecipeApi, document_identity: RecipeIdentity) -> None:
    """Raise unless ``api`` names exactly the recipe it travels with."""

    if (api.identity.publisher, api.identity.slug) != (
        document_identity.publisher,
        document_identity.slug,
    ):
        raise ValueError("api identity differs from its recipe")

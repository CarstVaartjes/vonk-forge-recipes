"""The quick probe: our own short speed and behaviour probe of a serving recipe on hardware.

The sweep runs it while a recipe's run is still loaded after a passed smoke, a few
requests per lane within a fixed time budget. It is our quick probe, not a benchmark:
a lane is one or a few requests, so its numbers show the order of a recipe's speed on a
DGX Spark, never a ranking. Creator-published figures stay the creator's, attributed
apart from these.

Every result belongs to exactly one recipe content (``content_sha256``), one probe suite
(:class:`QuickProbeSuite`) and one date (``measured_at``). A suite is the probe's own
version: prompts, sizes and lanes. Numbers of different suites are never compared; the
catalog publishes only :data:`CURRENT_QUICK_PROBE_SUITE`.

A lane that could not be measured carries a closed :class:`QuickProbeGap` instead of a
measure, never free text: a probe error is "not measured", never a verdict on the recipe.
A lane the recipe does not serve (no tools, a window too small for the prompt) is absent.
"""

from enum import StrEnum
from typing import Annotated, Literal, Self

from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictInt,
    model_validator,
)

_Digest = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
_Milliseconds = Annotated[float, Field(ge=0)]
_Rate = Annotated[float, Field(gt=0)]


class _ProbeContract(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)


class QuickProbeSuite(StrEnum):
    """The probe's version. A new prompt, size or lane is a new suite."""

    QUICK_1 = "quick-1"


#: The suite the sweep runs now and the catalog publishes.
CURRENT_QUICK_PROBE_SUITE = QuickProbeSuite.QUICK_1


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


class DecodeMeasure(_ProbeContract):
    """A streamed answer on a warm run: its first token, its rate and its end."""

    kind: Literal["decode"] = "decode"
    output_tokens: StrictInt = Field(ge=1)
    # Of ``output_tokens``, those the route spent thinking (its default left as is).
    reasoning_tokens: StrictInt | None = Field(default=None, ge=0)
    ttft_ms: _Milliseconds
    # (tokens - 1) / (last token - first token): the first token's wait is not decode.
    tokens_per_second: _Rate | None = None
    last_token_ms: _Milliseconds
    # The sampling temperature the route accepted; None when it refused one.
    temperature: float | None = Field(default=None, ge=0)


class PrefillMeasure(_ProbeContract):
    """A long prompt cold, then the same bytes again at once (the prefix cache)."""

    kind: Literal["prefill"] = "prefill"
    # As the route counted them; None when it reported no usage (then no rate either).
    prompt_tokens: StrictInt | None = Field(default=None, ge=1)
    ttft_ms: _Milliseconds
    prefill_tokens_per_second: _Rate | None = None
    replay_ttft_ms: _Milliseconds | None = None
    # ttft / replay ttft: above 1 when the route reuses the prompt it just read.
    replay_speedup: _Rate | None = None


class BurstMeasure(_ProbeContract):
    """Concurrent streams started one second apart: what the run serves together."""

    kind: Literal["burst"] = "burst"
    requests: StrictInt = Field(ge=2)
    output_tokens: StrictInt = Field(ge=1)
    aggregate_tokens_per_second: _Rate | None = None
    # The longest wait between two tokens of one stream, while others prefill.
    max_gap_ms: _Milliseconds
    last_token_ms: _Milliseconds


class CheckMeasure(_ProbeContract):
    """A behaviour asked once: held or not, and how long the answer took."""

    kind: Literal["check"] = "check"
    passed: StrictBool
    latency_ms: _Milliseconds


class ThroughputMeasure(_ProbeContract):
    """One batch of items answered together."""

    kind: Literal["throughput"] = "throughput"
    items: StrictInt = Field(ge=1)
    items_per_second: _Rate
    latency_ms: _Milliseconds


class RealTimeMeasure(_ProbeContract):
    """Audio made or read: seconds of work per second of audio (below 1 is faster)."""

    kind: Literal["real-time"] = "real-time"
    audio_seconds: float = Field(gt=0)
    latency_ms: _Milliseconds
    real_time_factor: float = Field(ge=0)


class LatencyMeasure(_ProbeContract):
    """One whole answer's time."""

    kind: Literal["latency"] = "latency"
    latency_ms: _Milliseconds
    output_tokens: StrictInt | None = Field(default=None, ge=0)


QuickProbeMeasure = Annotated[
    DecodeMeasure
    | PrefillMeasure
    | BurstMeasure
    | CheckMeasure
    | ThroughputMeasure
    | RealTimeMeasure
    | LatencyMeasure,
    Field(discriminator="kind"),
]

#: The measure each lane carries.
LANE_MEASURES: dict[QuickProbeLane, type[_ProbeContract]] = {
    QuickProbeLane.DECODE_CODE: DecodeMeasure,
    QuickProbeLane.DECODE_PROSE: DecodeMeasure,
    QuickProbeLane.PREFILL_8K: PrefillMeasure,
    QuickProbeLane.PREFILL_32K: PrefillMeasure,
    QuickProbeLane.NEEDLE_32K: CheckMeasure,
    QuickProbeLane.BURST_C4: BurstMeasure,
    QuickProbeLane.TOOL_CALL: CheckMeasure,
    QuickProbeLane.VISION: LatencyMeasure,
    QuickProbeLane.EMBEDDING: ThroughputMeasure,
    QuickProbeLane.SPEECH: RealTimeMeasure,
    QuickProbeLane.TRANSCRIPTION: RealTimeMeasure,
}


class QuickProbeLaneResult(_ProbeContract):
    """One lane: its measure, or why it has none (exactly one of the two)."""

    lane: QuickProbeLane
    measure: QuickProbeMeasure | None = None
    gap: QuickProbeGap | None = None

    @model_validator(mode="after")
    def _measure_or_gap(self) -> Self:
        if (self.measure is None) == (self.gap is None):
            raise ValueError("a lane carries a measure or a gap, exactly one")
        if self.measure is not None and not isinstance(
            self.measure, LANE_MEASURES[self.lane]
        ):
            raise ValueError(f"lane {self.lane} does not carry a {self.measure.kind}")
        return self


class QuickProbeResult(_ProbeContract):
    """One probe of one recipe content: the evidence row and the catalog block alike."""

    content_sha256: _Digest
    suite: QuickProbeSuite
    measured_at: AwareDatetime
    # The first request the run answered after it became ready (the smoke's), apart:
    # a one-off stall after boot stays visible and is never scored as decode speed.
    cold_first_request_ms: _Milliseconds | None = None
    lanes: tuple[QuickProbeLaneResult, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _lanes_in_order(self) -> Self:
        order = list(QuickProbeLane)
        positions = [order.index(item.lane) for item in self.lanes]
        if positions != sorted(set(positions)):
            raise ValueError("lanes must be unique and in QuickProbeLane order")
        return self

    @property
    def key(self) -> tuple[str, str]:
        return (self.content_sha256, self.suite.value)

    @property
    def measured(self) -> int:
        return sum(item.measure is not None for item in self.lanes)

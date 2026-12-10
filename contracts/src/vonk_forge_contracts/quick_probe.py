"""The quick probe: our own short speed and behaviour probe of a serving recipe on hardware.

The sweep runs it while a recipe's run is still loaded after a passed smoke, a few
requests per lane within a fixed time budget. It is our quick probe, not a benchmark:
a lane is one or a few requests, so its numbers show the order of a recipe's speed on a
DGX Spark, never a ranking. Creator-published figures stay the creator's, attributed
apart from these.

Every result belongs to exactly one recipe content (``content_sha256``), one probe suite
(:class:`QuickProbeSuite`), one set of option choices (``option_choices``: every option
the recipe declares, defaults included) and one date (``measured_at``). A recipe content
may so carry figures for several choice sets side by side; each is its own result. A suite is the probe's own
version: prompts, sizes and lanes. Numbers of different suites are never compared; the
catalog publishes only :data:`CURRENT_QUICK_PROBE_SUITE`.

A lane that could not be measured carries a closed :class:`QuickProbeGap` instead of a
measure, never free text: a probe error is "not measured", never a verdict on the recipe.
A lane the recipe does not serve (no tools, a window too small for the prompt) is absent.
"""

from collections.abc import Iterable, Mapping
from typing import Annotated, Literal, Self

from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictInt,
    StrictStr,
    model_validator,
)

from vonk_forge_contracts.shown import QuickProbeGap, QuickProbeLane, QuickProbeSuite
from vonk_forge_contracts.unrecognised import KeepUnrecognised, UnrecognisedWord

_Digest = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
_Milliseconds = Annotated[float, Field(ge=0)]
_Rate = Annotated[float, Field(gt=0)]


class _ProbeContract(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)


#: The suite the sweep runs now and the catalog publishes.
CURRENT_QUICK_PROBE_SUITE = QuickProbeSuite.QUICK_1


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

    # A lane or gap word a newer minor adds: a consumer reader keeps it.
    lane: Annotated[QuickProbeLane | UnrecognisedWord, KeepUnrecognised]
    measure: QuickProbeMeasure | None = None
    gap: Annotated[QuickProbeGap | UnrecognisedWord | None, KeepUnrecognised] = None

    @model_validator(mode="after")
    def _measure_or_gap(self) -> Self:
        if (self.measure is None) == (self.gap is None):
            raise ValueError("a lane carries a measure or a gap, exactly one")
        if (
            isinstance(self.lane, QuickProbeLane)
            and self.measure is not None
            and not isinstance(self.measure, LANE_MEASURES[self.lane])
        ):
            raise ValueError(f"lane {self.lane} does not carry a {self.measure.kind}")
        return self


class QuickProbeResult(_ProbeContract):
    """One probe of one recipe content: the evidence row and the catalog block alike."""

    content_sha256: _Digest
    suite: Annotated[QuickProbeSuite | UnrecognisedWord, KeepUnrecognised]
    # The launch's value of every option the recipe declares, defaults included
    # (``RecipeDefinition.resolve_options``); ``{}`` for a recipe without options.
    option_choices: dict[StrictStr, StrictStr]
    measured_at: AwareDatetime
    # The first request the run answered after it became ready (the smoke's), apart:
    # a one-off stall after boot stays visible and is never scored as decode speed.
    cold_first_request_ms: _Milliseconds | None = None
    lanes: tuple[QuickProbeLaneResult, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _lanes_in_order(self) -> Self:
        order = list(QuickProbeLane)
        # Only the lanes this release knows are held to the rule: a newer release's
        # lane word may sit anywhere among them and is kept (the reader stays tolerant).
        positions = [
            order.index(item.lane)
            for item in self.lanes
            if isinstance(item.lane, QuickProbeLane)
        ]
        if positions != sorted(set(positions)):
            raise ValueError("known lanes must be unique and in QuickProbeLane order")
        return self

    @property
    def choices(self) -> tuple[tuple[str, str], ...]:
        """The option choices in one comparable order."""
        return tuple(sorted(self.option_choices.items()))

    @property
    def key(self) -> tuple[str, str, tuple[tuple[str, str], ...]]:
        """What one result is the newest of: content, suite and choice set."""
        return (self.content_sha256, str(self.suite), self.choices)

    @property
    def measured(self) -> int:
        return sum(item.measure is not None for item in self.lanes)


class QuickProbeVariant(_ProbeContract):
    """One measured option choice set other than all defaults, labelled by what differs."""

    # Only the choices that differ from the recipe's defaults, e.g. {"speculation": "off"}.
    non_default_choices: dict[StrictStr, StrictStr] = Field(min_length=1)
    probe: QuickProbeResult


class PublishedQuickProbe(_ProbeContract):
    """A catalog entry's sibling key ``quick_probe``: the current suite's probes of
    exactly its content, split by option choices.

    ``standard`` is the probe with every option at its default: the recipe's headline
    figures, and the only ones lists, filters and sorting use. ``variants`` are the
    other measured choice sets, shown below it, each labelled by its non-default
    choices. Only what was measured is published; any choice set may appear.
    """

    standard: QuickProbeResult | None = None
    variants: tuple[QuickProbeVariant, ...] = ()

    @model_validator(mode="after")
    def _split_by_choices(self) -> Self:
        if self.standard is None and not self.variants:
            raise ValueError("a published quick probe holds at least one probe")
        labels = [
            tuple(sorted(item.non_default_choices.items())) for item in self.variants
        ]
        if labels != sorted(set(labels)):
            raise ValueError("variants are one per choice set, in choice order")
        return self

    @property
    def probes(self) -> tuple[QuickProbeResult, ...]:
        head = () if self.standard is None else (self.standard,)
        return (*head, *(item.probe for item in self.variants))


def published_quick_probe(
    probes: Iterable[QuickProbeResult], defaults: Mapping[str, str]
) -> PublishedQuickProbe | None:
    """The catalog block of ``probes`` (one content, the current suite) for a recipe
    whose options default to ``defaults``; ``None`` when nothing was probed."""
    standard: QuickProbeResult | None = None
    variants: list[QuickProbeVariant] = []
    for probe in probes:
        differs = {
            name: value
            for name, value in probe.option_choices.items()
            if defaults.get(name) != value
        }
        if differs:
            variants.append(QuickProbeVariant(non_default_choices=differs, probe=probe))
        else:
            standard = probe
    if standard is None and not variants:
        return None
    variants.sort(key=lambda item: tuple(sorted(item.non_default_choices.items())))
    return PublishedQuickProbe(standard=standard, variants=tuple(variants))

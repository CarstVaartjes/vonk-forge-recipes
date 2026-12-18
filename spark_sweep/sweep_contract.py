"""Typed local sweep reconciliation records; no Controller success is inferred."""

from enum import IntEnum, StrEnum

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, JsonValue


class WorkloadExitCause(StrEnum):
    """Controller exit facts from the helper runtime_logs::ExitCause vocabulary."""

    OOM_KILLED = "oom_killed"
    HOST_MEMORY_EXHAUSTED = "host_memory_exhausted"
    BAD_ARGUMENTS = "bad_arguments"
    MISSING_FILE = "missing_file"
    UNSUPPORTED_GPU_ARCH = "unsupported_gpu_arch"
    IMAGE_ARCH_MISMATCH = "image_arch_mismatch"
    START_REFUSED = "start_refused"
    CRASHED_BY_SIGNAL = "crashed_by_signal"
    PYTHON_EXCEPTION = "python_exception"
    UNCLASSIFIED = "unclassified"


class WorkloadMemoryTrigger(StrEnum):
    """The helper host_memory_guard Trigger::as_str words (vector: host-memory-guard-summary-v1)."""

    NVIDIA_ALLOCATION_FAILURE = "nvidia_allocation_failure"
    SUSTAINED_FULL_PSI = "sustained_full_psi"
    MEMAVAILABLE_EXHAUSTED = "memavailable_exhausted"
    MEMORY_AND_SWAP_EXHAUSTED = "memory_and_swap_exhausted"
    SWAP_NEARLY_FULL_AND_FILLING = "swap_nearly_full_and_filling"
    SWAP_AND_REFAULT_THRASHING = "swap_and_refault_thrashing"
    MEMORY_STALL = "memory_stall"


#: vonk-forge ``ProjectionCode.HOST_MEMORY_FRAGMENTED``: a fleet node's ``warnings[].code`` while
#: kernel page tables left by exited workloads fragment its memory (vendored:
#: ``tests/fixtures/sweep-vocabulary.json``).
MEMORY_FRAGMENTED_WARNING = "host.memory-fragmented"


class HostFault(StrEnum):
    """A fault a Spark of the run shows that no recipe causes (``workload_exit.host_fault``).

    The word is the ``host-fault`` failure's code."""

    #: Its free disk is below the recipe's declared safety margin.
    DISK_FULL = "disk_full"
    #: The Controller warns its memory is fragmented (``MEMORY_FRAGMENTED_WARNING``).
    MEMORY_FRAGMENTED = "memory_fragmented"


class WorkloadExitFacts(BaseModel):
    """Only fixed summary facts, never the exception/log text that follows them."""

    exit_cause: WorkloadExitCause
    trigger: WorkloadMemoryTrigger | None = None


class RunExit(BaseModel):
    """One rank's last workload exit: vonk-forge ``FleetNode.run_exits`` in ``vonkctl fleet``.

    Only typed facts. A cause this sweep does not know (or none) does not validate: that rank's
    exit is then not a fact here.
    """

    model_config = ConfigDict(frozen=True)

    run_id: str
    rank: int
    #: When the agent collected the exit's account, on that Spark's clock: part of the exit's
    #: identity, never compared with another clock or ordered.
    observed_at: AwareDatetime
    cause: WorkloadExitCause
    trigger: WorkloadMemoryTrigger | None = None
    #: The Controller's ``FailureDiagnostics.killed_from_outside``: this exit decided the run.
    killed_from_outside: bool

    @property
    def identity(self) -> str:
        return f"{self.run_id}/{self.rank}/{self.observed_at.isoformat()}"

    @property
    def facts(self) -> WorkloadExitFacts:
        return WorkloadExitFacts(exit_cause=self.cause, trigger=self.trigger)


class WorkloadFailureCode(StrEnum):
    APPLICATION_FAILED = "application.failed"
    RECIPE_START_FAILED = "recipe_start_failed"
    RUNTIME_PROCESS_EXITED = "runtime_process_exited"
    HOST_MEMORY_EXHAUSTED = "workload.host_memory_exhausted"


class SweepFailureClass(StrEnum):
    PLATFORM_EXIT = "platform-exit"
    #: A workload ended on a Spark that shows a ``HostFault``: the platform's, never a strike.
    HOST_FAULT = "host-fault"


class CliObservationStatus(StrEnum):
    TIMED_OUT = "timed_out"
    INTERRUPTED = "interrupted"


class CliObservation(BaseModel):
    """Projection of vonkctl's local observation, not a Controller receipt."""

    status: CliObservationStatus
    error: str | None = None


class CliObservationReply(BaseModel):
    observation: CliObservation
    result: dict[str, JsonValue]


class CleanupEndReason(StrEnum):
    TARGET_ABSENT = "sweep.cleanup_target_absent"


class CleanupEnd(BaseModel):
    model_config = ConfigDict(extra="forbid")

    reason: CleanupEndReason
    observed_at: float


class CleanupObservationBudget(BaseModel):
    model_config = ConfigDict(extra="forbid")

    attempts: int = 0
    next_check: float = 0.0


class SweepSlotPhase(StrEnum):
    """A lane's phase. ``move_slot`` is its one writer; ``SLOT_EDGES`` its edges."""

    LOADING = "loading"
    SMOKING = "smoking"
    # An owner-started window holds a lane that passed its smoke: a soak samples its memory
    # for hours, a fault trial injects a fault and times the platform's heal. The recipe
    # already has its verdict; a hold never writes another one.
    SOAKING = "soaking"
    FAULTING = "faulting"
    # Outside a window, a passed serving lane runs the quick probe (``sweep_probe``): a few
    # minutes of speed lanes; like a window's hold it never writes another verdict.
    PROBING = "probing"
    FINISHED = "finished"


#: A passed lane held after its verdict: an owner window's soak or trials, or the probe.
HOLD_SLOT_PHASES = frozenset(
    {SweepSlotPhase.SOAKING, SweepSlotPhase.FAULTING, SweepSlotPhase.PROBING}
)
#: The phases whose lane still holds its Sparks and its alias in the sweep profile.
LIVE_SLOT_PHASES = frozenset(
    {SweepSlotPhase.LOADING, SweepSlotPhase.SMOKING} | HOLD_SLOT_PHASES
)
#: The lanes a restarted sweep carries on with: a held lane belongs to the owner's window.
ADOPTABLE_SLOT_PHASES = LIVE_SLOT_PHASES - HOLD_SLOT_PHASES
#: A lane whose run is up (smoking or held): a blocked review defers rather than fails.
BUSY_SLOT_PHASES = LIVE_SLOT_PHASES - {SweepSlotPhase.LOADING}


class HoldEnd(StrEnum):
    """Why a held lane ended. Every end writes the hold's rows; none writes a verdict."""

    SETTLED = "settled"  # a soak settled after its minimum duration
    MAXIMUM = "maximum"  # a soak or the quick probe reached its maximum duration
    DONE = "done"  # the last fault trial ended, or the quick probe finished
    RUN_LEFT = "run-left"  # the run is no longer on its Sparks (a guard kill, a crash)
    PREEMPTED = "preempted"  # an owner load, a stop or an interrupt ended the lane
    WINDOW_CLOSED = "window-closed"  # a sweep without the owner's window found it
    UNREADABLE = "unreadable"  # the hold's saved state could not be read


SLOT_EDGES: dict[SweepSlotPhase, frozenset[SweepSlotPhase]] = {
    SweepSlotPhase.LOADING: frozenset({SweepSlotPhase.SMOKING}),
    SweepSlotPhase.SMOKING: HOLD_SLOT_PHASES,
    SweepSlotPhase.SOAKING: frozenset(),
    SweepSlotPhase.FAULTING: frozenset(),
    SweepSlotPhase.PROBING: frozenset(),
    SweepSlotPhase.FINISHED: frozenset(),
}


def move_slot(slot: dict[str, object], to: SweepSlotPhase) -> None:
    """The one writer of a lane's phase.

    Every phase may end (``FINISHED``), so a lane whose saved phase is unknown heals by
    ending; any other move must be an edge of ``SLOT_EDGES``.
    """
    current = slot.get("phase")
    if to is not SweepSlotPhase.FINISHED and (
        current not in SLOT_EDGES or to not in SLOT_EDGES[SweepSlotPhase(current)]
    ):
        raise ValueError(f"a lane cannot move from {current} to {to}")
    slot["phase"] = to


class LoadedRunObservation(BaseModel):
    run_id: str


class FleetNodeObservation(BaseModel):
    id: str
    connection: "FleetConnectionObservation"
    loaded: list[LoadedRunObservation]


class FleetOnlineState(StrEnum):
    ONLINE = "online"


class FleetConnectionObservation(BaseModel):
    # External wire vocabulary is validated by the installed CLI. Only ONLINE
    # certifies absence; other values remain observed, without authorizing it.
    online_state: str


class CleanupFleetObservation(BaseModel):
    nodes: list[FleetNodeObservation]


class ReviewedCleanupStop(BaseModel):
    run_id: str
    node_ids: list[str]


class ReviewInfrastructureSource(StrEnum):
    TRANSPORT = "review-transport"


class InfrastructureIncident(BaseModel):
    """Durable local retry history; escalation never invents a Controller ending."""

    model_config = ConfigDict(extra="forbid")

    message: str = ""
    since: float
    count: int = 0
    until: float = 0.0
    dependency: str | None = None
    escalate_at: float | None = None


class SweepStorageCode(StrEnum):
    """Controller run-switch storage decisions consumed by the sweep."""

    INSUFFICIENT_DISK = "run-switch.insufficient-disk"
    DISK_EVICTION_PLANNED = "run-switch.disk-eviction-planned"


class SweepStorageReason(BaseModel):
    code: str
    detail: str
    node_ids: list[str] = Field(default_factory=list)


class SweepStorageAssessment(BaseModel):
    blockers: list[SweepStorageReason] = Field(default_factory=list)


class SweepAssignmentStorageAssessment(BaseModel):
    assessment: SweepStorageAssessment


class SweepStorageReview(BaseModel):
    reasons: list[SweepStorageReason] = Field(default_factory=list)
    assessments: list[SweepAssignmentStorageAssessment] = Field(default_factory=list)

    @property
    def insufficient(self) -> list[SweepStorageReason]:
        return [
            reason
            for reasons in [
                self.reasons,
                *(item.assessment.blockers for item in self.assessments),
            ]
            for reason in reasons
            if reason.code == SweepStorageCode.INSUFFICIENT_DISK
        ]


class SweepStorageWait(BaseModel):
    model_config = ConfigDict(extra="forbid")

    reasons: list[SweepStorageReason]
    content_sha256: str
    next_check: float

    @property
    def node_ids(self) -> set[str]:
        return {node for reason in self.reasons for node in reason.node_ids}


class SweepWaitReason(StrEnum):
    APPLICATION_QUEUED = "application queued"
    APPLICATION_BACKOFF = "application backoff"
    OPERATOR = "operator"
    ADMISSION = "admission"
    BLOCKER = "controller blocker"
    CONTROLLER_RETRY = "controller retry"
    CONTROLLER_WAIT = "controller wait"
    OPERATION_QUEUED = "operation queued"
    OPERATION_BACKOFF = "operation backoff"
    NAS_SPACE = "nas space"
    ACCESS_TERMS = "access terms"
    PIN_CAPACITY = "pin capacity"
    OBSERVATION = "observation unavailable"
    ROUTE_PUBLICATION = "route publication"
    CONTROLLER_STALLED = "controller stalled"
    ENDPOINT_PUBLICATION = "endpoint publication"
    CLIENT_KEY = "client key renewal"
    SMOKE_BUSY = "smoke busy"
    SMOKE_RESPONSE = "smoke response"
    WORKLOAD_EXIT_REPORT = "workload exit report"
    CATALOG_SOURCE = "catalog source"
    PLATFORM_CONTRADICTION = "platform contradiction"


class SweepWaitCode(StrEnum):
    BUDGET_EXHAUSTED = "sweep.wait_budget_exhausted"


class ControllerWaitOperation(BaseModel):
    """The Controller operation a wait is behind (its ``BlockingOperation``)."""

    kind: str
    #: The Controller always sends it; state written before it was read has none.
    id: str | None = None


class ControllerWaitBlocker(BaseModel):
    code: str
    detail: str = ""
    operation: ControllerWaitOperation | None = None


class ControllerWait(BaseModel):
    """Projection of the Controller's declared dependency, irrespective of severity.

    Reason and operation kind are external wire vocabulary, not sweep states.
    Only the same reason behind the same Controller operations (kind and id)
    correlates waits across recipes; the same reason text alone never does.
    """

    reason: str
    detail: str = ""
    blockers: list[ControllerWaitBlocker] = Field(default_factory=list)
    dependency_deadline: AwareDatetime | None = None

    @property
    def identity(self) -> tuple[str, frozenset[tuple[str, str]]] | None:
        operations = frozenset(
            (b.operation.kind, b.operation.id)
            for b in self.blockers
            if b.operation is not None and b.operation.id is not None
        )
        return (self.reason, operations) if operations else None

    @property
    def description(self) -> str:
        details = self.detail or next(
            (b.detail for b in self.blockers if b.code == self.reason), ""
        )
        return (
            f"{self.reason}: {details}"
            if details and details != self.reason
            else self.reason
        )


class SweepWait(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    reason: SweepWaitReason
    detail: str = ""
    controller: ControllerWait | None = None

    @property
    def description(self) -> str:
        if self.controller is not None:
            return self.controller.description
        return f"{self.reason}: {self.detail}" if self.detail else self.reason.value


class SweepWaitExpiry(BaseModel):
    model_config = ConfigDict(extra="forbid")

    code: SweepWaitCode = SweepWaitCode.BUDGET_EXHAUSTED
    wait: SweepWait
    started_at: float
    deadline: float
    observed_at: float


class SweepProgress(StrEnum):
    PROGRESSING = "progressing"
    WAITING = "waiting"
    STALLED = "stalled"
    WAIT_EXPIRED = "wait-expired"


class SweepEvidenceExit(IntEnum):
    SYNCED = 0
    WAITING = 10
    FAILING_CHECK = 11
    COMMAND_FAILED = 12
    REFUSED = 13


class PublisherState(StrEnum):
    """What the evidence publisher last saw of its one rolling PR."""

    IDLE = "idle"
    RED = "red"
    REFUSED = "refused"


class SweepEvidenceMergeState(StrEnum):
    BEHIND = "BEHIND"
    BLOCKED = "BLOCKED"
    CLEAN = "CLEAN"
    DIRTY = "DIRTY"
    DRAFT = "DRAFT"
    HAS_HOOKS = "HAS_HOOKS"
    UNKNOWN = "UNKNOWN"
    UNSTABLE = "UNSTABLE"


class SweepCheckStatus(StrEnum):
    """GitHub check-run lifecycle words in a pull request's status rollup."""

    COMPLETED = "COMPLETED"
    IN_PROGRESS = "IN_PROGRESS"
    PENDING = "PENDING"
    QUEUED = "QUEUED"
    REQUESTED = "REQUESTED"
    WAITING = "WAITING"


class SweepCheckConclusion(StrEnum):
    ACTION_REQUIRED = "ACTION_REQUIRED"
    CANCELLED = "CANCELLED"
    FAILURE = "FAILURE"
    NEUTRAL = "NEUTRAL"
    SKIPPED = "SKIPPED"
    STALE = "STALE"
    STARTUP_FAILURE = "STARTUP_FAILURE"
    SUCCESS = "SUCCESS"
    TIMED_OUT = "TIMED_OUT"


class SweepCommitStatusState(StrEnum):
    """State of a commit status (as opposed to a check run) in the rollup."""

    ERROR = "ERROR"
    EXPECTED = "EXPECTED"
    FAILURE = "FAILURE"
    PENDING = "PENDING"
    SUCCESS = "SUCCESS"


class SweepAdoptionReason(StrEnum):
    LOAD_RULES = "load-timeout rules changed: copying no longer counts"
    SMOKE_RULES = "smoke rules changed: answer quality no longer fails a recipe"
    SUPERSESSION = "load-superseded: not a recipe failure"
    CAPACITY = "review capacity refusal: the fleet was not cleared first"


class SweepAdoptionResult(BaseModel):
    """One normalized saved verdict, awaiting the run's locked result writer."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    recipe: str
    reason: SweepAdoptionReason
    previous: dict[str, JsonValue]

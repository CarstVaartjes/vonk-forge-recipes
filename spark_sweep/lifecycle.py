"""Controller lifecycle vocabulary, checked against the published OpenAPI fixture.

The recipe-authoring contracts do not export Controller lifecycle states.
Unknown observations stay active: observe again instead of inventing a failure.
"""

from enum import StrEnum


class LifecycleState(StrEnum):
    """Consumer vocabulary from the published Controller Pydantic schema."""

    QUEUED = "queued"
    RUNNING = "running"
    OBSERVING = "observing"
    BACKOFF = "backoff"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"
    SUPERSEDED = "superseded"
    NEEDS_OPERATOR = "needs-operator"


STATES = frozenset(LifecycleState)
TERMINAL = frozenset(
    {
        LifecycleState.SUCCEEDED,
        LifecycleState.FAILED,
        LifecycleState.CANCELLED,
        LifecycleState.SUPERSEDED,
    }
)
WAITING = frozenset({LifecycleState.NEEDS_OPERATOR})
ACTIVE = STATES - TERMINAL - WAITING
#: Accepted work that has not ended: it is observed, never requested again.
OPEN = ACTIVE | WAITING


def active(state: object) -> bool:
    return not isinstance(state, str) or (
        state not in TERMINAL and state not in WAITING
    )


class RecipeStatus(StrEnum):
    """Local qualification outcomes, distinct from a Controller operation receipt."""

    PENDING = "pending"
    PASSED = "passed"
    FAILED = "failed"
    DEFERRED = "deferred"
    SKIPPED = "skipped"


class RetestReason(StrEnum):
    OPERATOR = "operator: --retry-failed"
    OPERATOR_RECHECK = "operator: --recheck"
    SCHEDULED = "scheduled-retest"
    OWNER_CHANGED = "observed-fault-owner-changed"
    RELEASE_CHANGED = "controller-release-changed"
    UNPUBLISHABLE_PASS = "pass-cannot-publish"
    PASSED_OLDER_REVISION = "passed-on-older-revision"
    FAILED_OLDER_REVISION = "failed-on-older-revision"
    FAILED_OLDER_SMOKE = "failed-on-older-smoke"
    DEFERRED_OLDER_REVISION = "deferred-on-older-revision"


#: Requeues the next catalog pass never undoes while they are pending (they survive a
#: restart without the flag or condition that asked for them).
STICKY_REQUEUES = frozenset(
    {RetestReason.UNPUBLISHABLE_PASS, RetestReason.OPERATOR_RECHECK}
)


class ReconciliationStatus(StrEnum):
    REQUEUED = "requeued"
    RESTORED = "restored"


class SkipReasonKind(StrEnum):
    FLEET = "fleet"
    CATALOG = "catalog"
    PLATFORM = "platform"


class ReleaseAuthority(StrEnum):
    DEPLOYED_CONTROLLER = "deployed-controller"


class DownloadIntentKind(StrEnum):
    SELECTOR = "selector"
    RETRY = "retry"

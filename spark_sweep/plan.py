"""The read-only plan: how many unique bytes, how long to fetch them, in which order."""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from pathlib import Path
from typing import Any

from . import policy, recovery
from .catalog import Model, Recipe
from .identity import current_identity
from .lifecycle import RecipeStatus
from .qualification import (
    local_status,
    merged_state_evidence,
    recheck_due,
    recipe_evidence,
    unpublishable_requeue_due,
)
from .sweep_support import retest_reason
from .verdict import uncertain_outcome

RATES_MB_S = (100, 250, 500, 1000)


def make_plan(
    recipes: Sequence[Recipe],
    models: Mapping[str, Model],
    enrolled_sparks: int,
    done: Mapping[str, Mapping[str, Any]],
    boost: policy.Boost,
    measured_rate: float = 0.0,
    top: int = 25,
    *,
    healed: bool,
    retesting: Collection[str] = (),
    authored: Collection[str] | None = None,
) -> dict[str, Any]:
    """``pending_recipes`` counts what ``run`` would test: never tested or pending, a
    skip it undoes, an uncertain deferral it reopens, or due for a retest; only recipes
    the source authors (``authored``, when given). Settled verdicts wait for their retest
    rule, so ``serve`` never starts a run that has nothing to do. A deferral the deployed
    Controller release reopens is in ``retesting``; one only a fault owner's fix reopens is
    not counted (that needs every component's provenance): the next due run retests it.
    ``healed``: no Spark shows a host fault, so a bounded host-fault deferral is reopened too.
    """
    testable = [r for r in recipes if r.node_count <= enrolled_sparks]
    skipped = [r.key for r in recipes if r.node_count > enrolled_sparks]
    pending = [
        r
        for r in testable
        if (authored is None or r.key in authored)
        and (_open(done.get(r.key, {}), healed=healed) or r.key in retesting)
    ]
    sizes = policy.build_sizes(testable, models)
    present = policy.present_models(models)
    plans = policy.plan_groups(pending, sizes, present, boost)
    queue = policy.order_queue(
        plans,
        {r.key: r for r in recipes},
        ready={r.key for r in recipes if policy.assets_cached(r)},
        sizes=sizes,
    )
    unique = {d for r in testable for d in r.model_digests}
    unique_bytes = sum(sizes.get(d, 0) for d in unique)
    # A recipe whose own assets are cached fetches nothing, whatever its models say.
    fetching = {
        d for r in testable if not policy.assets_cached(r) for d in r.model_digests
    }
    cached_bytes = sum(sizes.get(d, 0) for d in unique if d in present)
    to_download = sum(sizes.get(d, 0) for d in fetching if d not in present)
    eta = (
        {"measured": to_download / measured_rate}
        if measured_rate > 0
        else {f"{rate}_MB_s": to_download / (rate * 1e6) for rate in RATES_MB_S}
    )
    return {
        "testable_recipes": len(testable),
        "skipped_recipes": skipped,
        "pending_recipes": len(pending),
        "unique_models": len(unique),
        "unique_model_bytes": unique_bytes,
        "cached_model_bytes": cached_bytes,
        "bytes_to_download": to_download,
        "measured_rate_bytes_per_second": measured_rate or None,
        "download_eta_seconds": eta,
        "next_models": [
            {
                "recipes": list(plan.recipes),
                "new_bytes": plan.new_bytes,
                "cached": plan.cached,
                "bytes_per_recipe": plan.new_bytes // max(len(plan.recipes), 1),
            }
            for plan in plans[:top]
        ],
        "queue_head": queue[:top],
    }


def _open(entry: Mapping[str, Any], *, healed: bool) -> bool:
    """What a run opens before it places, for a served recipe the fleet can test."""
    return (
        entry.get("status", RecipeStatus.PENDING) == RecipeStatus.PENDING
        # Every skip kind is undone for a served, testable recipe (``_reconcile_entry``).
        or entry.get("status") == RecipeStatus.SKIPPED
        or uncertain_outcome(entry, healed=healed)  # ``requeue_uncertain``
    )


def render_plan(plan: Mapping[str, Any]) -> str:
    gib = 1024**3

    def hours(seconds: float) -> str:
        return f"{seconds / 3600:,.1f} h"

    lines = [
        f"testable recipes   {plan['testable_recipes']} ({len(plan['skipped_recipes'])} need more Sparks than the fleet has)",
        f"pending            {plan['pending_recipes']}",
        (
            f"unique models      {plan['unique_models']}, {plan['unique_model_bytes'] / 1e12:,.2f} TB "
            f"({plan['unique_model_bytes'] / gib:,.0f} GiB; an upper bound if variants share files)"
        ),
        f"already on the NAS {plan['cached_model_bytes'] / 1e12:,.2f} TB",
        f"to download        {plan['bytes_to_download'] / 1e12:,.2f} TB",
        "download time      "
        + ", ".join(
            f"{name.replace('_', ' ')}: {hours(seconds)}"
            for name, seconds in plan["download_eta_seconds"].items()
        ),
        "",
        "next models (fewest new bytes per recipe first, cached first):",
    ]
    for item in plan["next_models"]:
        where = "cached" if item["cached"] else f"{item['new_bytes'] / gib:,.1f} GiB"
        lines.append(
            f"  {where:>12}  {len(item['recipes']):>3} recipes  {item['recipes'][0]}"
        )
    return "\n".join(lines) + "\n"


def retesting(
    recipes: Sequence[Recipe],
    enrolled_sparks: int,
    state_data: Mapping[str, Any],
    root: Path,
    recheck: Collection[str] = (),
    deployed: str | None = None,
) -> set[str]:
    """The recipes `run` would requeue, by its evidence and its due-rule, and the
    deferrals the ``deployed`` Controller release reopens (``recovery.changed_release``).

    ``deployed`` is the live api ``source_sha`` (``run``'s ``release_sha``), the one
    release every rule here is judged against."""
    saved = merged_state_evidence(state_data.get("qualification_evidence", {}), root)
    due: set[str] = set()
    for recipe in recipes:
        evidence = recipe_evidence(saved, root, recipe.key)
        if evidence is None:
            continue
        try:
            identity = current_identity(recipe)
            view = local_status(evidence, recipe, enrolled_sparks, identity=identity)
        except (ValueError, TypeError):
            continue  # malformed observed identity certifies nothing
        entry = state_data.get("recipes", {}).get(recipe.key, {})
        why = retest_reason(
            view,
            lambda identity=identity: identity,
            unpublishable=unpublishable_requeue_due(
                view, evidence, identity, recipe, entry, deployed
            ),
            recheck=recheck_due(
                recheck, recipe.key, recipe.content_sha256, evidence, deployed
            ),
        )
        if why is not None:
            due.add(recipe.key)
    entries = state_data.get("recipes", {})
    due.update(
        recipe.key
        for recipe in recipes
        if recovery.changed_release(entries.get(recipe.key, {}), deployed) is not None
    )
    return due

"""Derive the ordered <=2-Spark qualification authority and campaign.

Nothing here is committed: the authority is a pure function of this checkout's
generated catalog, so recipe pull requests never edit it. Use ``--output-dir``
to write it, or import ``build`` to get the documents in memory.

The authority binds the catalog that ``tools/build-catalog-index`` generated
from this checkout: its source commit, contract release tag, index digests and
the stack identity of every package.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any, Literal

from recipe_tooling.paths import REPO_ROOT
from recipe_tooling.qualification.catalog_source import current_catalog_package_tree
from recipe_tooling.qualification.coverage_identity import execution_stack_identity
from recipe_tooling.qualification.definitions_loader import MAX_NODES
from recipe_tooling.qualification.sweep_settings import SETTINGS
from vonk_forge_contracts import (
    RecipeDefinition,
    read_model_display,
)
from vonk_forge_contracts.qualification_authority import (
    QualificationAuthority,
    QualificationBatch,
    QualificationBatchAssignment,
    QualificationCampaignManifest,
    RecoveryCoverage,
    RecoveryCoverageDefinition,
    RecoveryCoverageMember,
    RecoveryCoverageRef,
    RecoveryFailureMode,
    recovery_coverage_id,
)

ROOT = REPO_ROOT

QUALIFICATION = ROOT / "qualification"

AUTHORITY_ID = SETTINGS.authority_id
_RECIPE_ROW = re.compile(r"[a-z0-9][a-z0-9-]{0,62}/[a-z0-9][a-z0-9-]{0,62}\Z")
_SHA256 = re.compile(r"[0-9a-f]{64}\Z")
_COMMIT = re.compile(r"[0-9a-f]{40}\Z")
_FIXTURE_MARKERS = {"$fixture_data_uri", "$fixture_base64"}


def _document_bytes(content: bytes, description: str) -> dict[str, Any]:
    value = json.loads(content.decode("utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"{description} must contain a JSON object")
    return value


def _document(path: Path) -> dict[str, Any]:
    return _document_bytes(path.read_bytes(), path.relative_to(ROOT).as_posix())


def _recipe_key(document: dict[str, Any]) -> str:
    identity = document.get("identity")
    if not isinstance(identity, dict):
        raise TypeError("catalog recipe identity is malformed")
    key = f"{identity.get('publisher')}/{identity.get('slug')}"
    if _RECIPE_ROW.fullmatch(key) is None:
        raise ValueError(f"catalog recipe key is malformed: {key}")
    return key


def _unique_fixture_ids(values: list[Any]) -> list[str]:
    result: list[str] = []
    for value in values:
        if not isinstance(value, str):
            raise TypeError("qualification fixture reference must be a string")
        if value not in result:
            result.append(value)
    return result


def _artifact_fixture_ids(item: dict[str, Any]) -> list[str]:
    fixture_ids: list[Any] = []
    cases = [item, *item.get("cases", [])]
    for case in cases:
        inputs = case.get("inputs")
        if not isinstance(inputs, list):
            raise TypeError("artifact qualification inputs must be an array")
        for fixture_input in inputs:
            if not isinstance(fixture_input, dict):
                raise TypeError("artifact qualification input must be an object")
            fixture_ids.append(fixture_input.get("fixture"))
    return _unique_fixture_ids(fixture_ids)


def _service_fixture_ids(case_ids: list[str], templates: dict[str, Any]) -> list[str]:
    fixture_ids: list[str] = []

    def visit(value: Any) -> None:
        if isinstance(value, dict):
            for key, child in value.items():
                if key in _FIXTURE_MARKERS:
                    fixture_ids.append(child)
                else:
                    visit(child)
        elif isinstance(value, list):
            for child in value:
                visit(child)

    for case_id in case_ids:
        template = templates.get(case_id)
        if not isinstance(template, dict):
            raise TypeError(f"service smoke case template is missing: {case_id}")
        visit(template.get("body"))
        visit(template.get("assertions"))
    return _unique_fixture_ids(fixture_ids)


def _model_license_refs(
    recipe: dict[str, Any], models_by_digest: dict[str, dict[str, Any]]
) -> list[dict[str, Any]]:
    model_refs = recipe.get("models")
    if not isinstance(model_refs, list):
        raise TypeError("recipe model references must be an array")
    result: list[dict[str, Any]] = []
    for selected in model_refs:
        if not isinstance(selected, dict) or not isinstance(
            selected.get("model"), dict
        ):
            raise TypeError("recipe model selection is malformed")
        reference = selected["model"]
        digest = reference.get("content_sha256")
        if not isinstance(digest, str) or _SHA256.fullmatch(digest) is None:
            raise ValueError("recipe model selection lacks a content digest")
        entity = models_by_digest.get(digest)
        if entity is None or entity.get("content_sha256") != digest:
            raise ValueError(f"recipe Model is absent from catalog: {digest}")
        document = entity.get("document")
        if not isinstance(document, dict) or document.get("kind") != "model":
            raise ValueError(f"catalog identity is not a Model: {digest}")
        # The licence is a Model display fact; the entity ships the display.
        try:
            display = read_model_display(entity.get("display") or {})
        except ValueError as error:
            raise TypeError(f"Model license is malformed: {digest}") from error
        key = f"{display.identity.publisher}/{display.identity.slug}"
        if key != f"{reference.get('publisher')}/{reference.get('slug')}":
            raise ValueError(f"recipe Model identity or license does not match: {key}")
        license_ref: dict[str, Any] = {
            "key": key,
            "content_sha256": digest,
            "spdx": display.license.spdx,
            "url": display.license.url,
            "attribution": list(display.license.attribution),
        }
        restrictions = display.license.territorial_restrictions
        if restrictions is not None:
            license_ref["territorial_restrictions"] = restrictions.model_dump(
                mode="json"
            )
        result.append(license_ref)
    return result


def _execution_batches(
    rows: list[dict[str, Any]],
) -> tuple[list[QualificationBatch], dict[str, tuple[str, int]]]:
    """Pair single-node rows and schedule every dual-node row exclusively."""

    singles = sorted(
        (row for row in rows if row["node_count"] == 1),
        key=lambda row: row["sequence"],
    )
    duals = sorted(
        (row for row in rows if row["node_count"] == 2),
        key=lambda row: row["sequence"],
    )
    if any(row["node_count"] not in (1, 2) for row in rows):
        raise ValueError("only one- and two-node recipes belong in the authority")

    pending: list[
        tuple[
            int,
            Literal["paired-single", "single", "exclusive-dual"],
            list[dict[str, Any]],
        ]
    ] = []
    for offset in range(0, len(singles), 2):
        assignments = singles[offset : offset + 2]
        mode: Literal["paired-single", "single", "exclusive-dual"] = (
            "paired-single" if len(assignments) == 2 else "single"
        )
        pending.append((assignments[0]["sequence"], mode, assignments))
    pending.extend((row["sequence"], "exclusive-dual", [row]) for row in duals)
    pending.sort(key=lambda item: (item[0], item[1]))

    batches: list[QualificationBatch] = []
    assignment_by_recipe: dict[str, tuple[str, int]] = {}
    for sequence, (_, mode, assigned_rows) in enumerate(pending, start=1):
        batch_id = f"batch-{sequence:03d}"
        assignments = [
            QualificationBatchAssignment(
                recipe=row["key"],
                lane=lane,
                node_count=row["node_count"],
            )
            for lane, row in enumerate(assigned_rows, start=1)
        ]
        batch = QualificationBatch(
            sequence=sequence,
            id=batch_id,
            mode=mode,
            assignments=assignments,
        )
        batches.append(batch)
        for assignment in assignments:
            assignment_by_recipe[assignment.recipe] = (batch_id, assignment.lane)
    if set(assignment_by_recipe) != {row["key"] for row in rows}:
        raise ValueError("execution batches must assign every in-scope recipe once")
    return batches, assignment_by_recipe


def _recovery_coverage_definitions(
    rows: list[dict[str, Any]],
) -> tuple[list[RecoveryCoverage], dict[str, list[dict[str, Any]]]]:
    """Build exact typed recovery groups and references for every authority row."""

    groups: dict[tuple[RecoveryFailureMode, str, str, str], list[dict[str, Any]]] = {}
    for row in rows:
        modes: list[RecoveryFailureMode] = (
            ["single-host-restart"]
            if row["node_count"] == 1
            else ["dual-rank-loss-recovery", "dual-host-restart"]
        )
        for failure_mode in modes:
            recipe_specific = failure_mode == "dual-rank-loss-recovery"
            discriminator = row["key"] if recipe_specific else ""
            group_key = (
                failure_mode,
                row["runtime_stack_sha256"],
                row["topology_sha256"],
                discriminator,
            )
            groups.setdefault(group_key, []).append(row)

    definitions: list[RecoveryCoverage] = []
    refs_by_recipe: dict[str, list[dict[str, Any]]] = {row["key"]: [] for row in rows}
    for (failure_mode, _, _, _), group_rows in sorted(groups.items()):
        ordered_rows = sorted(group_rows, key=lambda row: row["key"])
        representative = min(
            ordered_rows,
            key=lambda row: (
                row["package"]["expected_bytes"],
                row["sequence"],
                row["key"],
            ),
        )
        members = [
            RecoveryCoverageMember(
                recipe=row["key"],
                recipe_content_sha256=row["content_sha256"],
                package_sha256=row["package"]["sha256"],
                model_content_sha256s=sorted(
                    {
                        reference["content_sha256"]
                        for reference in row["model_license_refs"]
                    }
                ),
                runtime_stack_sha256=row["runtime_stack_sha256"],
                topology_sha256=row["topology_sha256"],
            )
            for row in ordered_rows
        ]
        shared = len(members) > 1
        definition = RecoveryCoverageDefinition(
            failure_mode=failure_mode,
            representative_recipe=representative["key"],
            members=members,
            shared=shared,
            equivalence_rationale=(
                "Every member binds the same published runtime stack and topology, "
                "so one representative recovery run covers the group."
                if shared
                else "Recovery evidence is dedicated to this exact recipe and failure mode."
            ),
        )
        coverage = RecoveryCoverage(
            **definition.model_dump(mode="json", exclude_none=True),
            coverage_id=recovery_coverage_id(definition),
        )
        definitions.append(coverage)
        for row in ordered_rows:
            role = (
                "representative"
                if shared and row["key"] == representative["key"]
                else "shared-member"
                if shared
                else "dedicated"
            )
            refs_by_recipe[row["key"]].append(
                RecoveryCoverageRef(
                    coverage_id=coverage.coverage_id,
                    failure_mode=failure_mode,
                    representative_recipe=representative["key"],
                    role=role,
                ).model_dump(mode="json")
            )
    return definitions, refs_by_recipe


def _stack_identities(
    catalog_recipes: dict[str, dict[str, Any]], catalog_root: Path
) -> dict[str, dict[str, Any]]:
    """Hash each stack from the digest-verified package of the generated catalog."""

    identities: dict[str, dict[str, Any]] = {}
    for key, entry in catalog_recipes.items():
        recipe = RecipeDefinition.model_validate(entry["document"])
        package = entry.get("package")
        if not isinstance(package, dict):
            raise TypeError(f"catalog recipe package is missing: {key}")
        with current_catalog_package_tree(
            catalog_root, package, recipe, entry["content_sha256"]
        ) as package_root:
            identities[key] = execution_stack_identity(
                package_root, recipe, recipe.execution.build
            )
    return identities


def build(catalog_root: Path = ROOT) -> dict[str, bytes]:
    """Return ``{relative path: bytes}`` for the authority and campaign."""

    gate_review = _document(QUALIFICATION / "review-gates.json")
    if gate_review.get("schema_version") != 2:
        raise ValueError("qualification review gates must be schema 2")

    index_path = catalog_root / "catalog-index.json"
    qualification_path = catalog_root / "qualification" / "qualification-index.json"
    if not index_path.is_file() or not qualification_path.is_file():
        raise ValueError(
            f"generated catalog is missing under {catalog_root}; "
            "run tools/build-catalog-index"
        )
    catalog_bytes = index_path.read_bytes()
    qualification_bytes = qualification_path.read_bytes()
    catalog = _document_bytes(catalog_bytes, "catalog-index.json")
    qualification = _document_bytes(qualification_bytes, "qualification-index.json")
    repository = catalog.get("repository")
    if repository != "CarstVaartjes/vonk-forge-recipes":
        raise ValueError("catalog repository does not match this library")
    source_commit = catalog.get("source_commit")
    if not isinstance(source_commit, str) or _COMMIT.fullmatch(source_commit) is None:
        raise ValueError("catalog source commit must be a full Git SHA")
    contract_version = catalog.get("contract_version")
    if not isinstance(contract_version, str) or not re.fullmatch(
        r"[0-9]+\.[0-9]+\.[0-9]+", contract_version
    ):
        raise ValueError("catalog contract version is invalid")
    release_tag = f"v{contract_version}"

    catalog_recipes: dict[str, dict[str, Any]] = {}
    for entry in catalog.get("recipes", []):
        if not isinstance(entry, dict) or not isinstance(entry.get("document"), dict):
            raise TypeError("catalog recipe entry is malformed")
        key = _recipe_key(entry["document"])
        if key in catalog_recipes:
            raise ValueError(f"catalog contains duplicate recipe key: {key}")
        catalog_recipes[key] = entry

    models_by_digest: dict[str, dict[str, Any]] = {}
    model_documents: dict[str, dict[str, Any]] = {}
    for entity in catalog.get("catalog_entities", []):
        if not isinstance(entity, dict) or not isinstance(entity.get("document"), dict):
            continue
        if entity["document"].get("kind") != "model":
            continue
        digest = entity.get("content_sha256")
        if not isinstance(digest, str) or digest in models_by_digest:
            raise ValueError("catalog Model content identities must be unique")
        models_by_digest[digest] = entity
        identity = entity["document"].get("identity")
        if not isinstance(identity, dict):
            raise TypeError("catalog Model identity is malformed")
        publisher = identity.get("publisher")
        slug = identity.get("slug")
        if not isinstance(publisher, str) or not isinstance(slug, str):
            raise TypeError("catalog Model identity is malformed")
        model_key = f"{publisher}/{slug}"
        if model_key in model_documents:
            raise ValueError(f"catalog Model identity is duplicated: {model_key}")
        model_documents[model_key] = entity["document"]

    stack_identities = _stack_identities(catalog_recipes, catalog_root)

    capacity_reviews = gate_review.get("capacity_reviews")
    if not isinstance(capacity_reviews, dict):
        raise TypeError("capacity_reviews must be an object")
    if set(capacity_reviews) - set(catalog_recipes):
        raise ValueError("capacity review references an absent catalog recipe")

    indexed_recipes: Any = qualification.get("recipes")
    service_recipes: Any = qualification.get("service_recipes")
    service_templates: Any = qualification.get("service_case_templates")
    fixtures: Any = qualification.get("fixtures")
    if not all(
        isinstance(value, dict)
        for value in (indexed_recipes, service_recipes, service_templates, fixtures)
    ):
        raise ValueError("qualification index is missing a required object")

    campaign_rows: list[dict[str, Any]] = []
    out_of_scope: list[str] = []
    for key in sorted(catalog_recipes):
        recipe_entry = catalog_recipes[key]
        recipe = recipe_entry["document"]
        topology = recipe.get("topology")
        package = recipe_entry.get("package")
        if not isinstance(topology, dict) or not isinstance(package, dict):
            raise TypeError(f"catalog topology or package is malformed: {key}")
        node_count = topology.get("node_count")
        if not isinstance(node_count, int):
            raise TypeError(f"catalog topology node count is malformed: {key}")
        if node_count > MAX_NODES:
            out_of_scope.append(key)
            continue
        if node_count not in (1, 2):
            raise ValueError(f"campaign topology is unsupported: {key}")

        content_sha256 = recipe_entry.get("content_sha256")
        if (
            not isinstance(content_sha256, str)
            or _SHA256.fullmatch(content_sha256) is None
        ):
            raise ValueError(f"recipe content digest is malformed: {key}")
        indexed = indexed_recipes.get(key)
        service = service_recipes.get(key)
        if (indexed is None) == (service is None):
            raise ValueError(f"recipe must have exactly one qualification row: {key}")
        if indexed is not None:
            if (
                not isinstance(indexed, dict)
                or indexed.get("content_sha256") != content_sha256
            ):
                raise ValueError(f"artifact qualification digest differs for {key}")
            cases = indexed.get("cases", [])
            if not isinstance(cases, list):
                raise ValueError(f"artifact qualification cases are malformed: {key}")
            smoke_cases = ["default", *[case.get("id") for case in cases]]
            qualification_inputs = _artifact_fixture_ids(indexed)
            interface = indexed.get("interface")
        else:
            if (
                not isinstance(service, dict)
                or service.get("content_sha256") != content_sha256
            ):
                raise ValueError(f"service qualification digest differs for {key}")
            smoke_cases = service.get("smoke_cases")
            if not isinstance(smoke_cases, list) or not smoke_cases:
                raise ValueError(f"service smoke cases are malformed: {key}")
            qualification_inputs = _service_fixture_ids(smoke_cases, service_templates)
            interface = "openai-service"
        if any(not isinstance(case_id, str) for case_id in smoke_cases):
            raise ValueError(f"qualification smoke case ID is malformed: {key}")
        if any(fixture_id not in fixtures for fixture_id in qualification_inputs):
            raise ValueError(f"qualification fixture reference is absent for {key}")

        license_refs = _model_license_refs(recipe, models_by_digest)
        review_gates: list[dict[str, str]] = []
        capacity_reason = capacity_reviews.get(key)
        if capacity_reason is not None:
            if not isinstance(capacity_reason, str) or not capacity_reason:
                raise ValueError(f"capacity review reason is invalid: {key}")
            review_gates.append({"kind": "capacity-review", "reason": capacity_reason})
        disposition = "capacity-review" if capacity_reason is not None else "actionable"
        row: dict[str, Any] = {
            "sequence": len(campaign_rows) + 1,
            "key": key,
            "recipe_version": recipe.get("release", {}).get("version"),
            "content_sha256": content_sha256,
            "package": {
                "path": package.get("path"),
                "sha256": package.get("sha256"),
                "expected_bytes": package.get("expected_bytes"),
                "media_type": package.get("media_type"),
            },
            "node_count": node_count,
            "interface": interface,
            "disposition": disposition,
            "model_license_refs": license_refs,
            "qualification_inputs": qualification_inputs,
            "smoke_cases": smoke_cases,
            "review_gates": review_gates,
            "runtime_stack_sha256": stack_identities[key]["runtime_stack_sha256"],
            "topology_sha256": stack_identities[key]["topology_sha256"],
            "recovery_coverage_refs": [],
        }
        if review_gates:
            row["disposition_reason"] = "; ".join(
                gate["reason"] for gate in review_gates
            )
        campaign_rows.append(row)

    if any(
        key not in {row["key"] for row in campaign_rows} for key in capacity_reviews
    ):
        raise ValueError("capacity review must only name an in-scope campaign recipe")

    batches, _ = _execution_batches(campaign_rows)
    coverage_definitions, refs_by_recipe = _recovery_coverage_definitions(campaign_rows)
    for row in campaign_rows:
        row["recovery_coverage_refs"] = refs_by_recipe[row["key"]]

    authority_model = QualificationAuthority.model_validate(
        {
            "schema_version": 5,
            "authority_id": AUTHORITY_ID,
            "catalog": {
                "repository": repository,
                "commit": source_commit,
                "release_tag": release_tag,
                "source_commit": source_commit,
                "catalog_index_sha256": hashlib.sha256(catalog_bytes).hexdigest(),
                "qualification_index_sha256": hashlib.sha256(
                    qualification_bytes
                ).hexdigest(),
                "recipe_count": len(catalog_recipes),
            },
            "scope": {
                "maximum_node_count": 2,
                "recipe_count": len(campaign_rows),
                "excluded_topology_recipe_keys": out_of_scope,
            },
            "recipes": campaign_rows,
            "batches": batches,
            "recovery_coverage": coverage_definitions,
        }
    )
    authority = authority_model.model_dump(mode="json", exclude_none=True)
    campaign_model = QualificationCampaignManifest.model_validate(
        {
            "schema_version": 2,
            "qualification_authority": f"../authorities/{AUTHORITY_ID}.json",
            "fixture_manifest": "../qualification-index.json",
            "options": {
                "cleanup": "stop",
                "operation_timeout_seconds": 86400,
                "poll_interval_seconds": 5,
            },
        }
    )
    campaign = campaign_model.model_dump(mode="json", exclude_none=True)
    return {
        f"authorities/{AUTHORITY_ID}.json": (
            json.dumps(authority, ensure_ascii=False, indent=2) + "\n"
        ).encode("utf-8"),
        f"campaigns/{AUTHORITY_ID}.json": (
            json.dumps(campaign, ensure_ascii=False, indent=2) + "\n"
        ).encode("utf-8"),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--catalog-root",
        type=Path,
        default=ROOT,
        help="directory holding the generated catalog-index.json, "
        "qualification/qualification-index.json and packages/ "
        "(default: this checkout; run tools/build-catalog-index first)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="directory to write authorities/ and campaigns/ into",
    )
    args = parser.parse_args(argv)
    try:
        outputs = build(args.catalog_root)
        for relative, content in outputs.items():
            path = args.output_dir / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
        print(f"wrote qualification authority and campaign to {args.output_dir}")
        return 0
    except (OSError, TypeError, ValueError, json.JSONDecodeError) as error:
        print(f"build-qualification-authority: {error}", file=sys.stderr)
        return 1

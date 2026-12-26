"""A pass survives a change of text alone, and nothing else."""

import copy
import json

import pytest
from repo_root import ROOT
from sweep_fakes import FakeModel, FakeRecipe, Gateway, make_sweep
from test_qualification_status import A, evidence, record

from recipe_tooling.qualification.documents import recipe_document
from recipe_tooling.qualification.evidence_retention import retained
from recipe_tooling.qualification.identity import execution_sha256
from recipe_tooling.qualification.status import published_status
from spark_sweep.definitions import Definitions
from spark_sweep.lifecycle import RecipeStatus
from vonk_forge_contracts import (
    QualificationBlame,
    QualificationChange,
    QualificationOutcome,
    QualificationRuntimeImage,
    QualificationStatus,
    RecipeDefinition,
    document_sha256,
)

DOCUMENT = json.loads(
    (
        ROOT / "contracts/src/vonk_forge_contracts/examples/recipe-option-memory.json"
    ).read_text()
)
SOURCE = "5" * 64


def edited(path, value):
    document = copy.deepcopy(DOCUMENT)
    target = document
    for step in path[:-1]:
        target = target[step]
    target[path[-1]] = value
    return document


def identity(document, *, digest=True, **update):
    return A.model_copy(
        update={
            "content_sha256": document_sha256(document),
            "execution_sha256": execution_sha256(document) if digest else None,
            "source_bundle_sha256": SOURCE,
            **update,
        }
    )


TEXT = {
    "source": (("provenance", "source_reference"), "https://example.test/@new"),
    "attribution": (("provenance", "attribution"), ["Someone else"]),
    "version": (("release", "version"), "99.0"),
    "date": (("release", "released_at"), "2030-01-01"),
}
ROLE = ("topology", "roles", 0, "resources")
EXECUTED = {
    "identity": (("identity", "slug"), "another"),
    "model": (("models", 0, "model", "content_sha256"), "0" * 64),
    "mount": (("models", 0, "files", 0, "mount", "target"), "/elsewhere"),
    "base image": (("execution", "build", "base_image", "digest"), "0" * 64),
    "dockerfile": (("execution", "build", "dockerfile"), "Dockerfile.other"),
    "build network": (("execution", "build", "network", "hosts"), ["example.test"]),
    "entrypoint": (("runtime", "entrypoint"), ["other"]),
    "arguments": (("runtime", "arguments"), [{"name": "max-num-seqs", "value": 2}]),
    "environment": (("runtime", "environment"), [{"name": "A", "value": "1"}]),
    "stop timeout": (("runtime", "lifecycle", "stop_timeout_seconds"), 31),
    "memory": ((*ROLE, "memory", "peak_bytes"), 7),
    "disk": ((*ROLE, "disk", "working_bytes"), 7),
    "topology": (("topology", "parallelism", "backend"), "other"),
    "interface": (("interfaces", 0, "port"), 9000),
    "smoke": (("validation", "serving", "checks", 0, "name"), "other"),
    "setting": (("settings", "context_tokens", "value"), 2048),
    "option": (("options", 0, "choices", 0, "env"), {"A": "1"}),
    "a field a later contract adds": (("release", "channel"), "nightly"),
}


@pytest.mark.parametrize("name", TEXT)
def test_a_text_change_keeps_the_published_pass(name):
    changed = edited(*TEXT[name])
    RecipeDefinition.model_validate(changed)
    passed = record(identity(DOCUMENT))
    view = published_status(evidence(passed), identity(changed))
    assert view.status == QualificationStatus.WORKING
    assert view.last_pass == passed


@pytest.mark.parametrize("name", EXECUTED)
def test_any_other_change_asks_for_a_new_run(name):
    changed = edited(*EXECUTED[name])
    view = published_status(evidence(record(identity(DOCUMENT))), identity(changed))
    assert view.status == QualificationStatus.RECHECK
    assert view.changed == (QualificationChange.RECIPE,)


@pytest.mark.parametrize(
    "update",
    [
        {"model_digests": ("0" * 64,)},
        {"required_sparks": 2},
        {
            "runtime_image": QualificationRuntimeImage(
                build_key="b" * 64, image_digest="sha256:" + "0" * 64
            )
        },
    ],
)
def test_what_the_document_does_not_decide_is_still_compared(update):
    current = identity(DOCUMENT, **update)
    view = published_status(evidence(record(identity(DOCUMENT))), current)
    assert view.status == QualificationStatus.RECHECK


def test_the_image_stands_for_its_build_inputs_only_when_the_record_names_one():
    current = identity(DOCUMENT, source_bundle_sha256="6" * 64)
    passed = record(identity(DOCUMENT))
    assert (
        published_status(evidence(passed), current).status
        == QualificationStatus.WORKING
    )
    unbound = record(identity(DOCUMENT, runtime_image=None))
    assert (
        published_status(evidence(unbound), current).status
        == QualificationStatus.RECHECK
    )


def test_a_recipe_failure_after_the_pass_counts_over_a_text_change():
    failed = record(
        identity(edited(*TEXT["date"])),
        QualificationOutcome.FAILED,
        QualificationBlame.RECIPE,
        day=1,
    )
    view = published_status(
        evidence(record(identity(DOCUMENT)), failed), identity(DOCUMENT)
    )
    assert view.status == QualificationStatus.FAILED_RECIPE


@pytest.mark.parametrize("recorded", [True, False])
def test_with_the_digest_on_one_side_only_the_whole_document_decides(recorded):
    passed = record(identity(DOCUMENT, digest=recorded))
    same = identity(DOCUMENT, digest=not recorded)
    text = identity(edited(*TEXT["version"]), digest=not recorded)
    assert (
        published_status(evidence(passed), same).status == QualificationStatus.WORKING
    )
    assert (
        published_status(evidence(passed), text).status == QualificationStatus.RECHECK
    )


def test_retention_keeps_the_pass_a_text_change_relies_on():
    changed = edited(*TEXT["version"])
    current = identity(changed)
    kept = retained(
        evidence(record(identity(DOCUMENT))),
        RecipeDefinition.model_validate(changed),
        current.content_sha256,
    )
    assert published_status(kept, current).status == QualificationStatus.WORKING


def test_the_source_names_the_execution_digest_of_each_recipe_it_authored():
    executions = Definitions.load().executions
    for path in sorted((ROOT / "recipes").glob("*.json"))[:3]:
        document = recipe_document(path.stem)
        assert executions[document_sha256(document)] == execution_sha256(document)


@pytest.fixture
def gateway():
    gateway = Gateway()
    yield gateway
    gateway.stop()


@pytest.mark.parametrize(
    ("same", "status"), [(True, RecipeStatus.PASSED), (False, RecipeStatus.PENDING)]
)
def test_the_sweep_leaves_a_text_change_alone(tmp_path, gateway, same, status):
    before, after = "a" * 64, "b" * 64
    executions = {before: "e" * 64, after: ("e" if same else "f") * 64}
    fake = FakeRecipe("example", ("1" * 64,), content=before)
    models = [FakeModel("1" * 64)]
    sweep, fleet, _ = make_sweep(
        tmp_path, [fake], models, gateway=gateway, executions=executions
    )
    assert sweep.run() == 0
    assert sweep.state.status(fake.key) == RecipeStatus.PASSED
    fake.content = after
    again, _, _ = make_sweep(
        tmp_path, [fake], models, fleet=fleet, executions=executions
    )
    again.refresh_catalog()
    assert again.state.status(fake.key) == status

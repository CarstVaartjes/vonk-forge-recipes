"""Relations every recipe keeps with what its values point at.

Each test reads both sides from their owners (the recipe, its build context) for
every recipe the catalog ships, so a new recipe is covered without naming it here.
"""

from __future__ import annotations

import hashlib
import itertools
import re
from collections import Counter
from pathlib import Path
from typing import Any

import pytest
from documents import shipped_recipes
from repo_root import ROOT

from vonk_forge_contracts import RecipeDefinition
from vonk_forge_contracts.recipe import RecipeJobInterface

SLUGS = sorted(path.stem for path in (ROOT / "recipes").glob("*.json"))
MODEL_PATH = re.compile(r"/models/[^\s\"',;:=}\]]+")


def _recipe(slug: str) -> RecipeDefinition:
    return shipped_recipes()[slug]


def _with_options() -> list[str]:
    return [slug for slug in SLUGS if _recipe(slug).options]


def _topology_without_memory(definition: RecipeDefinition) -> dict[str, Any]:
    # A choice may declare the memory its roles run on; nothing else in the topology moves.
    topology = definition.topology.model_dump()
    for role in topology["roles"]:
        role["resources"].pop("memory")
    return topology


def test_recipes_with_options_exist() -> None:
    assert _with_options()


@pytest.mark.parametrize("slug", _with_options())
def test_every_choice_combination_compiles_to_one_runtime(slug: str) -> None:
    base = _recipe(slug)
    options = base.options or []
    assert base.with_option_choices({}) == base.with_option_choices(
        base.resolve_options()
    )
    allowed = Counter(argument.name for argument in base.runtime.arguments)
    names = [option.name for option in options]
    for values in itertools.product(*([c.value for c in o.choices] for o in options)):
        chosen = base.with_option_choices(dict(zip(names, values, strict=True)))
        counts = Counter(argument.name for argument in chosen.runtime.arguments)
        repeated = {name for name, n in counts.items() if n > max(1, allowed[name])}
        assert not repeated, (values, repeated)
        assert chosen.models == base.models
        assert chosen.interfaces == base.interfaces
        assert chosen.execution == base.execution
        assert chosen.validation == base.validation
        assert _topology_without_memory(chosen) == _topology_without_memory(base)


def _launch_values(definition: RecipeDefinition) -> list[str]:
    """Every argument and environment value a launch can receive, choices included."""
    values = [str(a.value) for a in definition.runtime.arguments if a.value is not None]
    values += [str(variable.value) for variable in definition.runtime.environment]
    for option in definition.options or []:
        for choice in option.choices:
            values += [str(a.value) for a in choice.args if a.value is not None]
            values += [str(value) for value in choice.env.values()]
    return values


def _model_paths(slug: str) -> set[str]:
    return {
        found.rstrip("/.")
        for value in _launch_values(_recipe(slug))
        for found in MODEL_PATH.findall(value)
    }


def _naming_model_paths() -> list[str]:
    return [slug for slug in SLUGS if _model_paths(slug)]


def test_recipes_name_model_paths_in_their_launch() -> None:
    assert _naming_model_paths()


@pytest.mark.parametrize("slug", _naming_model_paths())
def test_model_paths_in_the_launch_are_mounted(slug: str) -> None:
    targets = {
        file.mount.target.rstrip("/")
        for selection in _recipe(slug).models
        for file in selection.files
    }
    for path in _model_paths(slug):
        # The path is a mounted file or directory, inside one, or a parent of one.
        assert any(
            path == target
            or path.startswith(f"{target}/")
            or target.startswith(f"{path}/")
            for target in targets
        ), f"{path} is not under any mount target of {slug}"


def _workflow_recipes() -> list[str]:
    return [
        slug
        for slug in SLUGS
        if any(a.name == "workflow-sha256" for a in _recipe(slug).runtime.arguments)
    ]


def test_recipes_with_a_workflow_digest_exist() -> None:
    assert _workflow_recipes()


@pytest.mark.parametrize("slug", _workflow_recipes())
def test_the_workflow_digest_is_the_shipped_workflow(slug: str) -> None:
    definition = _recipe(slug)
    arguments = {a.name: a.value for a in definition.runtime.arguments}
    name = Path(str(arguments["workflow"])).name
    context = ROOT / definition.execution.build.context.path
    shipped = [path for path in context.rglob(name) if path.is_file()]
    assert len(shipped) == 1, shipped
    digest = hashlib.sha256(shipped[0].read_bytes()).hexdigest()
    assert digest == arguments["workflow-sha256"]


def _job_recipes() -> list[str]:
    return [
        slug
        for slug in SLUGS
        if any(
            isinstance(interface, RecipeJobInterface)
            for interface in _recipe(slug).interfaces
        )
    ]


def test_job_recipes_exist() -> None:
    assert _job_recipes()


@pytest.mark.parametrize("slug", _job_recipes())
def test_job_input_contracts_compile(slug: str) -> None:
    """Mirror the Controller's ArtifactInputContract.slots_are_consistent rules."""
    for interface in _recipe(slug).interfaces:
        if not isinstance(interface, RecipeJobInterface) or interface.input is None:
            continue
        declared = interface.input
        if declared.slots is None:
            continue
        ids = [slot.id for slot in declared.slots]
        assert len(ids) == len(set(ids)), f"{slug}: duplicate input slot ids"
        aggregate = set(declared.media_types)
        for slot in declared.slots:
            assert set(slot.media_types) <= aggregate, (
                f"{slug}/{slot.id}: media type undeclared on input"
            )
            assert slot.max_total_bytes <= declared.max_bytes, (
                f"{slug}/{slot.id}: max_total_bytes exceeds input max_bytes"
            )
        if declared.required:
            assert any(slot.min_files > 0 for slot in declared.slots), (
                f"{slug}: required artifact input has no required slot"
            )

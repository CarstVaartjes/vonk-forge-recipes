"""What an adapter's build context ships is used, and what it pins matches its owner.

Parameterized over the build contexts the catalog's recipes use, so a new adapter is
covered without naming it here.
"""

from __future__ import annotations

import re
from collections import defaultdict
from functools import cache
from pathlib import Path

import pytest
from repo_root import ROOT

from recipe_tooling.qualification.documents import model, recipe
from vonk_forge_contracts import RecipeDefinition

# Build-time steps an image must run: source patches, appliers and image checks.
STEP = re.compile(r"^(?:patch|apply|verify|check)[-_][\w.-]*\.py$")
# Files that describe a step rather than run it.
NOT_RUNNERS = {".md", ".json", ".lock", ".txt", ".patch", ".diff"}
PAYLOAD_REVISION = re.compile(r"executable_payload_revision=([0-9a-f]{40})")


@cache
def _contexts() -> dict[str, list[RecipeDefinition]]:
    contexts: dict[str, list[RecipeDefinition]] = defaultdict(list)
    for path in sorted((ROOT / "recipes").glob("*.json")):
        definition = recipe(path.stem)
        contexts[definition.execution.build.context.path].append(definition)
    return dict(contexts)


def _files(context: str) -> list[Path]:
    return sorted(
        path
        for path in (ROOT / context).rglob("*")
        if path.is_file() and "__pycache__" not in path.parts
    )


def _instructions(dockerfile: str) -> list[str]:
    text = (ROOT / dockerfile).read_text(encoding="utf-8")
    lines = [line for line in text.splitlines() if not line.lstrip().startswith("#")]
    return re.sub(r"\\\n", " ", "\n".join(lines)).splitlines()


def _shipped_steps() -> list[tuple[str, str]]:
    """(context, step script) for every build step a Dockerfile copies by name."""
    found: list[tuple[str, str]] = []
    for context, recipes in sorted(_contexts().items()):
        copies = "\n".join(
            line
            for definition in recipes
            for line in _instructions(definition.execution.build.dockerfile)
            if re.match(r"\s*(?:COPY|ADD)\s", line, re.IGNORECASE)
        )
        found += [
            (context, path.relative_to(ROOT / context).as_posix())
            for path in _files(context)
            if STEP.match(path.name)
            and re.search(
                rf"(?:^|[\s/]){re.escape(path.name)}(?:\s|$)", copies, re.MULTILINE
            )
        ]
    return found


def test_images_ship_build_steps() -> None:
    assert _shipped_steps()


@pytest.mark.parametrize(("context", "step"), _shipped_steps())
def test_a_shipped_build_step_is_run(context: str, step: str) -> None:
    script = ROOT / context / step
    runs = [
        line
        for definition in _contexts()[context]
        for line in _instructions(definition.execution.build.dockerfile)
        if re.match(r"\s*RUN\s", line, re.IGNORECASE)
    ]
    # The image runs it while building, or a launcher in the context runs it at start.
    callers = [
        path
        for path in _files(context)
        if path != script
        and path.suffix not in NOT_RUNNERS
        and not path.name.startswith(("Dockerfile", "test_"))
        and script.stem in path.read_text(encoding="utf-8", errors="replace")
    ]
    assert callers or any(script.stem in line for line in runs), (
        f"{context} copies {step} into the image but nothing runs it"
    )


def _payload_pins() -> list[tuple[str, str]]:
    return [
        (context, path.relative_to(ROOT).as_posix())
        for context in sorted(_contexts())
        for path in _files(context)
        if path.suffix in {".sh", ".py", ""}
        and PAYLOAD_REVISION.search(path.read_text(encoding="utf-8", errors="replace"))
    ]


def test_wrappers_pin_their_payload_revision() -> None:
    assert _payload_pins()


@pytest.mark.parametrize(("context", "wrapper"), _payload_pins())
def test_the_pinned_payload_revision_is_the_selected_models(
    context: str, wrapper: str
) -> None:
    text = (ROOT / wrapper).read_text(encoding="utf-8")
    pinned = set(PAYLOAD_REVISION.findall(text))
    revisions = {
        # A GitHub release source has no revision; it cannot be the pinned one.
        getattr(model(selection.model.slug).source, "revision", None)
        for definition in _contexts()[context]
        for selection in definition.models
    }
    assert pinned <= revisions

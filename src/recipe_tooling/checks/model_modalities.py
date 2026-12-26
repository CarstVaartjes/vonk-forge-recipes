"""Fail when a Model's capabilities disagree with its modalities or its routes.

For a Model that is not a generator, ``image-understanding`` holds exactly when
``image`` is an input modality, ``audio-understanding`` exactly when ``audio``
is, and ``video-understanding`` exactly when ``video`` is. The Model records the
checkpoint's own ability (its config at the pinned revision); a launch that
switches a modality off is a Recipe fact, not a Model fact.

A Model a recipe serves (its first model selection) also declares what that
recipe's API document says the route serves, in any option variant: a chat
route needs ``text-generation``, and ``chat`` unless it serves only the plain
completions endpoint (chat completions, responses and messages are chat APIs);
reasoning other than ``none`` needs ``reasoning``, and tools other than ``none``
need ``tool-use``. The API document is typed evidence
``tools/recipes-cli check-recipe-api`` already checks against the launch. The other direction is not
implied: a checkpoint may reason or call tools while a recipe leaves the parser off.

The facts are Model display facts (display/models) and API documents
(api/recipes). The named slugs, or the whole library, are checked: pull requests
and the nightly run (``tools/recipes-cli nightly-checks``) judge every Model, so a change that
breaks an untouched one fails where it is made. There is no count and no list of
exempt Models.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import get_args

from recipe_tooling.paths import REPO_ROOT
from recipe_tooling.qualification.api_checks import (
    INPUT_MODALITY_CAPABILITIES,
    api_variants,
)
from recipe_tooling.qualification.documents import (
    has_recipe_api,
    model_display,
    recipe,
    recipe_api,
)
from vonk_forge_contracts import (
    CapabilityName,
    CapabilityRole,
    ChatApi,
    RecipeApi,
    RecipeDefinition,
)
from vonk_forge_contracts.api import ApiReasoningNone, ApiToolsNone, Endpoint

ROOT = REPO_ROOT


def is_generator(capabilities: set[str]) -> bool:
    """True when an output other than text is generated or edited.

    Such a Model lists its outputs among its modalities; a language Model that
    generates text or code still lists what it accepts. The role of each name
    is the contract's (``CapabilityName.role``).
    """

    return any(CapabilityName(c).role is CapabilityRole.GENERATOR for c in capabilities)


def disagreements(capabilities: Iterable[str], modalities: Iterable[str]) -> list[str]:
    """One message per capability and modality that do not hold together.

    A Model is checked when it is not a generator and either declares an
    understanding capability or takes text together with another modality (a
    stand-alone encoder, classifier or VAE that lists only its own modality
    declares no understanding and is not a language Model). A Model that generates
    text takes text.
    """

    capabilities = set(capabilities)
    modalities = set(modalities)
    declares = any(
        CapabilityName(c).role is CapabilityRole.UNDERSTANDING for c in capabilities
    )
    if is_generator(capabilities):
        return []
    found = []
    if CapabilityName.TEXT_GENERATION in capabilities and "text" not in modalities:
        found.append(
            f"capability {str(CapabilityName.TEXT_GENERATION)!r} needs modality 'text'"
        )
    if not (declares or {"text"} < modalities):
        return found
    return found + [
        f"capability {str(capability)!r} and modality {modality!r} must come together"
        for modality, capability in INPUT_MODALITY_CAPABILITIES.items()
        if (capability in capabilities) != (modality in modalities)
    ]


# The one Endpoint of the contract that is not a chat API (text in, text out).
COMPLETIONS_ONLY = {
    next(
        e for e in get_args(Endpoint) if e.endswith("/completions") and "chat" not in e
    )
}


def route_capabilities(document: RecipeDefinition, api: RecipeApi) -> set[str]:
    """The capabilities a recipe's routes, in any option variant, say it serves."""

    found: set[str] = set()
    for _, _, block in api_variants(document, api):
        if not isinstance(block, ChatApi):
            continue
        found.add(CapabilityName.TEXT_GENERATION)
        if set(block.endpoints) != COMPLETIONS_ONLY:
            found.add(CapabilityName.CHAT)
        if not isinstance(block.reasoning, ApiReasoningNone):
            found.add(CapabilityName.REASONING)
        if not isinstance(block.tools, ApiToolsNone):
            found.add(CapabilityName.TOOL_USE)
    return found


def served_requirements(root: Path) -> dict[str, dict[str, list[str]]]:
    """Per served Model slug, each capability its recipes' routes need, and by whom."""

    found: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    for path in sorted((root / "recipes").glob("*.json")):
        if not has_recipe_api(path.stem, root):
            continue
        document = recipe(path.stem, root)
        served = document.models[0].model.slug
        for capability in route_capabilities(document, recipe_api(path.stem, root)):
            found[served][capability].append(path.stem)
    return found


def missing(
    capabilities: Iterable[str], required: Mapping[str, list[str]]
) -> list[str]:
    """One message per capability a serving recipe needs that the Model lacks."""

    capabilities = set(capabilities)
    return [
        f"needs capability {str(capability)!r}: served by {', '.join(recipes)}"
        for capability, recipes in sorted(required.items())
        if capability not in capabilities
    ]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("slugs", nargs="*", help="Model slugs; default: library")
    args = parser.parse_args(argv)
    slugs = args.slugs or sorted(
        p.stem for p in (ROOT / "display" / "models").glob("*.json")
    )
    required = served_requirements(ROOT)
    failed = 0
    for slug in slugs:
        if not (ROOT / "display" / "models" / f"{slug}.json").is_file():
            continue
        document = model_display(slug, ROOT)
        for message in [
            *disagreements(document.capabilities, document.modalities),
            *missing(document.capabilities, required.get(slug, {})),
        ]:
            failed += 1
            print(f"{slug}: {message}")
    print(f"Checked {len(slugs)} Model(s); {failed} disagreement(s).")
    return 1 if failed else 0

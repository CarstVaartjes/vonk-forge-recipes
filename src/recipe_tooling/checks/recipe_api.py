"""Require and check the API facts of every recipe a change adds or edits.

An OpenAI-interface generation, decision, embedding or detection recipe needs ``api/recipes/<slug>.json``
(the ``recipe-api`` document: token limits, modalities, reasoning, tools,
endpoints). The document must agree with the recipe's runtime for its engine,
through every option choice (``check_recipe_api``), and with the Models the
recipe selects (``check_api_models``), its tags and the chat template in its
build context. An edited API document is checked together with its recipe.

Whether the route really serves tools or a reasoning parser is not re-derived
here: ``recipe_tooling.qualification.capabilities.serving_capabilities`` owns that fact (runtime
arguments, adapter launch scripts and kit flags) and is asked once per option
variant. The context-argument table is the one in ``recipe_tooling.qualification.api_checks``,
shared with the memory estimator.

The named slugs, or the whole library, are checked: pull requests and the nightly
run (``tools/recipes-cli nightly-checks``) judge every recipe, so a change that breaks an
untouched one (a Model display edit, say) fails where it is made. There is no count
and no allowlist of recipes that lack a document.
"""

from __future__ import annotations

import argparse
import os
import re
from pathlib import Path

from recipe_tooling.adapter_sources import materialize_or_exit
from recipe_tooling.paths import REPO_ROOT
from recipe_tooling.qualification.api_checks import (
    KIND_MODES,
    RecipeApiError,
    accepted_modalities,
    api_variants,
    check_api_models,
    check_recipe_api,
    join_problems,
)
from recipe_tooling.qualification.capabilities import (
    INPUT_TAGS,
    serving_capabilities,
    tags,
)
from recipe_tooling.qualification.documents import (
    has_recipe_api,
    model_display,
    recipe,
    recipe_api,
    recipe_display,
)
from vonk_forge_contracts import (
    ChatApi,
    ImageGenerationApi,
    RecipeApi,
    RecipeDefinition,
    RecipeDisplay,
    VideoGenerationApi,
)
from vonk_forge_contracts.api import (
    ApiReasoningEffortLevels,
    ApiReasoningNone,
    ApiToolsNone,
)

ROOT = REPO_ROOT

SERVING_KINDS = frozenset(KIND_MODES) - {"job"}
# A template that compares the requested effort with a list; one that writes any
# text into the prompt has no closed set of levels.
_CLOSED_EFFORT = re.compile(r"effort\w*\s+(?:not\s+)?in\s*[\[(]")


def parser_problems(
    root: Path, slug: str, document: RecipeDefinition, api: RecipeApi
) -> list[str]:
    """Tools and reasoning the API states against what the launch really enables."""

    display = recipe_display(slug, root)
    found: dict[str, list[str]] = {}
    count = 0
    for label, effective, block in api_variants(document, api):
        count += 1
        if not isinstance(block, ChatApi):
            continue
        # The variant's own arguments; its options are already merged in.
        launch = effective.model_dump(mode="json") | {"options": []}
        caps = serving_capabilities(launch, slug, {}, display, root)
        if not isinstance(block.tools, ApiToolsNone) and not caps.tools:
            found.setdefault(
                f"tools need a tool-call parser the launch enables ({caps.flags_from})",
                [],
            ).append(label)
        if not isinstance(block.reasoning, ApiReasoningNone) and not (
            caps.reasoning_parser
        ):
            found.setdefault(
                f"reasoning needs a reasoning parser the launch enables ({caps.flags_from})",
                [],
            ).append(label)
    return [join_problems(found, count)] if found else []


def tag_problems(
    document: RecipeDefinition, api: RecipeApi, shown: RecipeDisplay
) -> list[str]:
    """Tags naming an input that no option choice of the recipe accepts."""

    blocks = [b for _, _, b in api_variants(document, api)]
    if all(isinstance(b, VideoGenerationApi | ImageGenerationApi) for b in blocks):
        return []
    accepted = [accepted_modalities(b) for b in blocks]
    return [
        f"tag {tag!r} names {modality} input, which no option choice accepts"
        for modality, names in INPUT_TAGS.items()
        if not any(getattr(inputs, modality) for inputs in accepted)
        for tag in sorted(tags(shown) & names)
    ]


def effort_problems(
    root: Path, document: RecipeDefinition, api: RecipeApi
) -> list[str]:
    """Effort levels the chat template in the recipe's build context never names.

    TensorFold translates the level a request sends to one its template knows, so
    its templates do not bound the levels.
    """

    if document.runtime.engine == "tensorfold":
        return []
    context = root / str(document.execution.build.context.path)
    templates = [
        text
        for path in sorted(context.rglob("*.jinja"))
        if _CLOSED_EFFORT.search(text := path.read_text(encoding="utf-8"))
    ]
    if not templates:
        return []
    named = {
        word for text in templates for word in re.findall(r"['\"](\w+)['\"]", text)
    }
    unknown = {
        level
        for _, _, block in api_variants(document, api)
        if isinstance(block, ChatApi)
        and isinstance(
            effort := getattr(block.reasoning, "effort", None), ApiReasoningEffortLevels
        )
        for level in effort.levels
        if level not in named
    }
    return [
        f"effort level {level!r} is not in the chat template"
        for level in sorted(unknown)
    ]


def problems(root: Path, slugs: list[str]) -> list[str]:
    """One message per recipe slug whose API facts are missing or wrong."""

    found: list[str] = []
    for slug in slugs:
        try:
            document = recipe(slug, root)
        except FileNotFoundError:
            if has_recipe_api(slug, root):
                found.append(f"{slug}: api document has no recipe")
            continue
        serves = (
            document.interfaces[0].adapter == "openai"
            and document.settings.kind in SERVING_KINDS
        )
        allows_api = serves or document.settings.kind == "job"
        if not has_recipe_api(slug, root):
            if serves:
                found.append(f"{slug}: needs api/recipes/{slug}.json")
            continue
        if not allows_api:
            found.append(
                f"{slug}: api documents are for OpenAI-interface or job recipes"
            )
            continue
        try:
            api = recipe_api(slug, root)
        except ValueError as error:
            found.append(f"{slug}: {error}")
            continue
        # Only endpoint Models: a component (drafter, encoder) serves no input.
        shown = recipe_display(slug, root)
        models = [
            model_display(s.model.slug, root)
            for s in document.models
            if shown.is_endpoint(s.id)
        ]
        messages: list[str] = []
        try:
            check_recipe_api(document, api)
        except RecipeApiError as error:
            messages.append(str(error))
        try:
            check_api_models(document, api, models)
        except RecipeApiError as error:
            messages.append(str(error))
        try:
            messages += parser_problems(root, slug, document, api)
            messages += tag_problems(document, api, shown)
            messages += effort_problems(root, document, api)
        except ValueError as error:  # an engine serving_capabilities has no rule for
            messages.append(str(error))
        found += [f"{slug}: {message}" for message in messages]
    return found


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("slugs", nargs="*", help="recipe slugs; default: catalog")
    args = parser.parse_args(argv)
    materialize_or_exit(ROOT)  # the launch flags are read from the adapter files
    slugs = args.slugs or sorted(p.stem for p in (ROOT / "recipes").glob("*.json"))
    found = problems(ROOT, slugs)
    for item in found:
        print(f"::error::{item}" if "GITHUB_ACTIONS" in os.environ else item)
    print(f"Checked {len(slugs)} recipe(s); {len(found)} with API problems.")
    return 1 if found else 0

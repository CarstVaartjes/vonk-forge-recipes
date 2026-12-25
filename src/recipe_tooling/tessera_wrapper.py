"""The shared ``tessera-serve`` wrapper a KindlingAI v2 recipe ships, and its move at Tessera 0.8.21.

From 0.8.21 ``tesserax ... recipe`` prints a selection as a one-variant ``model.json``, which only
``JSON_WRAPPER`` reads; the ``TOML_WRAPPERS`` read the ``recipe.toml`` older releases print. ``moved``
makes the two edits an adapter needs when its recipes cross that release: the wrapper's declaration
in ``adapter-sources.json``, and in its one Dockerfile a step that runs it with ``--check`` for every
declared selection. The edits depend on the context alone, so every recipe that shares it gets the same.
"""

from __future__ import annotations

import re
from pathlib import Path

from recipe_tooling import kindling_v2
from recipe_tooling.adapter_mirror import without
from recipe_tooling.adapter_sources import SHARED, AdapterSources
from recipe_tooling.build_context import adapter_dockerfiles
from recipe_tooling.kit_pins.consumers import FROM_LINE
from recipe_tooling.vendored_kit_recipe import INSTALL_ROOT, installed_paths
from recipe_tooling.vendored_manifest import VendoredManifest
from recipe_tooling.vendored_upstream import MANIFEST

WRAPPER = "tessera-serve"
TOML_WRAPPER = f"{SHARED}23f0641a-{WRAPPER}"
#: The same wrapper, whose render also names the Spark's architecture (``--arch sm_121``).
TOML_ARCH_WRAPPER = f"{SHARED}b4f8728a-{WRAPPER}"
TOML_WRAPPERS = (TOML_WRAPPER, TOML_ARCH_WRAPPER)
JSON_WRAPPER = f"{SHARED}ef2273c2-{WRAPPER}"

STEP = """
# The wrapper renders each selection the recipe launches with this image's tesserax and reads it back, as a start does (no
# GPU: the cpu backend only answers the hardware probe). An engine that does not render a selection, or not in the form
# the wrapper reads, fails this build; the serve flags are not tried.
RUN export HOME=/tmp/check XDG_CACHE_HOME=/tmp/check TESSERA_BACKEND=cpu \\
{checks}    && rm -rf /tmp/check
"""
_BUILDS = re.compile(r"^(?:RUN|COPY|ADD)\s(?:[^\n]*\\\n)*[^\n]*\n", re.MULTILINE)
#: After the last build instruction: comments, then an instruction that only configures the image.
_CONFIGURES = re.compile(
    r"(?:[ \t]*(?:#[^\n]*)?\n)*(?:ENV|WORKDIR|USER|ENTRYPOINT|CMD|LABEL|EXPOSE)\s"
)


class WrapperError(ValueError):
    """The adapter cannot be edited safely; the message says what a person must look at."""


def prints_json(release: str) -> bool:
    """Whether this Tessera release prints a rendered selection as a ``model.json``."""
    return tuple(map(int, release.split("."))) >= (0, 8, 21)


def ships_toml_wrapper(sources: AdapterSources, context: str) -> bool:
    """Whether the build context holds a wrapper that only reads a ``recipe.toml`` render."""
    return any(
        f"{context}/{WRAPPER}" in sources.shared.get(w, ()) for w in TOML_WRAPPERS
    )


def moved(
    root: Path, context: str, dockerfile: str, sources: AdapterSources, text: str
) -> tuple[AdapterSources, str]:
    """``sources`` and the Dockerfile's ``text`` with ``context`` on ``JSON_WRAPPER``."""
    directory, path = root / context, root / dockerfile
    if (count := len(adapter_dockerfiles(directory))) != 1:
        raise WrapperError(f"the adapter has {count} Dockerfiles, not one")
    text = _with_step(directory, path, text)
    for old in TOML_WRAPPERS:  # the header comment names the wrapper it ships
        text = text.replace(old, JSON_WRAPPER)
    target = f"{context}/{WRAPPER}"
    kept = without(sources, [target])
    shared = {**kept.shared, JSON_WRAPPER: (*kept.shared.get(JSON_WRAPPER, ()), target)}
    return kept.model_copy(update={"shared": shared}), text


def _installed_as(directory: Path, dockerfile: Path, model: str) -> str:
    """The ``--recipe`` name under which the Dockerfile installs the model's definition."""
    definition = directory / kindling_v2.files(model)[0]
    for path in sorted(installed_paths(directory, dockerfile, definition)):
        if path.parent.parent == INSTALL_ROOT and path.name == kindling_v2.MODEL:
            return path.parent.name
    raise WrapperError(f"the Dockerfile does not install the declared {model}")


def _with_step(directory: Path, dockerfile: Path, text: str) -> str:
    """``text`` with the check step after its last build instruction."""
    wrappers = installed_paths(directory, dockerfile, directory / WRAPPER)
    if len(wrappers) != 1 or (wrapper := min(wrappers)).name != WRAPPER:
        raise WrapperError(
            f"the Dockerfile does not COPY {WRAPPER} to one path of that name"
        )
    if len(FROM_LINE.findall(text)) != 1:
        raise WrapperError("the Dockerfile has more than one build stage")
    end = max((m.end() for m in _BUILDS.finditer(text)), default=0)
    if not _CONFIGURES.match(text, end):
        raise WrapperError(
            "the Dockerfile does not end in image settings after its last build instruction"
        )
    manifest = VendoredManifest.model_validate_json((directory / MANIFEST).read_bytes())
    if not manifest.successor:
        raise WrapperError("the adapter declares no selection to check")
    checks = ""
    for selection in manifest.successor:
        name = _installed_as(directory, dockerfile, selection.model)
        ranks = f"VONK_WORLD_SIZE={selection.nodes} " if selection.nodes > 1 else ""
        rungs = ",".join(f"{k}={v or 'none'}" for k, v in selection.components.items())
        checks += (
            f"    && {ranks}{wrapper} --recipe {name} --variant {selection.variant}"
            f"{f' --components {rungs}' if rungs else ''} --check \\\n"
        )
    return text[:end] + STEP.format(checks=checks) + text[end:]

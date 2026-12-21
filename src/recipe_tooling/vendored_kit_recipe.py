"""The Models a vendored creator recipe pins (KindlingAI tessera kits).

A tessera recipe that runs a KindlingAI v2 model definition (``kindling_v2``) names the
installed model directory (the ``recipe`` argument), its ``variant`` and its
``components`` (``name=rung`` pairs, comma-separated, every component of the variant,
``none`` for one not used); the adapter vendors the definition
byte-identical, and the selection's weights are the pins. Otherwise:

A tessera recipe names a kit recipe (the ``recipe`` runtime argument); its adapter context
vendors that ``recipe.toml`` byte-identical and the Dockerfile installs it where tesserax
reads it. The kit's ``[weights] hf``, ``[weights.extra]`` and a passed profile's
``[profile.<name>.weights]`` (its ``extra`` table adds to the base's) are the Models the recipe mounts, one ``/models/<target>`` each.
The refresher and the recipe tests both read the pins here.
"""

from __future__ import annotations

import json
import tomllib
from collections.abc import Mapping
from pathlib import Path, PurePosixPath
from typing import Any

from recipe_tooling import kindling_v2
from recipe_tooling.vendored_manifest import ManifestSuccessor, VendoredManifest
from vonk_forge_contracts import RecipeDefinition

INSTALL_ROOT = PurePosixPath("/opt/vonk/tessera/examples/recipes")
MAIN_TARGET = kindling_v2.MAIN_TARGET


def installed_paths(context: Path, dockerfile: Path, file: Path) -> set[PurePosixPath]:
    """Where the Dockerfile's COPY lines put ``file`` (a path in ``context``) in the image."""
    relative = PurePosixPath(file.relative_to(context).as_posix())
    paths = set()
    for line in dockerfile.read_text().splitlines():
        words = [w for w in line.split() if not w.startswith("--")]
        if len(words) != 3 or words[0] != "COPY":
            continue
        source, target = PurePosixPath(words[1]), PurePosixPath(words[2])
        if relative == source:
            paths.add(target)
        elif source in relative.parents:
            paths.add(target / relative.relative_to(source))
    return paths


def recipe_argument(document: RecipeDefinition, name: str) -> object | None:
    """The fixed value of the runtime argument ``name`` (None: absent, or set by a setting)."""
    return next((a.value for a in document.runtime.arguments if a.name == name), None)


def kit_recipe_files(
    root: Path, document: RecipeDefinition, name: str = "recipe.toml"
) -> list[Path]:
    """The vendored files ``name`` the Dockerfile installs as the kit recipe ``document`` names."""
    build = document.execution.build
    context, dockerfile = root / build.context.path, root / build.dockerfile
    wanted = INSTALL_ROOT / str(recipe_argument(document, "recipe")) / name
    return [
        path
        for path in sorted(context.rglob(name))
        if wanted in installed_paths(context, dockerfile, path)
    ]


def components_argument(value: object | None) -> dict[str, str]:
    """The ``components`` argument's ``name=rung`` pairs (rung ``none``: not used)."""
    if not value:
        return {}
    return dict(pair.split("=", 1) for pair in str(value).split(","))


def successors(root: Path, document: RecipeDefinition) -> list[ManifestSuccessor]:
    """The v2 selections the recipe's adapter declares (``successor``; empty: none)."""
    manifest = root / document.execution.build.context.path / "vendored-upstream.json"
    if not manifest.is_file():
        return []
    return VendoredManifest.model_validate_json(manifest.read_text()).successor


def definition(root: Path, document: RecipeDefinition, model: str) -> dict[str, Any]:
    """The adapter's vendored v2 model definition of ``model``."""
    context = root / document.execution.build.context.path
    return json.loads((context / kindling_v2.files(model)[0]).read_text())


def selection(
    root: Path,
    document: RecipeDefinition,
    arguments: Mapping[str, object] | None = None,
) -> ManifestSuccessor | None:
    """The adapter's v2 selection (``successor``) the recipe launches (None: not one).

    The model is the definition the Dockerfile installs as the ``recipe`` argument; the
    variant and rungs are the ``variant`` and ``components`` arguments, the recipe's own
    or ``arguments`` (a launch with an option choice's arguments merged in).
    """
    context = root / document.execution.build.context.path
    selections = successors(root, document)
    if recipe_argument(document, "recipe") is None:
        return None
    files = kit_recipe_files(root, document, kindling_v2.MODEL)
    if not selections or len(files) != 1:
        return None
    model = files[0].parent.relative_to(context).as_posix()
    if arguments is None:
        arguments = {a.name: a.value for a in document.runtime.arguments}
    variant = arguments.get("variant")
    rungs = components_argument(arguments.get("components"))
    return next(
        (
            s
            for s in selections
            if s.model == model
            and s.variant == variant
            and {k: v or "none" for k, v in s.components.items()} == rungs
        ),
        None,
    )


def selection_recipe(root: Path, document: RecipeDefinition) -> dict[str, Any] | None:
    """The flat recipe of the recipe's vendored v2 selection (None: not one)."""
    chosen = selection(root, document)
    if chosen is None:
        return None
    context = root / document.execution.build.context.path
    model, overlays = (context / name for name in kindling_v2.files(chosen.model))
    return kindling_v2.flat_recipe(
        json.loads(model.read_text()),
        json.loads(overlays.read_text()) if overlays.is_file() else None,
        chosen,
    )


def pinned_weights(root: Path, document: RecipeDefinition) -> dict[str, str] | None:
    """Mount target -> ``repo@revision`` the vendored kit recipe pins (None: no vendored kit)."""
    flat = selection_recipe(root, document)
    if flat is not None:
        return kindling_v2.weights(flat)
    if recipe_argument(document, "recipe") is None:
        return None
    files = kit_recipe_files(root, document)
    if len(files) != 1:
        return None
    return weights_pinned(files[0].read_text(), recipe_argument(document, "profile"))


def weights_pinned(text: str, profile: object | None) -> dict[str, str]:
    """Mount target -> ``repo@revision`` of a kit recipe.toml's weights under ``profile``."""
    pinned = tomllib.loads(text)
    weights = dict(pinned["weights"])
    extras = dict(weights.get("extra", {}))
    if profile is not None:
        own = pinned["profile"][profile].get("weights", {})
        # The profile's own extra table adds to the base's and replaces a name it repeats.
        extras |= own.get("extra", {})
        weights |= own
    found = {MAIN_TARGET: weights["hf"]}
    for extra, spec in extras.items():
        found[f"/models/{extra}"] = spec
    return found

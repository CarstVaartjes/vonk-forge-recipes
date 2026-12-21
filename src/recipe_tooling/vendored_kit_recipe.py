"""The Models a vendored creator ``recipe.toml`` pins (KindlingAI tessera kits).

A tessera recipe names a kit recipe (the ``recipe`` runtime argument); its adapter context
vendors that ``recipe.toml`` byte-identical and the Dockerfile installs it where tesserax
reads it. The kit's ``[weights] hf``, ``[weights.extra]`` and a passed profile's
``[profile.<name>.weights]`` (its ``extra`` table adds to the base's) are the Models the recipe mounts, one ``/models/<target>`` each.
The refresher and the recipe tests both read the pins here.
"""

from __future__ import annotations

import tomllib
from pathlib import Path, PurePosixPath

from vonk_forge_contracts import RecipeDefinition

INSTALL_ROOT = PurePosixPath("/opt/vonk/tessera/examples/recipes")
MAIN_TARGET = "/models/target"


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


def kit_recipe_files(root: Path, document: RecipeDefinition) -> list[Path]:
    """The vendored recipe.toml files the Dockerfile installs as the kit recipe ``document`` names."""
    build = document.execution.build
    context, dockerfile = root / build.context.path, root / build.dockerfile
    wanted = INSTALL_ROOT / str(recipe_argument(document, "recipe")) / "recipe.toml"
    return [
        path
        for path in sorted(context.rglob("recipe.toml"))
        if wanted in installed_paths(context, dockerfile, path)
    ]


def pinned_weights(root: Path, document: RecipeDefinition) -> dict[str, str] | None:
    """Mount target -> ``repo@revision`` the vendored kit recipe pins (None: no vendored kit)."""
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

"""The Models a vendored creator ``recipe.toml`` pins (KindlingAI tessera kits).

A tessera recipe names a kit recipe (the ``recipe`` runtime argument); its adapter context
vendors that ``recipe.toml`` byte-identical and the Dockerfile installs it where tesserax
reads it. The kit's ``[weights] hf``, ``[weights.extra]`` and a passed profile's
``[profile.<name>.weights]`` are the Models the recipe mounts, one ``/models/<target>`` each.
The refresher and the recipe tests both read the pins here.
"""

from __future__ import annotations

import tomllib
from pathlib import Path, PurePosixPath

INSTALL_ROOT = PurePosixPath("/opt/vonk/tessera/examples/recipes")
MAIN_TARGET = "/models/target"


def installed_paths(context: Path, file: Path) -> set[PurePosixPath]:
    """Where the context's Dockerfile COPY lines put ``file`` in the image."""
    relative = PurePosixPath(file.relative_to(context).as_posix())
    paths = set()
    for line in (context / "Dockerfile").read_text().splitlines():
        words = [w for w in line.split() if not w.startswith("--")]
        if len(words) != 3 or words[0] != "COPY":
            continue
        source, target = PurePosixPath(words[1]), PurePosixPath(words[2])
        if relative == source:
            paths.add(target)
        elif source in relative.parents:
            paths.add(target / relative.relative_to(source))
    return paths


def kit_recipe_files(context: Path, name: str) -> list[Path]:
    """The vendored recipe.toml files the Dockerfile installs as kit recipe ``name``."""
    wanted = INSTALL_ROOT / name / "recipe.toml"
    return [
        path
        for path in sorted(context.rglob("recipe.toml"))
        if wanted in installed_paths(context, path)
    ]


def pinned_weights(
    context: Path, name: str, profile: str | None
) -> dict[str, str] | None:
    """Mount target -> ``repo@revision`` the kit recipe ``name`` pins (None: no such vendored kit)."""
    files = kit_recipe_files(context, name)
    if len(files) != 1:
        return None
    pinned = tomllib.loads(files[0].read_text())
    weights = dict(pinned["weights"])
    if profile is not None:
        weights |= pinned["profile"][profile].get("weights", {})
    found = {MAIN_TARGET: weights["hf"]}
    for extra, spec in weights.get("extra", {}).items():
        found[f"/models/{extra}"] = spec
    return found

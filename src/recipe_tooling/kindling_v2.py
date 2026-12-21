"""What a recipe runs from a KindlingAI v2 model definition (``<model>/model.json``).

KindlingAI publishes one ``model.json`` per model (a base, variants, optional components
with a ladder of rungs) and an ``overlays.json`` (patches by backend and device
architecture, with ``scoped`` patches by variant, node count and fabric). tesserax
resolves both for the machine it starts on and picks the variant, the rungs and the KV
numbers from the memory it finds free. A recipe pins all of them: the selection (an
entry of ``successor`` in ``vendored-upstream.json``: the model, the variant, every
applicable component's rung, the node count) and the KV numbers (its runtime
arguments). What tesserax then launches is the flat recipe below, merged as tesserax's
resolver does: the base, the variant, each selected rung, then every overlay patch on
the DGX Spark path (backend ``cuda``, architecture ``sm_121``; fabric ``mesh`` on more
than one Spark, as the wrapper's ``--verbs`` makes it); a retired overlay node ends the
walk, as tesserax's resolver does since v0.8.15. An overlay's ``min_tesserax`` gate and a
scoped patch's ``components`` override (v0.8.15 on) are not applied here (the image's
engine version decides them); ``identity`` carries both, so a change to either on the
path is judged. ``tests/tools/test_kindling_v2_resolve_vectors.py`` runs this port against
the creator's own resolver vectors.

``identity`` is what a refresh and the kit-moved signal judge: a change elsewhere in
the two files (another variant, another machine, a size measurement, card text) leaves
it, and the recipe, unchanged.
"""

from __future__ import annotations

import copy
import json
from collections.abc import Callable
from typing import Any

from recipe_tooling.vendored_manifest import ManifestSuccessor

MODEL = "model.json"
OVERLAYS = "overlays.json"
BACKEND = "cuda"
ARCH = "sm_121"
MULTI_NODE_FABRIC = "mesh"
PATCH_KEYS = ("weights", "lower", "draft", "serve", "config")
MAIN_TARGET = "/models/target"


class DefinitionError(ValueError):
    """The model definition has no such selection; the message names what is missing."""


def files(model: str) -> tuple[str, str]:
    """The kit paths of a model's definition and its overlays."""
    return f"{model}/{MODEL}", f"{model}/{OVERLAYS}"


def identities(
    selections: list[ManifestSuccessor],
    read: Callable[[str], dict[str, Any] | None],
) -> dict[str, str]:
    """Each selected model -> the identity of every selection of it, together.

    ``read`` returns a kit file's document, ``None`` when the kit has no such file; a
    model without its definition has an identity of its own.
    """
    found: dict[str, str] = {}
    for name in sorted({s.model for s in selections}):
        model_path, overlays_path = files(name)
        model = read(model_path)
        found[name] = (
            json.dumps({"missing": model_path})
            if model is None
            else json.dumps(
                [
                    identity(model, read(overlays_path), s)
                    for s in selections
                    if s.model == name
                ]
            )
        )
    return found


def _merge(base: Any, patch: Any) -> Any:
    """JSON merge patch: objects merge by key, anything else replaces, null removes."""
    if not isinstance(patch, dict):
        return copy.deepcopy(patch)
    merged = copy.deepcopy(base) if isinstance(base, dict) else {}
    for key, value in patch.items():
        if value is None:
            merged.pop(key, None)
        elif isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def _apply(recipe: dict[str, Any], patch: dict[str, Any]) -> None:
    for key in PATCH_KEYS:
        if key not in patch:
            continue
        if patch[key] is None:
            recipe.pop(key, None)
            continue
        recipe[key] = _merge(recipe.get(key), patch[key])
        if not recipe[key]:
            del recipe[key]


def _glob(pattern: str, text: str) -> bool:
    """tesserax's case-insensitive ``*`` wildcard match."""
    pattern, text = pattern.lower(), text.lower()
    if "*" not in pattern:
        return pattern == text
    head, *middle, tail = pattern.split("*")
    if not (text.startswith(head) and text.endswith(tail)):
        return False
    at, end = len(head), len(text) - len(tail)
    for part in middle:
        found = text.find(part, at, end)
        if found < 0:
            return False
        at = found + len(part)
    return at <= end


def _names(spec: Any, value: Any) -> bool:
    return spec is None or (value in spec if isinstance(spec, list) else spec == value)


def _overlay_path(overlays: dict[str, Any] | None) -> list[dict[str, Any]]:
    """The overlay nodes from the backend down the most specific matching architecture.

    A retired node ends the walk: neither it nor anything below it applies.
    """
    nodes: list[dict[str, Any]] = []
    current = (overlays or {}).get("overlays", {}).get(BACKEND)
    while isinstance(current, dict):
        if current.get("status") == "retired":
            break
        nodes.append(current)
        children = current.get("overlays") or {}
        matched = sorted(
            (key for key in children if _glob(key, ARCH)),
            key=lambda key: (-len(key.replace("*", "")), key),
        )
        current = children[matched[0]] if matched else None
    return nodes


def _scope_matches(scope: dict[str, Any], successor: ManifestSuccessor) -> bool:
    fabric = MULTI_NODE_FABRIC if successor.nodes > 1 else None
    return (
        _names(scope.get("variant"), successor.variant)
        and _names(scope.get("nodes"), successor.nodes)
        and (
            "fabric" not in scope
            or (fabric is not None and _names(scope["fabric"], fabric))
        )
    )


def _variant(model: dict[str, Any], successor: ManifestSuccessor) -> dict[str, Any]:
    variant = next(
        (v for v in model.get("variants", []) if v.get("name") == successor.variant),
        None,
    )
    if variant is None:
        raise DefinitionError(f"{successor.model} has no variant '{successor.variant}'")
    return variant


def _components(
    model: dict[str, Any], successor: ManifestSuccessor
) -> list[tuple[dict[str, Any], dict[str, Any] | None]]:
    """Each component that applies to the variant, with the selected rung."""
    applicable = [
        c
        for c in model.get("components", [])
        if not c.get("for") or _names(c["for"].get("variant"), successor.variant)
    ]
    names = {c["name"] for c in applicable}
    if set(successor.components) != names:
        raise DefinitionError(
            f"{successor.model} variant '{successor.variant}' has the components "
            f"{sorted(names)}; the selection names {sorted(successor.components)}"
        )
    chosen: list[tuple[dict[str, Any], dict[str, Any] | None]] = []
    for component in applicable:
        rung_name = successor.components[component["name"]]
        if rung_name is None:
            if component.get("required"):
                raise DefinitionError(
                    f"{successor.model} component '{component['name']}' is required"
                )
            chosen.append((component, None))
            continue
        rung = next(
            (r for r in component.get("ladder", []) if r.get("name") == rung_name), None
        )
        if rung is None:
            raise DefinitionError(
                f"{successor.model} component '{component['name']}' has no rung "
                f"'{rung_name}'"
            )
        chosen.append((component, rung))
    return chosen


def _scoped(
    overlays: dict[str, Any] | None, successor: ManifestSuccessor
) -> list[tuple[dict[str, Any], list[dict[str, Any]]]]:
    """Each overlay node on the path with its scoped patches that match the selection."""
    return [
        (
            node,
            [
                s
                for s in node.get("scoped") or []
                if _scope_matches(s.get("for") or {}, successor)
            ],
        )
        for node in _overlay_path(overlays)
    ]


def flat_recipe(
    model: dict[str, Any], overlays: dict[str, Any] | None, successor: ManifestSuccessor
) -> dict[str, Any]:
    """The recipe tesserax builds for the selection, before its KV numbers."""
    recipe: dict[str, Any] = {"name": model["model"]["id"]}
    _apply(recipe, model.get("base") or {})
    _apply(recipe, _variant(model, successor))
    for _, rung in _components(model, successor):
        if rung is not None:
            _apply(recipe, rung)
    for node, scoped in _scoped(overlays, successor):
        if any(key in node for key in PATCH_KEYS):
            _apply(recipe, node)
        for patch in scoped:
            if any(key in patch for key in PATCH_KEYS):
                _apply(recipe, patch)
    return recipe


def identity(
    model: dict[str, Any], overlays: dict[str, Any] | None, successor: ManifestSuccessor
) -> str:
    """What decides whether the selection still launches the same way on a Spark.

    The flat recipe (without its ``served_model_name``: the recipe serves its own alias;
    a retired overlay node already ends its overlay path), whether the variant is retired
    or excludes the Spark (``requires``), the version gates on the path, the scoped
    component overrides that match the selection, and whether a measured size exists for
    the node count (tesserax refuses to extrapolate a multi-node size). A definition that
    no longer has the selection has an identity of its own, so the change is judged.
    """
    try:
        variant = _variant(model, successor)
        recipe = flat_recipe(model, overlays, successor)
    except DefinitionError as error:
        return json.dumps({"missing": str(error)})
    (recipe.get("serve") or {}).pop("served_model_name", None)
    requires = variant.get("requires") or {}
    scoped = _scoped(overlays, successor)
    sized = successor.nodes == 1 or any(
        "nodes" in (s.get("for") or {}) and (s.get("size") or {}).get("device_bytes")
        for _, patches in scoped
        for s in patches
    )
    return json.dumps(
        {
            "recipe": recipe,
            "retired": variant.get("status") == "retired",
            "excluded": requires.get("backend", BACKEND) != BACKEND
            or not _glob(str(requires.get("arch", ARCH)), ARCH),
            "gates": [
                (model.get("base") or {}).get("min_tesserax"),
                variant.get("min_tesserax"),
                *(node.get("min_tesserax") for node, _ in scoped),
            ],
            "component_overrides": [
                s["components"]
                for _, patches in scoped
                for s in patches
                if "components" in s
            ],
            "sized": sized,
        },
        sort_keys=True,
    )


def weights(recipe: dict[str, Any]) -> dict[str, str]:
    """Mount target -> ``repo@revision`` of a flat recipe: the main weights at
    ``/models/target``, each extra at ``/models/<name>`` (where the wrapper stages it)."""
    table = recipe.get("weights") or {}
    found = {MAIN_TARGET: str(table["hf"])} if "hf" in table else {}
    for name, spec in (table.get("extra") or {}).items():
        found[f"/models/{name}"] = str(spec)
    return found


def pins_text(
    model: dict[str, Any],
    overlays: dict[str, Any] | None,
    selections: list[ManifestSuccessor],
) -> str:
    """The weights of the selections, one ``name = "repo@revision"`` line each (``hf``
    for the main weights): the text a kit declaration's pattern reads
    (``tools/recipes-cli kit-pins``). Selections that launch other weights under one
    name declare two values, which a declaration refuses."""
    lines: set[str] = set()
    for selection in selections:
        for target, spec in weights(flat_recipe(model, overlays, selection)).items():
            name = "hf" if target == MAIN_TARGET else target.removeprefix("/models/")
            lines.add(f'{name} = "{spec}"')
    return "\n".join(sorted(lines)) + "\n"

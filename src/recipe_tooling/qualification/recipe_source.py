"""The authored Recipe and its one expansion to the published document.

A Recipe selects the files of each Model it mounts. An authored selection either
lists them (``files``) or names a rule (``file_selection``) that selects every file
of its Model, in the Model's order, all mounted and given roles the same way::

    "file_selection": {"include": "*", "id_prefix": "primary-",
                       "mount": {"target": "/models"}, "roles": ["entrypoint"]}

A rule is authoring shorthand only. ``expand_recipe`` turns it into the explicit
``files`` list against ``models/<slug>.json``; that expanded document is the published
Recipe (``RecipeDefinition``): its digest is the content identity, the catalog index
and packages carry it, and every reader of ``recipes/<slug>.json`` gets it through
``read_recipe_document``. Each expanded file's ``id`` is ``id_prefix`` + its Model
file id, cut to the contract's 64 characters, as ``kit_pins.write.selection_id``
spells a selected file.
"""

from __future__ import annotations

import copy
import json
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictStr

from vonk_forge_contracts.recipe import RecipeMount

MAX_SELECTION_ID = 64  # the contract bounds a selected file's id


class FileSelection(BaseModel):
    """An authored rule: every file of the Model, mounted and given roles alike."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    include: Literal["*"]
    id_prefix: StrictStr = Field(max_length=63, pattern=r"^([a-z][a-z0-9_-]*)?$")
    mount: RecipeMount
    roles: list[StrictStr] = Field(min_length=1, max_length=32)


# A Model document by slug; None when the library holds no such Model.
ModelLookup = Callable[[str], Mapping[str, Any] | None]


def selected_id(prefix: str, file_id: str) -> str:
    """A selected file's id: its Model file id behind ``prefix``, cut to the bound."""

    return (prefix + file_id)[:MAX_SELECTION_ID]


def id_prefix_of(selected: Mapping[str, Any]) -> str | None:
    """The prefix a selected file's ``id`` puts before (a cut of) its ``file_id``."""

    file_id, spelled = str(selected["file_id"]), str(selected["id"])
    for length in range(len(file_id), 0, -1):
        if spelled.endswith(file_id[:length]):
            return spelled[: len(spelled) - length]
    return None


def expanded_files(
    rule: Mapping[str, Any], model: Mapping[str, Any]
) -> list[dict[str, Any]]:
    """The explicit ``files`` list a ``file_selection`` rule selects from ``model``."""

    FileSelection.model_validate(rule)
    prefix = str(rule["id_prefix"])
    files = [
        {
            "file_id": entry["id"],
            "id": selected_id(prefix, entry["id"]),
            "mount": copy.deepcopy(rule["mount"]),
            "roles": list(rule["roles"]),
        }
        for entry in model["files"]
    ]
    if len({entry["id"] for entry in files}) != len(files):
        raise ValueError(
            f"file_selection of Model {model['identity']['slug']}: selected file ids "
            "collide once cut to 64 characters; list the files instead"
        )
    return files


def expand_recipe(document: Mapping[str, Any], model_of: ModelLookup) -> dict[str, Any]:
    """The published Recipe: every ``file_selection`` replaced by its ``files``.

    ``model_of`` returns the Model document of a slug. A document without rules is
    returned as an equal copy, so expansion is idempotent.
    """

    expanded = copy.deepcopy(dict(document))
    for selection in expanded.get("models", []):
        rule = selection.pop("file_selection", None)
        if rule is None:
            continue
        if "files" in selection:
            raise ValueError(
                f"Model selection {selection.get('id')!r} has both files and "
                "file_selection; keep one"
            )
        slug = selection["model"]["slug"]
        model = model_of(slug)
        if model is None:
            raise ValueError(
                f"file_selection names a missing Model: models/{slug}.json"
            )
        selection["files"] = expanded_files(rule, model)
    return expanded


def models_in(models_dir: Path) -> ModelLookup:
    """A lookup of Model documents by slug in ``models_dir``."""

    def model_of(slug: str) -> Mapping[str, Any] | None:
        path = models_dir / f"{slug}.json"
        return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None

    return model_of


def models_by_slug(models_dir: Path) -> dict[str, dict[str, Any]]:
    """Every Model document in ``models_dir``, parsed once, by slug."""

    return {
        document["identity"]["slug"]: document
        for path in sorted(models_dir.glob("*.json"))
        for document in [json.loads(path.read_text(encoding="utf-8"))]
    }


def models_with_edits(
    models: Mapping[str, Mapping[str, Any]], edits: Mapping[str, bytes | None]
) -> ModelLookup:
    """Model documents by slug as pending ``edits`` (path -> bytes) leave ``models``."""

    def model_of(slug: str) -> Mapping[str, Any] | None:
        data = edits.get(f"models/{slug}.json")
        return json.loads(data) if data else models.get(slug)

    return model_of


def read_authored_document(path: Path) -> dict[str, Any]:
    """``recipes/<slug>.json`` as authored: rules left unexpanded."""

    return json.loads(path.read_text(encoding="utf-8"))


def read_recipe_document(
    path: Path, model_of: ModelLookup | None = None
) -> dict[str, Any]:
    """The published Recipe of ``recipes/<slug>.json``, rules expanded.

    Models come from ``model_of`` (a reader that holds them all passes its own), else
    from the ``models`` directory beside ``recipes``.
    """

    return expand_recipe(
        read_authored_document(path),
        model_of or models_in(path.parent.parent / "models"),
    )


def authored_recipe(
    document: Mapping[str, Any], model_of: ModelLookup
) -> dict[str, Any]:
    """The authored form of a published Recipe: each rule-shaped ``files`` list a rule.

    The inverse of ``expand_recipe``: a selection whose ``files`` a rule reproduces
    exactly (order and ids included) becomes that rule; every other list, and one
    whose Model the lookup lacks, stays. Writers
    pass the published document through this before writing ``recipes/<slug>.json``.
    """

    authored = copy.deepcopy(dict(document))
    for selection in authored.get("models", []):
        files = selection.get("files")
        if files is None:
            continue
        model = model_of(selection["model"]["slug"])
        rule = None if model is None else file_selection_of(files, model)
        if rule is not None:
            del selection["files"]
            selection["file_selection"] = rule
    return authored


def published_unchanged(path: Path, earlier_text: str) -> bool:
    """Whether ``recipes/<slug>.json`` publishes what its ``earlier_text`` published.

    An authoring-only edit (a list written as a rule) leaves the published Recipe, and
    so its identity, as it was. Both expand against today's Models: an earlier text that
    names another Model digest differs anyway.
    """

    try:
        earlier = expand_recipe(
            json.loads(earlier_text), models_in(path.parent.parent / "models")
        )
    except ValueError:
        return False
    return earlier == read_recipe_document(path)


def authored_text(path: Path) -> tuple[str, str]:
    """The text of ``recipes/<slug>.json`` and the text of its authored form.

    Refuses an authored form whose expansion differs from the published Recipe.
    """

    text = path.read_text(encoding="utf-8")
    model_of = models_in(path.parent.parent / "models")
    published = expand_recipe(json.loads(text), model_of)
    authored = authored_recipe(published, model_of)
    if expand_recipe(authored, model_of) != published:
        raise ValueError(f"{path.name}: the authored form changes the published Recipe")
    rendered = json.dumps(authored, ensure_ascii=False, indent=2, sort_keys=True)
    return text, rendered + "\n"


def file_selection_of(
    files: list[Mapping[str, Any]], model: Mapping[str, Any]
) -> dict[str, Any] | None:
    """The rule that expands to exactly ``files`` against ``model``, if one does."""

    if not files:
        return None
    first = files[0]
    if any(
        entry["mount"] != first["mount"] or entry["roles"] != first["roles"]
        for entry in files
    ):
        return None
    candidates = {id_prefix_of(entry) for entry in files} - {None}
    for prefix in sorted(prefix for prefix in candidates if prefix is not None):
        rule = {
            "include": "*",
            "id_prefix": prefix,
            "mount": copy.deepcopy(first["mount"]),
            "roles": list(first["roles"]),
        }
        try:
            if expanded_files(rule, model) == [dict(entry) for entry in files]:
                return rule
        except ValueError:
            continue
    return None

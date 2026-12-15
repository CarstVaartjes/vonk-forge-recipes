"""The future vector (G4): the real index, as a newer minor release could publish it.

``build_future_vector`` takes the built index and its generated schema and returns
a self-consistent index that a consumer must still read:

* an unknown word (``zz-future-word``) at every closed-word site outside an entry's
  execution document (an empty or absent list of words gets ``[word]``),
* an unknown field (``zz_future_field``) on every object the schema closes,
* one entry with a quick probe on its own content, when no library entry has one yet,
* the contract's synthetic example pairs (``recipe-<name>.json`` with
  ``recipe-api-<name>.json``, from the ``examples_dir`` the caller names) as extra
  entries, so a word no library recipe uses yet still has a site, and
* one extra recipe entry whose API ``mode`` is the unknown word (a reader keeps
  the entry and holds the block as a marker with no facts), and
* one extra recipe entry whose serving kind is an unknown executed discriminator
  (``zz.future-kind``), which a reader withholds and the rest of the index survives.

The sites are found by walking the schema over the real index, so a new site is
covered with no hand list. The word goes in at every such site and the contract
reader must keep it: ``build_future_vector`` raises when it does not, so a reader
regression fails the build. The vector is a reader test, not a
signed catalog: digests are recomputed so it stays self-consistent, and it keeps only
the entries that cover every schema shape (plus the Models they pin), because a full
copy with an unknown field on every object would pass the index size limit.
"""

from __future__ import annotations

import copy
import json
import re
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Final

from vonk_forge_contracts import (
    CURRENT_QUICK_PROBE_SUITE,
    QualificationBlame,
    QualificationCauseCode,
    QualificationOutcome,
    QuickProbeGap,
    QuickProbeLane,
    QuickProbeLaneResult,
    QuickProbeResult,
    document_sha256,
)
from vonk_forge_contracts.catalog_reader import (
    CatalogSection,
    FaultReason,
    SkippedEntry,
    UnrecognisedWordReport,
    read_catalog,
)
from vonk_forge_contracts.qualification_status import QUALIFICATION_SUMMARIES
from vonk_forge_contracts.quick_probe import (
    DecodeMeasure,
    PublishedQuickProbe,
    QuickProbeVariant,
)

WORD: Final = "zz-future-word"
FIELD: Final = "zz_future_field"
KIND: Final = "zz.future-kind"
SLUG: Final = "zz-future-recipe"
MODE_SLUG: Final = "zz-future-mode"
MODE_FIELD: Final = "api.api.mode"
MODE_CHOICE_FIELD: Final = "api.option_choices.api.mode"
_OPEN: Final = frozenset({WORD, KIND})
_DIGEST: Final = re.compile(r"[0-9a-f]{64}")
_ENTRY_SCHEMAS: Final = {
    "catalog_entities": "CatalogModelEntry",
    "recipes": "CatalogRecipeEntry",
}

type JsonPath = tuple[str | int, ...]


@dataclass(frozen=True, slots=True)
class FutureVector:
    """The vector and the word sites it fills."""

    document: dict[str, Any]
    sites: tuple[str, ...]
    withheld: str


class Schema:
    """The generated OpenAPI schema, walked over a document."""

    def __init__(
        self, document: Mapping[str, Any], *, open_words: bool = False
    ) -> None:
        self.schemas: Mapping[str, Any] = document["components"]["schemas"]
        self.open = _OPEN if open_words else frozenset()

    def fits(self, value: object, node: Mapping[str, Any]) -> bool:
        """Whether ``value`` has the shape ``node`` describes (unknown fields allowed)."""
        if "$ref" in node:
            return self.fits(value, self.schemas[node["$ref"].rsplit("/", 1)[-1]])
        for key in ("anyOf", "oneOf"):
            if key in node:
                return any(self.fits(value, alternative) for alternative in node[key])
        if "const" in node:
            return value == node["const"] or value in self.open
        if "enum" in node:
            return value in node["enum"] or (
                isinstance(value, str) and value in self.open
            )
        match node.get("type"):
            case None:
                return True
            case "null":
                return value is None
            case "string":
                return isinstance(value, str)
            case "boolean":
                return isinstance(value, bool)
            case "integer":
                return isinstance(value, int) and not isinstance(value, bool)
            case "number":
                return isinstance(value, int | float) and not isinstance(value, bool)
            case "array":
                items = node.get("items", {})
                return isinstance(value, list) and all(
                    self.fits(item, items) for item in value
                )
            case "object":
                if not isinstance(value, dict):
                    return False
                properties = node.get("properties", {})
                extra = node.get("additionalProperties")
                return set(node.get("required", ())) <= value.keys() and all(
                    self.fits(item, properties[key])
                    if key in properties
                    else self.fits(item, extra)
                    if isinstance(extra, dict)
                    else True
                    for key, item in value.items()
                )
            case _:
                return False

    def pick(
        self, value: object, node: Mapping[str, Any], where: JsonPath
    ) -> tuple[str | None, Mapping[str, Any]]:
        """The concrete schema ``value`` follows: through ``$ref`` and the union member."""
        name: str | None = None
        while True:
            if "$ref" in node:
                reference: str = node["$ref"].rsplit("/", 1)[-1]
                name = reference
                node = self.schemas[reference]
                continue
            alternatives = node.get("anyOf") or node.get("oneOf")
            if alternatives:
                match = next((a for a in alternatives if self.fits(value, a)), None)
                if match is None:
                    raise ValueError(
                        f"no schema alternative fits {'.'.join(map(str, where))}"
                    )
                node = match
                continue
            return name, node

    def holds_words(self, node: Mapping[str, Any]) -> bool:
        """Whether ``node`` is a list whose items are a closed set of words."""
        if "$ref" in node:
            return self.holds_words(self.schemas[node["$ref"].rsplit("/", 1)[-1]])
        alternatives = node.get("anyOf") or node.get("oneOf")
        if alternatives:
            return any(self.holds_words(alternative) for alternative in alternatives)
        return node.get("type") == "array" and self.is_enum(node.get("items", {}))

    def is_enum(self, node: Mapping[str, Any]) -> bool:
        if "$ref" in node:
            return self.is_enum(self.schemas[node["$ref"].rsplit("/", 1)[-1]])
        alternatives = node.get("anyOf") or node.get("oneOf")
        if alternatives:
            return any(self.is_enum(alternative) for alternative in alternatives)
        return "enum" in node

    def walk(
        self,
        value: object,
        node: Mapping[str, Any],
        path: JsonPath = (),
        trail: tuple[str, ...] = (),
    ) -> Iterator[tuple[str, JsonPath, Any, Mapping[str, Any], tuple[str, ...]]]:
        """Yield ``("object" | "word", path, value, schema node, trail)`` for a document.

        ``trail`` names the site by schema (property names and object schema names), so
        two union members that share a property name stay two sites.
        """
        name, concrete = self.pick(value, node, path)
        if isinstance(value, dict):
            here = (*trail, f"<{name}>") if name else trail
            yield "object", path, value, concrete, here
            properties = concrete.get("properties", {})
            extra = concrete.get("additionalProperties")
            for key, item in list(value.items()):
                if key in properties:
                    yield from self.walk(
                        item, properties[key], (*path, key), (*here, key)
                    )
                elif isinstance(extra, dict):
                    yield from self.walk(item, extra, (*path, key), (*here, "{}"))
            for key, node_of in properties.items():
                if value.get(key) in (None, []) and self.holds_words(node_of):
                    # A list of words that is empty or absent is still a site.
                    yield "word", (*path, key, 0), None, node_of, (*here, key, "[]")
        elif isinstance(value, list):
            for position, item in enumerate(value):
                yield from self.walk(
                    item, concrete.get("items", {}), (*path, position), (*trail, "[]")
                )
        elif isinstance(value, str) and "enum" in concrete:
            yield "word", path, value, concrete, trail


APPEND: Final = -1


def _at(root: Any, path: JsonPath) -> Any:
    for step in path:
        root = root[step]
    return root


def _insert_word(entry: dict[str, Any], target: JsonPath) -> None:
    """Put the unknown word at a site: appended to its list (``APPEND``), else replacing the value."""
    *parents, last = target
    if last == APPEND:
        *owners, key = parents
        container = _at(entry, tuple(owners))
        # An empty, null or absent list becomes [WORD]; a list gains one element.
        if isinstance(container, dict) and not isinstance(container.get(key), list):
            container[key] = [WORD]
        else:
            container[key].append(WORD)
    else:
        _at(entry, tuple(parents))[last] = WORD


def _target(path: JsonPath) -> JsonPath:
    """The insertion point of a word: a list element is addressed by its list."""
    return (*path[:-1], APPEND) if isinstance(path[-1], int) else path


def _entry_shape(
    schema: Schema, section: str, entry: dict[str, Any]
) -> tuple[set[str], dict[str, set[JsonPath]]]:
    """The shapes an entry exercises, and each word site's insertion points (outside ``document``)."""
    keys: set[str] = set()
    sites: dict[str, set[JsonPath]] = {}
    for kind, path, _value, _node, trail in schema.walk(
        entry, schema.schemas[_ENTRY_SCHEMAS[section]]
    ):
        if kind == "object":
            keys.add("/".join(trail))
        elif path[0] != "document":
            site = f"{section}/{'/'.join(trail)}"
            sites.setdefault(site, set()).add(_target(path))
            keys.add(site)
    return keys, sites


def _covering(shapes: Mapping[str, set[str]]) -> set[str]:
    """Entry names that together cover every shape, preferring the most new shapes."""
    remaining = dict(shapes)
    wanted = set().union(*remaining.values())
    chosen: set[str] = set()
    covered: set[str] = set()
    while covered != wanted:
        name = max(sorted(remaining), key=lambda item: len(remaining[item] - covered))
        chosen.add(name)
        covered |= remaining.pop(name)
    return chosen


def _digests(value: object) -> Iterator[str]:
    if isinstance(value, str):
        if _DIGEST.fullmatch(value):
            yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from _digests(item)
    elif isinstance(value, list):
        for item in value:
            yield from _digests(item)


def _select(schema: Schema, index: dict[str, Any]) -> dict[str, Any]:
    """The index cut to the entries covering every shape, plus the Models they pin."""
    entries = {
        f"{section}:{position}": entry
        for section in _ENTRY_SCHEMAS
        for position, entry in enumerate(index[section])
    }
    chosen = _covering(
        {
            name: _entry_shape(schema, name.split(":")[0], entry)[0]
            for name, entry in entries.items()
        }
    )
    models = {
        entry["content_sha256"]: name
        for name, entry in entries.items()
        if name.startswith("catalog_entities")
    }
    queue = sorted(chosen)
    while queue:
        for digest in _digests(entries[queue.pop()]["document"]):
            name = models.get(digest)
            if name is not None and name not in chosen:
                chosen.add(name)
                queue.append(name)
    selected = {
        key: copy.deepcopy(value)
        for key, value in index.items()
        if key not in _ENTRY_SCHEMAS
    }
    for section in _ENTRY_SCHEMAS:
        selected[section] = [
            copy.deepcopy(entry)
            for name, entry in entries.items()
            if name.startswith(f"{section}:") and name in chosen
        ]
    return selected


def _word_sites(
    schema: Schema, index: dict[str, Any]
) -> dict[str, list[tuple[str, int, JsonPath]]]:
    """Each word site's insertion points, over every entry."""
    occurrences: dict[str, list[tuple[str, int, JsonPath]]] = {}
    for section in _ENTRY_SCHEMAS:
        for position, entry in enumerate(index[section]):
            for site, targets in _entry_shape(schema, section, entry)[1].items():
                occurrences.setdefault(site, []).extend(
                    (section, position, target) for target in sorted(targets, key=str)
                )
    return dict(sorted(occurrences.items()))


def _rebind(index: dict[str, Any]) -> None:
    """Make every ``content_sha256`` the digest of its (changed) document again."""
    mapping: dict[str, str] = {}
    while True:
        moved = False
        for section in _ENTRY_SCHEMAS:
            for entry in index[section]:
                digest = document_sha256(entry["document"])
                if entry["content_sha256"] != digest:
                    mapping[entry["content_sha256"]] = digest
                    moved = True
        if not moved:
            return
        _replace_strings(index, mapping)


def _replace_strings(value: Any, mapping: Mapping[str, str]) -> None:
    items = value.items() if isinstance(value, dict) else enumerate(value)
    for key, item in list(items):
        if isinstance(item, str):
            if item in mapping:
                value[key] = mapping[item]
        elif isinstance(item, dict | list):
            _replace_strings(item, mapping)
    digests = value.get("model_digests") if isinstance(value, dict) else None
    if isinstance(digests, list):
        # An evidence identity keeps its Model digests sorted and unique.
        digests[:] = sorted(set(digests))


def _renamed(
    entry: dict[str, Any], slug: str, kind: str | None = None
) -> dict[str, Any]:
    """A copy of a recipe entry under another slug (and, if given, another serving kind)."""
    extra = copy.deepcopy(entry)
    document = extra["document"]
    document["identity"]["slug"] = slug
    if kind is not None:
        document["validation"]["serving"]["checks"][0]["kind"] = kind
    for block in ("display", "api"):
        if isinstance(extra.get(block), dict):
            extra[block]["identity"]["slug"] = slug
    digest = document_sha256(document)
    # Blocks bound to the old content (a quick probe) follow it, as _rebind does.
    _replace_strings(extra, {extra["content_sha256"]: digest})
    extra["package"]["recipe_content_sha256"] = digest
    extra["source_path"] = f"recipes/{slug}.json"
    extra["package"]["path"] = f"packages/{slug}.tar.gz"
    return extra


def _withhold(entry: dict[str, Any]) -> dict[str, Any]:
    """A copy of a recipe entry whose serving kind a reader cannot execute."""
    return _renamed(entry, SLUG, KIND)


def _before(stamp: str) -> str:
    moment = datetime.fromisoformat(stamp) - timedelta(days=1)
    return moment.isoformat().replace("+00:00", "Z")


def _failure_example(index: dict[str, Any]) -> list[dict[str, Any]]:
    """One entry showing a recipe failure, when no library entry does (the published view drops
    a failure older than the entry's last pass, and a failure carries the ``blame`` word site; it is a synthetic recipe failure dated before the copied pass)."""
    entries = [entry for entry in index["recipes"] if entry.get("qualification")]
    if any(entry["qualification"].get("last_failure") for entry in entries):
        return []
    base = next(entry for entry in entries if entry["qualification"].get("last_pass"))
    entry = _renamed(base, "failure-example")
    failure = copy.deepcopy(entry["qualification"]["last_pass"])
    failure.update(
        outcome=QualificationOutcome.FAILED.value,
        blame=QualificationBlame.RECIPE.value,
        cause_code=QualificationCauseCode.SERVING_ASSERTION.value,
        cause_summary=QUALIFICATION_SUMMARIES[
            QualificationCauseCode.SERVING_ASSERTION
        ].value,
        # Older than the copied pass, so the entry stays Working like derive_status.
        tested_at=_before(failure["tested_at"]),
    )
    entry["qualification"]["last_failure"] = failure
    return [entry]


def _quick_probe_example(index: dict[str, Any]) -> list[dict[str, Any]]:
    """One entry carrying a quick probe, when no library entry does yet: its lane, gap
    and suite words need a site (a measured lane and a gap, on the entry's own content)."""
    if any(entry.get("quick_probe") for entry in index["recipes"]):
        return []
    entry = _renamed(index["recipes"][0], "quick-probe-example")

    def probe(choice: str, lanes: tuple[QuickProbeLaneResult, ...]) -> QuickProbeResult:
        return QuickProbeResult(
            content_sha256=entry["content_sha256"],
            suite=CURRENT_QUICK_PROBE_SUITE,
            option_choices={"context": choice},
            measured_at=datetime(2026, 12, 10, tzinfo=UTC),
            cold_first_request_ms=3100.0,
            lanes=lanes,
        )

    decode = QuickProbeLaneResult(
        lane=QuickProbeLane.DECODE_CODE,
        measure=DecodeMeasure(
            output_tokens=512,
            ttft_ms=80.0,
            tokens_per_second=50.5,
            last_token_ms=10200.0,
            temperature=0.0,
        ),
    )
    gap = QuickProbeLaneResult(lane=QuickProbeLane.TOOL_CALL, gap=QuickProbeGap.BUDGET)
    entry["quick_probe"] = PublishedQuickProbe(
        standard=probe("default", (decode, gap)),
        variants=(
            QuickProbeVariant(
                non_default_choices={"context": "long"},
                probe=probe("long", (decode,)),
            ),
        ),
    ).model_dump(mode="json", exclude_none=True)
    return [entry]


def _with_examples(
    index: dict[str, Any], examples_dir: Path
) -> tuple[dict[str, Any], set[str]]:
    """The index plus one entry per synthetic example pair, and those entries' slugs.

    A word no library recipe uses yet still needs a site. Each example API
    document (``recipe-api-<name>.json``) rides on its own paired example recipe
    (``recipe-<name>.json``), so every entry is a consistent recipe plus API. The
    entry's other parts are a copy of a real one; the covering step keeps only
    the pairs that add a shape.
    """
    base = next(
        entry for entry in index["recipes"] if isinstance(entry.get("api"), dict)
    )
    extra = []
    for api_path in sorted(examples_dir.glob("recipe-api-*.json")):
        name = api_path.stem.removeprefix("recipe-api-")
        entry = copy.deepcopy(base)
        entry["document"] = json.loads(
            (examples_dir / f"recipe-{name}.json").read_text(encoding="utf-8")
        )
        entry["api"] = json.loads(api_path.read_text(encoding="utf-8"))
        extra.append(_renamed(entry, entry["document"]["identity"]["slug"]))
    extra.extend(_failure_example(index))
    extra.extend(_quick_probe_example(index))
    slugs = {entry["document"]["identity"]["slug"] for entry in extra}
    return {**index, "recipes": [*index["recipes"], *extra]}, slugs


class NoRealEntryError(ValueError):
    """The index holds no library recipe entry with a chat API block to copy."""


def _real_entry(vector: dict[str, Any], example_slugs: set[str]) -> dict[str, Any]:
    """A library recipe entry that states a chat API block, one with option choices first."""
    entries = [
        entry
        for entry in vector["recipes"]
        if entry["document"]["identity"]["slug"] not in example_slugs
        and isinstance(entry.get("api"), dict)
        and entry["api"]["api"]["mode"] == "chat"
    ]
    if not entries:
        raise NoRealEntryError("no library recipe states a chat API block")
    return max(
        entries,
        key=lambda entry: (
            bool(entry["api"]["option_choices"]),
            bool(entry.get("quick_probe")),
        ),
    )


def _unknown_mode(pristine: dict[str, Any], opened: Schema) -> dict[str, Any]:
    """A copy of a real chat entry whose API block has a mode no reader knows.

    A reader keeps the entry and holds the block as a marker with no facts; the
    one unknown word is the only word in it, at ``api.api.mode``.
    """
    entry = copy.deepcopy(pristine)
    for kind, _path, value, node, _trail in list(
        opened.walk(entry, opened.schemas["CatalogRecipeEntry"])
    ):
        if kind == "object" and node.get("additionalProperties") is False:
            value[FIELD] = 1
    extra = _renamed(entry, MODE_SLUG)
    extra["api"]["api"]["mode"] = WORD
    for choice in extra["api"]["option_choices"]:
        choice["api"]["mode"] = WORD  # a choice never changes the mode
    return extra


def words_in(schema_document: Mapping[str, Any], vector: dict[str, Any]) -> set[str]:
    """The word sites of ``vector`` that hold the unknown word."""
    schema = Schema(schema_document, open_words=True)
    return {
        f"{section}/{'/'.join(trail)}"
        for section in _ENTRY_SCHEMAS
        for entry in vector[section]
        for kind, path, value, _node, trail in schema.walk(
            entry, schema.schemas[_ENTRY_SCHEMAS[section]]
        )
        if kind == "word" and path[0] != "document" and value == WORD
    }


def missing_fields(
    schema_document: Mapping[str, Any], vector: dict[str, Any]
) -> list[str]:
    """Paths of closed objects of ``vector`` that lack the unknown field."""
    schema = Schema(schema_document, open_words=True)
    return [
        ".".join(map(str, path))
        for kind, path, value, node, _trail in schema.walk(
            vector, schema.schemas["CatalogIndex"]
        )
        if kind == "object"
        and node.get("additionalProperties") is False
        and FIELD not in value
    ]


def build_future_vector(
    index: dict[str, Any], schema_document: Mapping[str, Any], examples_dir: Path
) -> FutureVector:
    """The future vector for ``index``; raises ``ValueError`` if its reader would not survive it."""
    extended, example_slugs = _with_examples(index, examples_dir)
    vector = _select(Schema(schema_document), extended)
    # Taken before any word goes in: the unknown-mode entry carries that one word only.
    pristine = copy.deepcopy(_real_entry(vector, example_slugs))
    sites = _word_sites(Schema(schema_document), vector)
    for where in sites.values():
        for section, position, target in where:
            _insert_word(vector[section][position], target)
    vector["vocabulary"]["capabilities"].append(
        {
            "name": WORD,
            "label": "Future word",
            "description": "A word a newer release adds.",
            "category": vector["vocabulary"]["categories"][0]["id"],
        }
    )
    opened = Schema(schema_document, open_words=True)
    for kind, _path, value, node, _trail in list(
        opened.walk(vector, opened.schemas["CatalogIndex"])
    ):
        if kind == "object" and node.get("additionalProperties") is False:
            value[FIELD] = 1
    _rebind(vector)
    vector["recipes"].append(_withhold(_real_entry(vector, example_slugs)))
    unknown_mode = _unknown_mode(pristine, opened)
    vector["recipes"].append(unknown_mode)
    _check(vector, sites, unknown_mode)
    return FutureVector(
        document=vector,
        sites=tuple(sorted(sites)),
        withheld=f"vonk-forge/{SLUG}",
    )


def _check(
    vector: dict[str, Any], sites: Mapping[str, Any], unknown_mode: dict[str, Any]
) -> None:
    """The reader must keep everything but the withheld entry, and every word."""
    problems = read_catalog(vector).problems
    skipped = [problem for problem in problems if isinstance(problem, SkippedEntry)]
    others = [
        problem
        for problem in problems
        if not isinstance(problem, UnrecognisedWordReport | SkippedEntry)
    ]
    if (
        len(skipped) != 1
        or skipped[0].section is not CatalogSection.RECIPES
        or skipped[0].reason is not FaultReason.UNKNOWN_WORD
        or others
    ):
        # Real failures first, so the cut-off never hides them behind word reports.
        ordered = others + [problem for problem in problems if problem not in others]
        detail = json.dumps([problem.model_dump(mode="json") for problem in ordered])
        raise ValueError(f"the vector is not read as designed: {detail[:2000]}")
    reported = {
        problem.field
        for problem in problems
        if isinstance(problem, UnrecognisedWordReport)
    }
    fields = {
        ".".join(str(step) for step in target if isinstance(step, str))
        for where in sites.values()
        for _section, _position, target in where
    }
    fields.add(MODE_FIELD)
    if unknown_mode["api"]["option_choices"]:
        fields.add(MODE_CHOICE_FIELD)
    if reported != fields:
        raise ValueError(
            f"words not kept: {sorted(fields - reported)}; unexpected: {sorted(reported - fields)}"
        )

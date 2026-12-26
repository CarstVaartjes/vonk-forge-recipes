"""Execution identity: what ran, with the image named by its manifest digest.

The one owner of comparing qualification identities. A recipe image is
identified by its digest; ``runtime_image.build_key`` is only the recipes CI's
handle for finding a build, so no comparison reads it (an adopted image keeps its
digest under a new key, and its evidence still applies).
``tools/recipes-cli check-identity-compare`` rejects an added comparison anywhere else.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Final

from pydantic import BaseModel

from vonk_forge_contracts import QualificationIdentity, document_sha256

#: The recipe fields no build, launch or smoke reads. Every other field, a new one
#: included, is part of what runs: a needless re-test is cheaper than a false pass.
TEXT_FIELDS: Final[Mapping[str, frozenset[str]]] = {
    "provenance": frozenset({"source_reference", "attribution"}),
    "release": frozenset({"version", "released_at"}),
}


def execution_sha256(document: Mapping[str, object]) -> str:
    """The digest of one published recipe document without its ``TEXT_FIELDS``."""

    return document_sha256(
        {
            name: {k: v for k, v in value.items() if k not in TEXT_FIELDS[name]}
            if name in TEXT_FIELDS and isinstance(value, Mapping)
            else value
            for name, value in document.items()
        }
    )


def image_digest(identity: QualificationIdentity) -> str | None:
    return (
        None if identity.runtime_image is None else identity.runtime_image.image_digest
    )


def same_recipe(
    previous: QualificationIdentity, current: QualificationIdentity
) -> bool:
    """Whether both name the same recipe as executed.

    By the execution digest when both have it, else by the whole document.
    """

    if previous.execution_sha256 is None or current.execution_sha256 is None:
        return previous.content_sha256 == current.content_sha256
    return previous.execution_sha256 == current.execution_sha256


def _same_source(
    previous: QualificationIdentity, current: QualificationIdentity
) -> bool:
    """Whether the build inputs match; an unknown source on the record is no change.

    Two execution digests leave this to the image digest: the image is what the
    build inputs became. A record without an image keeps the source comparison.
    """

    return (
        previous.source_bundle_sha256 is None
        or previous.source_bundle_sha256 == current.source_bundle_sha256
        or (
            previous.execution_sha256 is not None
            and current.execution_sha256 is not None
            and previous.runtime_image is not None
        )
    )


def same_execution(
    previous: QualificationIdentity, current: QualificationIdentity
) -> bool:
    """Whether a record's identity names the current execution.

    Recorded content is compared; missing historical provenance on the record
    (no source bundle, no image, no Spark count) never turns into a change.
    Publication separately requires fully resolved proof (``proves_execution``).
    """

    return (
        same_recipe(previous, current)
        and _same_source(previous, current)
        and previous.model_digests == current.model_digests
        and previous.models_resolved == current.models_resolved
        and previous.required_sparks in (None, current.required_sparks)
        and (
            previous.runtime_image is None
            or image_digest(previous) == image_digest(current)
        )
    )


def proves_execution(
    previous: QualificationIdentity, current: QualificationIdentity
) -> bool:
    """Whether a record proves the current execution with nothing unknown on it."""

    return (
        same_execution(previous, current)
        and previous.resolved
        and previous.required_sparks == current.required_sparks
        and (previous.source_bundle_sha256 is None)
        == (current.source_bundle_sha256 is None)
    )


def execution_key(identity: BaseModel) -> str:
    """Every field of the identity, the image by its digest only: equal keys are exact.

    Any identity model with a ``runtime_image`` (the qualification identity, the
    sweep's verdict identity) keys the same way. ``execution_sha256`` stays out: the
    content digest decides it, so an identity recorded without it keys the same.
    """

    return identity.model_dump_json(
        exclude={"runtime_image": {"build_key"}, "execution_sha256": True}
    )

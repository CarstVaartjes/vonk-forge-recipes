"""Verify resolved image pins and report pending builds before signing."""

from __future__ import annotations

import argparse
from enum import StrEnum
from pathlib import Path

from pydantic import BaseModel, TypeAdapter

from recipe_tooling.qualification.image_evidence import Digest, PrebuiltImage


class PendingReason(StrEnum):
    # Registry lookups return no digest on 401/403/404 and after exhausted
    # retries, so a missing pin is not a failed build (publish.yml gates on the
    # image jobs). The recipe ships unpinned; the next publication pins it.
    UNRESOLVED = (
        "no resolved build-v2-<key> digest yet (deferred/scheduled build or lookup)"
    )


class PlannedRecipe(BaseModel):
    slug: str
    source_path: str
    content_sha256: Digest


class PlannedImage(BaseModel):
    build_key: Digest
    recipes: list[PlannedRecipe]


class SkippedRecipe(BaseModel):
    slug: str
    reason: str


class ImagePlan(BaseModel):
    source_commit: str
    images: list[PlannedImage]
    skipped: list[SkippedRecipe]


class PublishedRecipe(BaseModel):
    source_path: str
    content_sha256: Digest
    prebuilt_image: PrebuiltImage | None = None


class PublishedIndex(BaseModel):
    source_commit: str
    recipes: list[PublishedRecipe]


def verify(
    plan: ImagePlan,
    index: PublishedIndex,
    images: dict[str, PrebuiltImage],
    source_commit: str,
) -> None:
    if plan.source_commit != source_commit or index.source_commit != source_commit:
        raise ValueError("image plan and release must belong to the publication commit")
    for skipped in plan.skipped:
        raise ValueError(f"{skipped.slug}: image not planned: {skipped.reason}")
    published = {row.source_path: row for row in index.recipes}
    for image in plan.images:
        for recipe in image.recipes:
            row = published.get(recipe.source_path)
            if row is None or row.content_sha256 != recipe.content_sha256:
                raise ValueError(f"{recipe.slug}: planned recipe missing from release")
            expected = images.get(recipe.content_sha256)
            if expected is None and row.prebuilt_image is None:
                print(
                    f"Image pending: {recipe.slug}: {image.build_key}: "
                    f"{PendingReason.UNRESOLVED}"
                )
                continue
            # The resolved pin may carry an earlier key for the same content and
            # source (tools/prebuilt-images resolve): the digest is what ran.
            if expected is None:
                raise ValueError(
                    f"{recipe.slug}: unresolved current build {image.build_key}"
                )
            if row.prebuilt_image != expected:
                raise ValueError(
                    f"{recipe.slug}: release does not pin {expected.reference}"
                )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--source-commit", required=True)
    args = parser.parse_args(argv)
    verify(
        ImagePlan.model_validate_json(args.plan.read_bytes()),
        PublishedIndex.model_validate_json(args.index.read_bytes()),
        TypeAdapter(dict[str, PrebuiltImage]).validate_json(args.images.read_bytes()),
        args.source_commit,
    )
    print("Release image pins verified; unresolved images remain pending")

"""What follows a locked kit: base archive, model and image."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, NamedTuple

from recipe_tooling.build_context import adapter_dockerfiles
from recipe_tooling.dockerfile import base_images
from recipe_tooling.kit_pins.archive import archive_digest
from recipe_tooling.kit_pins.model import PUBLISHED_IMAGES, Declaration, Pin

# ---------------------------------------------------------------------------
# Consumers: what follows a pin
# ---------------------------------------------------------------------------

ARCHIVE_NAME = re.compile(r"^(?P<stem>.+)-(?P<commit>[0-9a-f]{40})\.tar\.gz$")
ARCHIVE_DIGEST = re.compile(
    r'echo "(?P<digest>[0-9a-f]{64})  [^"]+"\s*\|\s*sha256sum -c'
)
COPY_LOCK = re.compile(
    r"^[ \t]*COPY[ \t]+(?:--\S+[ \t]+)*kit-lock\.json\b", re.MULTILINE | re.IGNORECASE
)
# For the edits that move an image in place; a reader uses ``dockerfile.base_images``.
FROM_LINE = re.compile(
    r"^(?P<lead>[ \t]*FROM[ \t]+(?:--\S+[ \t]+)*)(?P<image>\S+)",
    re.MULTILINE | re.IGNORECASE,
)

LABEL_REVISION = re.compile(r'org\.opencontainers\.image\.revision="([^"]+)"')
LABEL_SOURCE = re.compile(
    r'org\.opencontainers\.image\.source="https://github\.com/([^"/]+/[^"/]+?)(?:\.git)?/?"'
)


def kit_label(adapter: Path, repo: str, commit: str, pins: list[Pin]) -> list[str]:
    """Why a Dockerfile whose source label names the kit does not name a locked commit of
    it: the kit's own, or that of an engine the kit pins in the same repository. A
    revision label states it; an ``ARG`` or no label leaves it to the file or the lock it
    copies."""
    locked = {commit} | {p.immutable for p in pins if p.repo.lower() == repo.lower()}
    problems: list[str] = []
    for dockerfile in adapter_dockerfiles(adapter):
        text = dockerfile.read_text(encoding="utf-8")
        source = LABEL_SOURCE.search(text)
        if source is None or source.group(1).lower() != repo.lower():
            continue
        label = LABEL_REVISION.search(text)
        if label is not None and "$" not in label.group(1):
            named = label.group(1) in locked
        else:
            named = any(c in text for c in locked) or COPY_LOCK.search(text) is not None
        if not named:
            problems.append(
                f"{dockerfile.name}'s labels name the kit {repo}, but not at a commit the "
                f"lock holds of it ({', '.join(sorted(locked))})"
            )
    return problems


def base_consumers(root: Path, adapter: Path, pin: Pin) -> list[str]:
    """What the files that consume the base pin say; empty when they follow it."""
    problems: list[str] = []
    dockerfile = adapter / "Dockerfile"
    text = dockerfile.read_text(encoding="utf-8") if dockerfile.is_file() else ""
    archives = (
        sorted((adapter / "vendor").glob("*.tar.gz"))
        if (adapter / "vendor").is_dir()
        else []
    )
    if archives:
        named = [
            a
            for a in archives
            if (m := ARCHIVE_NAME.match(a.name)) and m["commit"] == pin.immutable
        ]
        if not named:
            problems.append(
                f"vendor/ holds {', '.join(a.name for a in archives)}, not an archive of the "
                f"locked {pin.repo} commit {pin.immutable}"
            )
        elif len(archives) > 1:
            problems.append(
                "vendor/ holds more than one archive; keep only the locked one"
            )
        else:
            digest = archive_digest(root, named[0])
            found = ARCHIVE_DIGEST.search(text)
            if found is None or found["digest"] != digest:
                problems.append(
                    f"Dockerfile does not verify {named[0].name} with its sha256 {digest}"
                )
            if f"vendor/{named[0].name}" not in text:
                problems.append(f"Dockerfile does not COPY vendor/{named[0].name}")
    revision = LABEL_REVISION.search(text)
    if revision is not None and revision.group(1) != pin.immutable:
        problems.append(
            f"Dockerfile's image revision label is {revision.group(1)}, not the locked "
            f"commit {pin.immutable}"
        )
    elif pin.immutable not in text:
        problems.append(f"Dockerfile does not name the locked commit {pin.immutable}")
    return problems


def _document(path: Path) -> dict[str, Any] | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def bound_model(
    root: Path, recipe: dict[str, Any], model_id: str
) -> tuple[dict[str, Any], dict[str, Any]] | None:
    """``(the recipe's model reference, its catalogued Model document)`` for a ``models[].id``."""
    for reference in recipe.get("models", []):
        if reference.get("id") == model_id:
            document = _document(root / "models" / f"{reference['model']['slug']}.json")
            return None if document is None else (reference, document)
    return None


def model_matches(document: dict[str, Any], repo: str, revision: str) -> bool:
    source = document.get("source") or {}
    return (
        str(source.get("repository", "")).lower()
        == f"https://huggingface.co/{repo}".lower()
        and source.get("revision") == revision
    )


def model_consumers(
    root: Path, recipe: dict[str, Any], declaration: Declaration, pin: Pin
) -> list[str]:
    """Why the bound Model is not the repository and revision the kit locks."""
    assert declaration.binds is not None
    found = bound_model(root, recipe, declaration.binds)
    if found is None:
        return [
            (
                f"the recipe selects no Model '{declaration.binds}' (or it is not "
                f"catalogued) for the kit's {declaration.name} "
                f"({pin.repo}@{pin.immutable[:12]})"
            )
        ]
    reference, document = found
    if model_matches(document, pin.repo, pin.immutable):
        return []
    source = document.get("source") or {}
    was = str(source.get("repository", "?")).removeprefix("https://huggingface.co/")
    return [
        (
            f"the recipe's Model '{declaration.binds}' ({reference['model']['slug']}) is "
            f"{was}@{str(source.get('revision', '?'))[:12]}, but the kit locks "
            f"{pin.repo}@{pin.immutable[:12]}; catalogue that revision "
            f"(tools/recipes-cli catalog-hf-model --repository {pin.repo} --revision {pin.immutable}) "
            "and run tools/recipes-cli kit-pins lock"
        )
    ]


def split_image(image: str) -> tuple[str, str | None, str | None]:
    """``(repository, tag, digest)`` of an image reference."""
    name, _, digest = image.partition("@")
    colon, slash = name.rfind(":"), name.rfind("/")
    if colon > slash:
        return name[:colon], name[colon + 1 :], digest or None
    return name, None, digest or None


def image_reference(pin: Pin, written: str) -> str:
    """The image reference of a pin, in the form ``written`` has it.

    A reference that names a tag keeps naming it (the locked tag); a digest-only
    reference stays digest-only.
    """
    repo, tag, _ = split_image(written)
    if tag is not None and pin.kind == "tag":
        return f"{repo}:{pin.ref}@{pin.immutable}"
    return f"{repo}@{pin.immutable}"


class FollowedImage(NamedTuple):
    """A published image an adapter runs, with the repository that publishes it."""

    repository: str
    tag: str
    digest: str
    source: str


def followed_image(root: Path, adapter: Path) -> FollowedImage | None:
    """The published image the adapter's Dockerfile builds ``FROM`` by digest, if any.

    ``policy/published-images.json`` names the images a GitHub repository publishes and the tag
    it publishes as current. An adapter whose Dockerfile builds ``FROM`` such an image
    runs what the image is, whatever the recipe's own source repository is (the creator's
    recipe repository, a kit repository): the image is the pin, and the source commit is
    the one the image records (``Registry.provenance``) about the repository that
    publishes it (``FollowedImage.source``). An image the adapter's kit declares as a
    dependency is the kit's to pin (``tools/recipes-cli kit-pins``), not followed by its tag
    (``kit_declares_image``); callers leave those to the kit.
    """
    path = root / PUBLISHED_IMAGES
    dockerfile = adapter / "Dockerfile"
    if not path.is_file() or not dockerfile.is_file():
        return None
    images = json.loads(path.read_text(encoding="utf-8"))["images"]
    for base in base_images(dockerfile.read_text(encoding="utf-8")):
        repo, _, digest = split_image(base.image)
        entry = images.get(repo.lower())
        if digest and entry:
            return FollowedImage(repo, entry["tag"], digest, entry["source"])
    return None


def kit_declares_image(manifest: dict[str, Any], repository: str) -> bool:
    """Whether the adapter's kit declares ``repository`` as a dependency (the kit owns that pin)."""
    dependencies = (manifest.get("kit") or {}).get("dependencies") or {}
    return any(
        entry.get("datasource") == "oci-image"
        and str(entry.get("repo", "")).lower() == repository.lower()
        for entry in dependencies.values()
    )


def image_consumers(adapter: Path, recipe: dict[str, Any], pin: Pin) -> list[str]:
    """Why the Dockerfile and the recipe's base image are not the locked image."""
    problems: list[str] = []
    dockerfile = adapter / "Dockerfile"
    text = dockerfile.read_text(encoding="utf-8") if dockerfile.is_file() else ""
    named = [
        base.image
        for base in base_images(text)
        if "$" not in base.image
        and split_image(base.image)[0].lower() == pin.repo.lower()
    ]
    if not named:
        problems.append(f"Dockerfile has no FROM of the kit's image {pin.repo}")
    problems.extend(
        f"Dockerfile's FROM {image} is not the kit's locked image "
        f"{image_reference(pin, image)}"
        for image in named
        if image != image_reference(pin, image)
    )
    base = recipe.get("execution", {}).get("build", {}).get("base_image") or {}
    if str(base.get("repository", "")).lower() == pin.repo.lower():
        locked = pin.immutable.removeprefix("sha256:")
        if base.get("digest") != locked:
            problems.append(
                f"the recipe's base_image digest is {base.get('digest')}, not the locked {locked}"
            )
    return problems


def consumers(
    root: Path,
    adapter: Path,
    recipe: dict[str, Any],
    declaration: Declaration,
    pin: Pin,
) -> list[str]:
    """What consumes a locked pin and does not follow it, for each datasource."""
    if pin.datasource == "hf-revision":
        return model_consumers(root, recipe, declaration, pin)
    if pin.datasource == "oci-image":
        return image_consumers(adapter, recipe, pin)
    if pin.name == "base":
        return base_consumers(root, adapter, pin)
    text = "\n".join(
        d.read_text(encoding="utf-8") for d in adapter_dockerfiles(adapter)
    )
    if pin.immutable in text or COPY_LOCK.search(text):
        return []
    return [f"Dockerfile does not name the locked {pin.repo} commit {pin.immutable}"]

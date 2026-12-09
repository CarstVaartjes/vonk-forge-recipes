"""Materialize adapter inputs from one reviewed, content-identified protocol wheel."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import sys
from collections.abc import Callable
from email.parser import BytesParser
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

from pydantic import BaseModel, ConfigDict, Field

from recipe_tooling.adapter_mirror import add, run_gh, undeclare
from recipe_tooling.adapter_sources import AdapterSourceError, load
from recipe_tooling.adapter_sources import materialize as place_declared
from recipe_tooling.paths import REPO_ROOT

Gh = Callable[[list[str]], str]
_WHEEL = re.compile(r"vonk_agent_protocol-.*\.whl")
ROOT = REPO_ROOT
SELECTION = "tools/protocol-wheel/selection.json"


class ProtocolConsumer(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    context: str
    wheel_directory: str = ""


class ProtocolSelection(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    artifact: str
    artifact_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    platform_source_commit: str = Field(pattern=r"^[0-9a-f]{40}$")
    source_path: str
    consumers: tuple[ProtocolConsumer, ...]


def selection(root: Path = ROOT) -> ProtocolSelection:
    selected = ProtocolSelection.model_validate_json((root / SELECTION).read_bytes())
    paths = [selected.artifact, *(item.context for item in selected.consumers)]
    if any(
        PurePosixPath(path).is_absolute() or ".." in PurePosixPath(path).parts
        for path in paths
    ):
        raise ValueError("protocol selection paths must stay inside the repository")
    if len({item.context for item in selected.consumers}) != len(selected.consumers):
        raise ValueError("duplicate protocol consumer")
    if any(item.wheel_directory not in ("", "wheels") for item in selected.consumers):
        raise ValueError("unsupported protocol wheel directory")
    return selected


def verified_payload(root: Path, selected: ProtocolSelection) -> tuple[bytes, str]:
    payload = (root / selected.artifact).read_bytes()
    actual = hashlib.sha256(payload).hexdigest()
    if actual != selected.artifact_sha256:
        raise ValueError(
            f"{SELECTION}: expected sha256:{selected.artifact_sha256}, got sha256:{actual}"
        )
    with ZipFile(io.BytesIO(payload)) as archive:
        metadata_paths = [
            name for name in archive.namelist() if name.endswith(".dist-info/METADATA")
        ]
        if len(metadata_paths) != 1:
            raise ValueError(
                "protocol wheel must have exactly one package metadata record"
            )
        metadata = BytesParser().parsebytes(archive.read(metadata_paths[0]))
    if metadata["Name"] != "vonk-agent-protocol":
        raise ValueError("selected artifact is not the agent protocol package")
    version = metadata["Version"]
    if (
        not version
        or Path(selected.artifact).name
        != f"vonk_agent_protocol-{version}-py3-none-any.whl"
    ):
        raise ValueError("protocol wheel filename disagrees with package metadata")
    return payload, version


_WHEEL_NAME = re.compile(r"vonk_agent_protocol-[^\s/\"']+?-py3-none-any\.whl")
# The label each pinned value is read from; the value is replaced wherever it occurs.
_LABELS = {
    "artifact_sha256": re.compile(
        r'io\.vonk\.agent-protocol\.wheel-sha256="([0-9a-f]{64})"'
    ),
    "platform_source_commit": re.compile(
        r'io\.vonk\.agent-protocol\.source-commit="([0-9a-f]{40})"'
    ),
}


def _retarget(text: str, selected: ProtocolSelection) -> str:
    """``text`` naming the selected wheel: its filename and every labelled value."""
    text = _WHEEL_NAME.sub(Path(selected.artifact).name, text)
    for field, label in _LABELS.items():
        if found := label.search(text):
            text = text.replace(found[1], getattr(selected, field))
    return text


def projections(root: Path = ROOT) -> dict[str, bytes]:
    """Each consumer's wheel, receipt, and Dockerfile and manifest naming the selection.

    The committed Dockerfile (and a manifest that names the wheel) is the source: a
    new selection rewrites only the wheel filename and the values its labels pin.
    """
    selected = selection(root)
    payload, version = verified_payload(root, selected)
    name = Path(selected.artifact).name
    receipt = {
        "artifact": name,
        "artifact_sha256": selected.artifact_sha256,
        "platform_source_commit": selected.platform_source_commit,
        "source_path": selected.source_path,
        "version": version,
    }
    outputs: dict[str, bytes] = {}
    for consumer in selected.consumers:
        context = Path(consumer.context)
        outputs[str(context / consumer.wheel_directory / name)] = payload
        for target in ("Dockerfile", "vendored-upstream.json"):
            path = root / context / target
            text = path.read_bytes().decode() if path.is_file() else ""
            if target == "Dockerfile" and name not in _retarget(text, selected):
                raise ValueError(
                    f"{path.relative_to(root)}: installs no protocol wheel"
                )
            if _WHEEL_NAME.search(text):
                outputs[str(context / target)] = _retarget(text, selected).encode()
        if consumer.wheel_directory:
            outputs[str(context / consumer.wheel_directory / "provenance.json")] = (
                json.dumps(receipt, indent=2) + "\n"
            ).encode()
    if selected.artifact not in outputs:
        raise ValueError("selected wheel must belong to a registered consumer")
    return outputs


def materialize(
    root: Path = ROOT, *, check: bool = False, gh: Gh | None = None
) -> None:
    """Retarget the consumers to the selection and declare its wheel for every path.

    The wheel is one blob in ``adapter-sources.json`` (uploaded to the mirror, never
    copied into each context for commit). ``check`` proves the text projections and
    that every wheel path of a materialized tree holds the selected bytes.
    """

    selected = selection(root)
    outputs = projections(root)
    wheels = [path for path in outputs if _WHEEL.fullmatch(PurePosixPath(path).name)]
    texts = {path: data for path, data in outputs.items() if path not in wheels}
    directories = {
        PurePosixPath(item.context) / item.wheel_directory
        for item in selected.consumers
    }
    held = [
        str(artifact.relative_to(root))
        for directory in directories
        for artifact in (root / directory).glob("vonk_agent_protocol-*.whl")
    ]
    listed = [
        path
        for source in load(root).sources.values()
        for path in source.paths
        if PurePosixPath(path).parent in directories
        and _WHEEL.fullmatch(PurePosixPath(path).name)
    ]
    stale = sorted({path for path in [*held, *listed] if path not in outputs})
    if check:
        if stale:
            raise ValueError(
                f"{', '.join(stale)}: superseded protocol wheel projection"
            )
        for path, expected in texts.items():
            target = root / path
            if not target.is_file() or target.read_bytes() != expected:
                raise ValueError(
                    f"{path}: stale protocol projection; run tools/recipes-cli materialize-protocol-wheel"
                )
        for path in wheels:  # a materialized tree holds every declared path
            target = root / path
            if not target.is_file() or target.read_bytes() != outputs[path]:
                raise ValueError(
                    f"{path}: missing or stale protocol wheel; run "
                    "tools/fetch-adapter-sources, or tools/recipes-cli materialize-protocol-wheel"
                )
        return
    for path in stale:
        (root / path).unlink(missing_ok=True)
    undeclare(stale, root=root)
    for path, expected in texts.items():
        target = root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(expected)
    add(
        [selected.artifact],
        root=root,
        also=tuple(path for path in wheels if path != selected.artifact),
        gh=gh or run_gh,
    )


def main(argv: list[str] | None = None) -> int:
    """Render or verify the reviewed protocol-wheel adapter inputs.

    Rendering writes the Dockerfile templates and declares the one wheel for every
    consumer path in adapter-sources.json (uploading it to the mirror; needs `gh`).
    """
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("--check", action="store_true")
    arguments = parser.parse_args(argv)
    try:
        place_declared()  # the selected wheel is a declared path
        materialize(check=arguments.check)
    except (AdapterSourceError, ValueError, OSError) as error:
        sys.exit(f"protocol wheel: {error}")
    return 0

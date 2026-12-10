"""Reject added display licence ids, licence links outside README or the Model's files and unattributed speed figures.

A Model's or engine's licence (``"spdx"`` in ``display/models/*.json`` and
``display/engines/*.json``) is shown verbatim on the
site, in the Controller and by vonkctl, for information only: it never gates a
download or a run. One spelling per licence keeps those views consistent, so an added
value is an SPDX licence list id or expression in its canonical spelling (``MIT``,
``Apache-2.0``, ``A AND B``), ``LicenseRef-<Name>`` with ``[A-Za-z0-9.-]`` only for a
licence the list lacks, or ``NOASSERTION``. The list is the one ``packaging.licenses``
ships (uv.lock pins it); an id newer than that list is written as ``LicenseRef-<Name>``
or the ``packaging`` pin is bumped.

It also rejects an unattributed speed figure in added display text (``display/**/*.json``):
a sentence with a number followed by tok/s, tokens per second, t/s, it/s, s/it, TTFT in ms or
"Nx faster" must say whose figure it is (upstream, the creator, "reports", "claims"). Vonk
Forge does not benchmark or compare recipes, so a rate is only ever a creator's claim. A
frame rate that describes an output format (``24 fps video``) is not a speed figure.

A Hugging Face ``license.url`` at the Model's own repository and pinned revision names
``README.md`` or a file the Model document lists; a licence file that is not downloaded with the Model is not a link we can vouch for.

Only lines added by the diff given with ``--diff FILE|-`` are checked. There is no count
and no allowlist.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

from packaging.licenses import InvalidLicenseExpression, canonicalize_license_expression

from recipe_tooling.added_lines import parse_added, read_diff
from recipe_tooling.paths import REPO_ROOT
from recipe_tooling.qualification.documents import model
from vonk_forge_contracts.model import ModelDefinition, ModelSource

ROOT = REPO_ROOT
SPDX_LINE = re.compile(r'^\s*"spdx"\s*:\s*"(?P<value>[^"]*)"')
SPEED = re.compile(
    r"\d[\d,.]*\s*(?:k\s*)?(?:tok(?:en)?s?|t)\s*/\s*s\b"
    r"|\d[\d,.]*\s*tok(?:en)?s? per second"
    r"|\d[\d,.]*\s*(?:its?|s)\s*/\s*(?:s|it)\b"
    r"|\bTTFT\b[^.]{0,24}?\b\d[\d.]*\s*ms"
    r"|\d[\d.]*\s*(?:[x\u00d7]|%|percent)\s*(?:faster|speed-?up)",
    re.IGNORECASE,
)
ATTRIBUTION = re.compile(
    r"upstream|creator|reports?\b|reported|claims?\b", re.IGNORECASE
)
SENTENCE = re.compile(r"(?<=\.)\s+(?=[A-Z(])")
LINK_ADVICE = (
    "link the pinned README.md (the model card), or a licence file the Model lists"
)
SPEED_ADVICE = (
    'attribute the figure to its creator ("the creator reports ...", "upstream claims ..."); '
    "Vonk Forge does not benchmark or compare recipes"
)
ADVICE = (
    "use an SPDX list id in its canonical spelling, LicenseRef-<Name> "
    "([A-Za-z0-9.-] only) or NOASSERTION; keep the licence url"
)


def valid(value: str) -> bool:
    if value == "NOASSERTION":
        return True
    try:
        return canonicalize_license_expression(value) == value
    except InvalidLicenseExpression:
        return False


def scan(source: str, added: set[int]) -> list[tuple[int, str]]:
    """Added lines that carry a licence id which is not SPDX-shaped."""
    hits: list[tuple[int, str]] = []
    for number, line in enumerate(source.splitlines(), 1):
        match = SPDX_LINE.match(line) if number in added else None
        if match and not valid(match["value"]):
            hits.append((number, match["value"]))
    return hits


URL_LINE = re.compile(r'^\s*"url"\s*:\s*"(?P<value>[^"]*)"')
HF_BLOB = re.compile(
    r"^https://huggingface\.co/(?P<repo>[^/]+/[^/]+)/blob/(?P<rev>[0-9a-f]{40})/(?P<path>.+)$"
)


def outside_model(url: str, definition: ModelDefinition) -> str | None:
    """Why an HF licence link at the Model's own repository and revision is not a file we know."""
    match = HF_BLOB.match(url)
    source = definition.source
    if not match or not isinstance(source, ModelSource):
        return None
    own = source.repository.removeprefix("https://huggingface.co/")
    if match["repo"].lower() != own.lower() or match["rev"] != source.revision:
        return None
    if match["path"] == "README.md" or match["path"] in {
        item.path for item in definition.files
    }:
        return None
    return f"{match['path']} is neither README.md nor a downloaded file of the Model"


def judged(name: str) -> bool:
    return name.startswith("display/") and name.endswith(".json")


def scan_speed(source: str, added: set[int]) -> list[tuple[int, str]]:
    """Added lines with a speed figure in a sentence that names no creator or upstream."""
    hits: list[tuple[int, str]] = []
    for number, line in enumerate(source.splitlines(), 1):
        if number not in added:
            continue
        for sentence in SENTENCE.split(line):
            match = SPEED.search(sentence)
            if match and not ATTRIBUTION.search(sentence):
                hits.append((number, match[0]))
    return hits


def check(root: Path, diff: str) -> list[str]:
    problems: list[str] = []
    for name, lines in sorted(parse_added(diff, judged).items()):
        if not judged(name):
            continue
        source = (root / name).read_text(encoding="utf-8")
        if name.startswith(("display/models/", "display/engines/")):
            problems.extend(
                f"{name}:{number}: licence {value!r} is not SPDX-shaped; {ADVICE}"
                for number, value in scan(source, lines)
            )
        if (
            name.startswith("display/models/")
            and (root / "models" / Path(name).name).is_file()
        ):
            definition = model(Path(name).stem, root)
            for number, line in enumerate(source.splitlines(), 1):
                found = URL_LINE.match(line) if number in lines else None
                reason = outside_model(found["value"], definition) if found else None
                if reason:
                    problems.append(
                        f"{name}:{number}: licence link {reason}; {LINK_ADVICE}"
                    )
        problems.extend(
            f"{name}:{number}: unattributed speed figure {value!r}; {SPEED_ADVICE}"
            for number, value in scan_speed(source, lines)
        )
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument(
        "--diff",
        required=True,
        help="unified -U0 diff to judge: a file, or - for stdin",
    )
    parser.add_argument("--root", type=Path, default=ROOT)
    arguments = parser.parse_args(argv)
    problems = check(arguments.root, read_diff(arguments.diff))
    print("\n".join(problems))
    return 1 if problems else 0

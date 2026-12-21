"""Reject an added media-fetching engine image without its shared cap step, and a hand-set size knob.

A served request can name a web-link (http/https) image, video or audio file that the engine
downloads into memory, and workloads run without a memory limit. The platform sets one cap in
every workload's environment (``VONK_MEDIA_URL_MAX_BYTES``, ``VLLM_MAX_MEDIA_DOWNLOAD_SIZE_MB``);
a request over it is refused with a client error. Two rules, judged on the diff given with
``--diff FILE|-``:

* An adapter Dockerfile the diff adds or changes, built by a recipe whose engine is in
  ``STEPS``, runs that engine's shared step in its final stage (a ``RUN`` naming it), placed
  in its build context from ``adapters/_shared/<hash>-<step>`` (the ``shared`` map of
  ``adapter-sources.json``). The step caps the engine's download or fails the image build.
* No added line of a recipe or of an adapter file names a size knob (``KNOB``): the platform
  owns the cap, so a recipe never raises or replaces it by hand. The shared steps read the
  platform's values and are the one owner; a verbatim creator copy is the creator's
  (``recipe_tooling.verbatim_copies``).

Untouched Dockerfiles and lines are never judged. There is no count and no allowlist.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

from recipe_tooling import adapter_sources
from recipe_tooling.added_lines import parse_added, read_diff
from recipe_tooling.paths import REPO_ROOT
from recipe_tooling.qualification.documents import recipe
from recipe_tooling.verbatim_copies import verbatim_copy

ROOT = REPO_ROOT

#: The shared step each media-fetching engine's image runs.
STEPS = {
    "vllm": "cap-vllm-media.py",
    "sglang": "cap-sglang-media.py",
    "tensorrt-llm": "cap-trtllm-media.py",
}
KNOB = re.compile(
    r"media[-_]url[-_]max[-_]file[-_]size[-_]mb|VLLM_MAX_MEDIA_\w+|video[-_]max[-_]bytes"
    r"|media[-_]max[-_]bytes|vision[-_]max[-_]image[-_]bytes|SMG_\w*_MAX_INPUT_BYTES"
    r"|VONK_MEDIA_URL_MAX_BYTES",
    re.IGNORECASE,
)
FROM = re.compile(r"^FROM\s", re.MULTILINE)
#: A line that only opens or closes a JSON value sets nothing (`}` becoming `},`).
BRACES = frozenset({"{", "}", "[", "]"})
KNOB_ADVICE = (
    "the platform owns the media download cap; never set a media size knob by hand "
    "(docs/recipe-authoring.md, media downloads)"
)


def step_owner(name: str) -> bool:
    """A shared cap step: the one file that reads the platform's cap."""
    return name.startswith(adapter_sources.SHARED) and name.endswith(
        tuple(f"-{step}" for step in STEPS.values())
    )


def judged(name: str) -> bool:
    return name.startswith(("recipes/", "adapters/"))


def is_dockerfile(name: str) -> bool:
    return name.startswith("adapters/") and "Dockerfile" in Path(name).name


def knob_lines(root: Path, added: dict[str, set[int]]) -> list[str]:
    problems: list[str] = []
    for name, lines in sorted(added.items()):
        if (
            not lines
            or not judged(name)
            or step_owner(name)
            or verbatim_copy(root, name)
        ):
            continue
        rows = (root / name).read_text(encoding="utf-8", errors="replace").splitlines()
        settings = dict(
            setting(rows, number, name)
            for number in lines
            if number <= len(rows)
            and rows[number - 1].strip().rstrip(",") not in BRACES
        )
        problems.extend(
            f"{name}:{first}: {KNOB_ADVICE}"
            for first, text in sorted(settings.items())
            if KNOB.search(text)
        )
    return problems


def setting(rows: list[str], number: int, name: str) -> tuple[int, str]:
    """Where the setting an added line belongs to starts, and its text: the line, and in
    JSON the direct members of its one-key-per-line object, so a new value under an
    existing ``"name"`` counts too."""
    if not name.endswith(".json"):
        return number, rows[number - 1]
    start, depth = number - 1, 0
    while start > 0:
        row = rows[start].strip()
        if start != number - 1 and row.startswith("}"):
            depth += 1
        if row.endswith("{"):
            if depth == 0:
                break
            depth -= 1
        start -= 1
    end, depth = number - 1, 0
    while end < len(rows) - 1:
        row = rows[end].strip()
        if end != number - 1 and row.endswith("{"):
            depth += 1
        if row.startswith("}"):
            if depth == 0:
                break
            depth -= 1
        end += 1
    own, depth = [rows[number - 1]], 0
    for row in rows[start + 1 : end]:
        text = row.strip()
        if text.startswith(("}", "]")):
            depth -= 1
        if depth == 0:
            own.append(text)
        if text.endswith(("{", "[")):
            depth += 1
    return start + 1, "\n".join(own)


def runs_step(dockerfile: str, step: str) -> bool:
    """The final stage has a ``RUN`` that names ``step``."""
    text = re.sub(r"\\[ \t]*\n", " ", dockerfile)  # join continuations
    starts = list(FROM.finditer(text))
    final = text[starts[-1].start() :] if starts else text
    return re.search(rf"^RUN\s.*\b{re.escape(step)}\b", final, re.MULTILINE) is not None


def missing_steps(root: Path, dockerfiles: set[str]) -> list[str]:
    shared = adapter_sources.load(root).shared
    problems: list[str] = []
    for path in sorted((root / "recipes").glob("*.json")):
        definition = recipe(path.stem, root)
        step = STEPS.get(definition.runtime.engine)
        build = definition.execution.build
        if step is None or build.dockerfile not in dockerfiles:
            continue
        context = f"{build.context.path}/"
        placed = any(
            Path(target).name == step and target.startswith(context)
            for source, targets in shared.items()
            if source.startswith(adapter_sources.SHARED) and source.endswith(f"-{step}")
            for target in targets
        )
        text = (root / build.dockerfile).read_text(encoding="utf-8")
        if not (placed and runs_step(text, step)):
            problems.append(
                f"{build.dockerfile}: {path.name} ({definition.runtime.engine}) must "
                f"run the shared {step} in its final stage, placed in {context} from "
                f"adapters/_shared/ (docs/recipe-authoring.md, media downloads)"
            )
    return sorted(set(problems))


def check(root: Path, diff: str) -> list[str]:
    added = parse_added(diff, judged)
    dockerfiles = {
        name for name, lines in added.items() if lines and is_dockerfile(name)
    }
    problems = knob_lines(root, added)
    if dockerfiles:
        problems.extend(missing_steps(root, dockerfiles))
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

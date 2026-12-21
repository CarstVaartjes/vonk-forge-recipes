"""Reject a changed vLLM or TensorRT-LLM image without its shared cap step, and a media size knob over the cap.

A served request can name a web-link (http/https) image, video or audio file that the engine
downloads into memory, and workloads run without a memory limit. The platform owns one cap,
``CAP_MIB``, and renders it into every workload's environment (``VONK_MEDIA_URL_MAX_BYTES``,
``VLLM_MAX_MEDIA_DOWNLOAD_SIZE_MB``). Judged on the diff given with ``--diff FILE|-`` (or
``--base REV``):

* An adapter Dockerfile the diff adds or changes, built by a recipe whose engine is in
  ``STEPS``, runs that engine's shared step in its final stage (a ``RUN`` naming it), placed
  in its build context from ``adapters/_shared/<hash>-<step>`` (the ``shared`` map of
  ``adapter-sources.json``). ``add_steps`` adds it; the refresh calls it on its own edits.
* A recipe whose Dockerfile the diff adds or changes sets no media size knob above the cap
  anywhere in its runtime arguments, environment or option choices.
* No added line of a recipe or adapter file sets a media size knob above the cap (in the
  knob's unit; a value that is not a number counts as above). Environment names are judged
  in adapter files only: the platform refuses them in a recipe's environment. The shared
  steps read the platform's values and are the one owner; a verbatim creator copy is the
  creator's (``recipe_tooling.verbatim_copies``).

Untouched Dockerfiles and lines are never judged. There is no count and no allowlist.
"""

from __future__ import annotations

import argparse
import re
import shutil
from pathlib import Path

from recipe_tooling import adapter_mirror, adapter_sources
from recipe_tooling.added_lines import git_diff, parse_added, read_diff
from recipe_tooling.paths import REPO_ROOT
from recipe_tooling.qualification.documents import recipe
from recipe_tooling.verbatim_copies import verbatim_copy
from vonk_forge_contracts.recipe import RecipeDefinition

ROOT = REPO_ROOT

#: The shared step each media-fetching engine's image runs.
STEPS = {"vllm": "cap-vllm-media.py", "tensorrt-llm": "cap-trtllm-media.py"}
#: The platform's media download cap: the one value the knob rules compare with.
CAP_MIB = 256
MIB = 1024 * 1024
FLAGS = r"media[-_]url[-_]max[-_]file[-_]size[-_]mb|video[-_]max[-_]bytes|media[-_]max[-_]bytes"
ENVIRONMENT = r"VLLM_MAX_MEDIA_\w+|SMG_\w*_MAX_INPUT_BYTES|VONK_MEDIA_URL_MAX_BYTES"
RECIPE_KNOB = re.compile(FLAGS, re.IGNORECASE)
ADAPTER_KNOB = re.compile(f"{FLAGS}|{ENVIRONMENT}", re.IGNORECASE)
INLINE_VALUE = re.compile(r"""["']?\s*[=:,]?\s*["']?\s*(\d+)\b""")
JSON_VALUE = re.compile(r'"value":\s*"?(\d+)\b')
FROM = re.compile(r"^FROM\s", re.MULTILINE)
USER = re.compile(r"^USER\s", re.MULTILINE)
#: A line that only opens or closes a JSON value sets nothing (`}` becoming `},`).
BRACES = frozenset({"{", "}", "[", "]"})
KNOB_ADVICE = (
    f"a media size knob above the platform cap of {CAP_MIB} MiB; drop it, the platform "
    "owns the cap (docs/recipe-authoring.md, media downloads)"
)


def over_cap(name: str, value: object) -> bool:
    """A knob value above the cap in the knob's unit (MiB for ``*mb``), or not a number."""
    number = re.fullmatch(r"\s*(\d+)\s*", str(value))
    limit = CAP_MIB if name.lower().endswith("mb") else CAP_MIB * MIB
    return number is None or int(number[1]) > limit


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
        knob = RECIPE_KNOB if name.startswith("recipes/") else ADAPTER_KNOB
        settings = dict(
            setting(rows, number, name)
            for number in lines
            if number <= len(rows)
            and rows[number - 1].strip().rstrip(",") not in BRACES
        )
        problems.extend(
            f"{name}:{first}: {KNOB_ADVICE}"
            for first, text in sorted(settings.items())
            if any(
                over_cap(found[0], value(text, found, name))
                for found in knob.finditer(text)
            )
        )
    return problems


def value(text: str, found: re.Match[str], name: str) -> str | None:
    """The value a knob is set to: in JSON its object's ``"value"``, else what follows it."""
    number = (
        JSON_VALUE.search(text)
        if name.endswith(".json")
        else INLINE_VALUE.match(text, found.end())
    )
    return number[1] if number else None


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


def final_stage(dockerfile: str) -> str:
    text = re.sub(r"\\[ \t]*\n", " ", dockerfile)  # join continuations
    starts = list(FROM.finditer(text))
    return text[starts[-1].start() :] if starts else text


def runs_step(dockerfile: str, step: str) -> bool:
    """The final stage has a ``RUN`` that names ``step``."""
    pattern = rf"^RUN\s.*\b{re.escape(step)}\b"
    return re.search(pattern, final_stage(dockerfile), re.MULTILINE) is not None


def with_step(dockerfile: str, step: str) -> str:
    """``dockerfile`` running ``step`` in its final stage, before its last ``USER`` (the
    step writes into the engine's install) or at its end."""
    lines = f"COPY {step} /tmp/{step}\nRUN python3 /tmp/{step} && rm /tmp/{step}\n"
    users = list(USER.finditer(dockerfile, list(FROM.finditer(dockerfile))[-1].start()))
    if not users:
        return dockerfile.rstrip("\n") + "\n\n" + lines
    at = users[-1].start()
    return dockerfile[:at] + lines + "\n" + dockerfile[at:]


def shared_steps(root: Path, step: str) -> list[str]:
    """The committed shared copies of ``step`` (each named by its content hash)."""
    return [
        path.relative_to(root).as_posix()
        for path in sorted((root / adapter_sources.SHARED).glob(f"*-{step}"))
    ]


def placed(root: Path, step: str, context: str) -> bool:
    shared = adapter_sources.load(root).shared
    return any(
        f"{context}/{step}" in shared.get(source, ())
        for source in shared_steps(root, step)
    )


def changed_recipes(
    root: Path, dockerfiles: set[str]
) -> list[tuple[str, RecipeDefinition]]:
    found = []
    for path in sorted((root / "recipes").glob("*.json")):
        definition = recipe(path.stem, root)
        if definition.execution.build.dockerfile in dockerfiles:
            found.append((path.name, definition))
    return found


def runtime_knobs(name: str, definition: RecipeDefinition) -> list[str]:
    settings: list[tuple[str, object]] = [
        (argument.name, argument.value) for argument in definition.runtime.arguments
    ]
    settings += [(entry.name, entry.value) for entry in definition.runtime.environment]
    for option in definition.options:
        for choice in option.choices:
            settings += [(argument.name, argument.value) for argument in choice.args]
            settings += list(choice.env.items())
    return [
        f"recipes/{name}: {knob}={setting!r}: {KNOB_ADVICE}"
        for knob, setting in settings
        if ADAPTER_KNOB.fullmatch(knob) and over_cap(knob, setting)
    ]


def changed_images(root: Path, dockerfiles: set[str]) -> list[str]:
    problems: list[str] = []
    for name, definition in changed_recipes(root, dockerfiles):
        problems.extend(runtime_knobs(name, definition))
        step = STEPS.get(definition.runtime.engine)
        build = definition.execution.build
        if step is None:
            continue
        text = (root / build.dockerfile).read_text(encoding="utf-8")
        if not (placed(root, step, build.context.path) and runs_step(text, step)):
            problems.append(
                f"{build.dockerfile}: {name} ({definition.runtime.engine}) must run "
                f"the shared {step} in its final stage, placed in "
                f"{build.context.path}/ from adapters/_shared/ "
                "(docs/recipe-authoring.md, media downloads)"
            )
    return sorted(set(problems))


def add_steps(root: Path, dockerfiles: set[str]) -> None:
    """Give each vLLM or TensorRT-LLM image among ``dockerfiles`` its shared cap step: the
    context copy, its ``shared`` entry and the final-stage ``COPY`` and ``RUN``."""
    images = {name for name in dockerfiles if is_dockerfile(name)}
    for _, definition in changed_recipes(root, images) if images else []:
        step = STEPS.get(definition.runtime.engine)
        build = definition.execution.build
        shared = shared_steps(root, step) if step else []
        if step is None or len(shared) != 1:
            continue
        target = f"{build.context.path}/{step}"
        if not placed(root, step, build.context.path):
            shutil.copy2(root / shared[0], root / target)
            adapter_mirror.share(shared[0], [target], root=root)
        dockerfile = root / build.dockerfile
        text = dockerfile.read_text(encoding="utf-8")
        if not runs_step(text, step):
            dockerfile.write_text(with_step(text, step), encoding="utf-8")


def check(root: Path, diff: str) -> list[str]:
    added = parse_added(diff, judged)
    dockerfiles = {
        name for name, lines in added.items() if lines and is_dockerfile(name)
    }
    problems = knob_lines(root, added)
    if dockerfiles:
        problems.extend(changed_images(root, dockerfiles))
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--diff", help="unified -U0 diff to judge: a file, or - for stdin"
    )
    source.add_argument(
        "--base", help="diff the working tree against the merge base with REV"
    )
    parser.add_argument("--root", type=Path, default=ROOT)
    arguments = parser.parse_args(argv)
    diff = (
        read_diff(arguments.diff)
        if arguments.diff is not None
        else git_diff(arguments.root, arguments.base)
    )
    problems = check(arguments.root, diff)
    print("\n".join(problems))
    return 1 if problems else 0

"""Reject a changed vLLM or TensorRT-LLM image that does not run its shared media cap step.

A served request can name a web-link (http/https) image, video or audio file that the engine
downloads into memory, and workloads run without a memory limit. The step caps that download
at the platform's value (``docs/recipe-authoring.md``, media downloads).

An adapter Dockerfile the diff given with ``--diff FILE|-`` (or ``--base REV``) adds or
changes, built by a recipe whose engine is in ``STEPS``, runs that engine's step in its final
stage (a ``RUN`` naming it), and its build context holds the step with the bytes of the
one ``adapters/_shared/<hash>-<step>`` version (a corrected step replaces the old one).
``add_steps`` adds or refreshes it; the refresh calls it on its own edits and touches only
that recipe's context. Untouched Dockerfiles are never judged; there is no allowlist.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
from pathlib import Path

from recipe_tooling import adapter_sources
from recipe_tooling.added_lines import git_diff, parse_added, read_diff
from recipe_tooling.paths import REPO_ROOT
from recipe_tooling.qualification.documents import recipe
from recipe_tooling.vendored_upstream import MANIFEST
from vonk_forge_contracts.recipe import RecipeDefinition

ROOT = REPO_ROOT

#: The shared step each media-fetching engine's image runs.
STEPS = {"vllm": "cap-vllm-media.py", "tensorrt-llm": "cap-trtllm-media.py"}
FROM = re.compile(r"^FROM\s", re.MULTILINE)
USER = re.compile(r"^USER\s", re.MULTILINE)


def is_dockerfile(name: str) -> bool:
    return name.startswith("adapters/") and "Dockerfile" in Path(name).name


def runs_step(dockerfile: str, step: str) -> bool:
    """The final stage has a ``RUN`` that names ``step``."""
    text = re.sub(r"\\[ \t]*\n", " ", dockerfile)  # join continuations
    starts = list(FROM.finditer(text))
    final = text[starts[-1].start() :] if starts else text
    return re.search(rf"^RUN\s.*\b{re.escape(step)}\b", final, re.MULTILINE) is not None


def with_step(dockerfile: str, step: str) -> str:
    """``dockerfile`` running ``step`` in its final stage, before its last ``USER`` (the
    step writes into the engine's install) or at its end."""
    lines = f"COPY {step} /tmp/{step}\nRUN python3 /tmp/{step} && rm /tmp/{step}\n"
    users = list(USER.finditer(dockerfile, list(FROM.finditer(dockerfile))[-1].start()))
    if not users:
        return dockerfile.rstrip("\n") + "\n\n" + lines
    at = users[-1].start()
    return dockerfile[:at] + lines + "\n" + dockerfile[at:]


def version(root: Path, step: str) -> Path | None:
    """The one committed version of ``step`` (named by its content hash); ``None`` when
    there is not exactly one."""
    found = sorted((root / adapter_sources.SHARED).glob(f"*-{step}"))
    return found[0] if len(found) == 1 else None


def holds_step(root: Path, step: str, context: str) -> bool:
    copy, current = root / context / step, version(root, step)
    return (
        current is not None
        and copy.is_file()
        and copy.read_bytes() == current.read_bytes()
    )


def changed_recipes(
    root: Path, dockerfiles: set[str]
) -> list[tuple[str, RecipeDefinition, str]]:
    """Each vLLM or TensorRT-LLM recipe built from ``dockerfiles``, with its step."""
    found = []
    for path in sorted((root / "recipes").glob("*.json")):
        definition = recipe(path.stem, root)
        step = STEPS.get(definition.runtime.engine)
        if step and definition.execution.build.dockerfile in dockerfiles:
            found.append((path.name, definition, step))
    return found


def add_steps(root: Path, dockerfiles: set[str]) -> None:
    """Give each vLLM or TensorRT-LLM image among ``dockerfiles`` its cap step: a plain copy
    of the shared version in its context (listed under ``ours`` when the context vendors
    upstream files) and the final-stage ``COPY`` and ``RUN``."""
    images = {name for name in dockerfiles if is_dockerfile(name)}
    for _, definition, step in changed_recipes(root, images) if images else []:
        build = definition.execution.build
        current = version(root, step)
        if current is None:
            continue  # check names it
        if not holds_step(root, step, build.context.path):
            shutil.copy2(current, root / build.context.path / step)
        manifest = root / build.context.path / MANIFEST
        document = (
            json.loads(manifest.read_text(encoding="utf-8"))
            if manifest.is_file()
            else {}
        )
        # A manifest that only says where the kit declares its pins vendors nothing.
        if set(document) - {"kit"} and step not in document.get("ours", []):
            document.setdefault("ours", []).append(step)
            manifest.write_text(
                json.dumps(document, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
        dockerfile = root / build.dockerfile
        text = dockerfile.read_text(encoding="utf-8")
        if not runs_step(text, step):
            dockerfile.write_text(with_step(text, step), encoding="utf-8")


def check(root: Path, diff: str) -> list[str]:
    added = parse_added(diff, is_dockerfile)
    dockerfiles = {
        name for name, lines in added.items() if lines and is_dockerfile(name)
    }
    problems = [
        f"adapters/_shared must hold exactly one version of {step} (*-{step})"
        for step in STEPS.values()
        if version(root, step) is None
    ]
    for name, definition, step in (
        changed_recipes(root, dockerfiles) if dockerfiles else []
    ):
        build = definition.execution.build
        text = (root / build.dockerfile).read_text(encoding="utf-8")
        if not (holds_step(root, step, build.context.path) and runs_step(text, step)):
            problems.append(
                f"{build.dockerfile}: {name} ({definition.runtime.engine}) must run "
                f"{step} in its final stage, a copy of the one adapters/_shared/*-{step} in "
                f"{build.context.path}/ (docs/recipe-authoring.md, media downloads)"
            )
    return sorted(set(problems))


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

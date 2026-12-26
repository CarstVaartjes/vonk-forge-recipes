"""Reject an added NGC-image entrypoint launcher that does not start with a shell shebang.

NVIDIA's NGC images (``nvcr.io/nvidia/{vllm,pytorch,tensorrt-llm}``) set
``BASH_ENV=/etc/bash.bashrc``, which sources ``/etc/shinit_v2``: that script switches to
the image's bundled CUDA compat driver, and ``/usr/bin/sh`` is NVIDIA's wrapper that execs
bash. A launcher whose first line is ``#!/bin/sh`` or ``#!/bin/bash`` therefore runs on the
compat driver. A non-shell launcher (``#!/usr/bin/env python3``, a Python ``execv``) skips
it and runs on the host's older driver, where the image's newer PTX fails with
``cudaErrorUnsupportedPtxVersion``.

For every recipe whose Dockerfile's final stage is such an image, the file installed as
``runtime.entrypoint[0]`` is judged when the diff given with ``--diff FILE|-`` adds the
line that decides it: the launcher's first line, a ``FROM``, or a Dockerfile line that
names the launcher. Any other edit leaves a launcher that ran as it ran. There is no count
and no allowlist.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

from recipe_tooling.added_lines import parse_added, read_diff
from recipe_tooling.build_context import copied_context_sources
from recipe_tooling.dockerfile import base_images
from recipe_tooling.paths import REPO_ROOT
from recipe_tooling.qualification.documents import recipe

ROOT = REPO_ROOT

NGC = re.compile(
    r"^nvcr\.io/nvidia/(?:vllm|pytorch|tensorrt-llm)(?:/[\w.-]+)*(?:[:@]|$)"
)
SHELLS = ("#!/bin/sh", "#!/bin/bash")
ADVICE = (
    "an NGC image's entrypoint must be a shell script (#!/bin/sh or #!/bin/bash) so "
    "BASH_ENV/shinit_v2 selects the image's CUDA compat driver"
)


def judged(name: str) -> bool:
    return name.startswith("adapters/")


def is_shell(launcher: Path) -> bool:
    with launcher.open(encoding="utf-8", errors="replace") as handle:
        first = handle.readline().split()
    return bool(first) and first[0] in SHELLS


def decides(root: Path, changed: dict[str, set[int]], build: str, source: str) -> bool:
    """Whether the change decides how ``source``, installed by Dockerfile ``build``, starts."""
    if 1 in changed.get(source, ()):
        return True
    text = (root / build).read_text(encoding="utf-8")
    lines, added = text.splitlines(), changed.get(build, set())
    return any(base.line in added for base in base_images(text)) or any(
        Path(source).name in lines[number - 1] for number in added
    )


def check(root: Path, diff: str) -> list[str]:
    changed = parse_added(diff, judged)
    if not changed:
        return []
    problems: list[str] = []
    for path in sorted((root / "recipes").glob("*.json")):
        definition = recipe(path.stem, root)
        build = definition.execution.build
        bases = base_images((root / build.dockerfile).read_text(encoding="utf-8"))
        if not bases or not NGC.match(bases[-1].image):
            continue
        sources = copied_context_sources(
            build.context.path,
            build.dockerfile,
            definition.runtime.entrypoint[0],
            root,
        )
        problems.extend(
            f"{source}: {path.name}: {ADVICE}"
            for source in sources
            if not is_shell(root / source)
            and decides(root, changed, build.dockerfile, source)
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

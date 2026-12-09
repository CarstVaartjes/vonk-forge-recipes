"""Rules every recipe image keeps, read from its Dockerfile and build context.

Parameterized over the Dockerfiles the catalog's recipes build, so a new recipe image
is covered without naming it here.
"""

from __future__ import annotations

import re
from collections import defaultdict
from functools import cache
from pathlib import Path

import pytest
from documents import shipped_recipes
from repo_root import ROOT

from vonk_forge_contracts.recipe import RecipeBuildDefinition

URL_HOST = re.compile(r"https?://([A-Za-z0-9.-]+)")
INSTALL = re.compile(r"\b(?:pip3?|-m pip|uv pip)\s+install\b")
# A write whose target is vLLM's console script: a redirect, tee, or a cp/mv/install/ln/COPY
# whose last argument it is.
VLLM_SCRIPT_WRITE = re.compile(
    r"(?:>>?|\btee(?:\s+-a)?)\s*/usr/local/bin/vllm\b"
    r"|\b(?:cp|mv|install|ln|COPY)\b[^&|;]*\s/usr/local/bin/vllm\s*(?:$|&&|;|\|\|)"
)
# Observed failures: these builds once shipped a CUDA extension without a Spark kernel (diso
# built CPU-only without FORCE_CUDA; flash-attn for another arch). Each build proves its kernel.
SPARK_KERNEL_PROOFS = {
    "adapters/three-d/triposg/Dockerfile": "diso",
    "adapters/three-d/skintokens/Dockerfile": "flash_attn_2_cuda",
}


@cache
def _builds() -> dict[str, list[RecipeBuildDefinition]]:
    """Each recipe Dockerfile and the builds (one per recipe) that use it."""
    builds: dict[str, list[RecipeBuildDefinition]] = defaultdict(list)
    for definition in shipped_recipes().values():
        build = definition.execution.build
        builds[build.dockerfile].append(build)
    return dict(builds)


def _instructions(dockerfile: str) -> list[str]:
    """The Dockerfile's instructions, comments dropped and continuations joined."""
    text = (ROOT / dockerfile).read_text(encoding="utf-8")
    lines = [line for line in text.splitlines() if not line.lstrip().startswith("#")]
    return re.sub(r"\\\n", " ", "\n".join(lines)).splitlines()


@pytest.mark.parametrize("dockerfile", sorted(_builds()))
def test_the_runtime_stage_runs_as_the_unprivileged_user(dockerfile: str) -> None:
    final_stage: list[str] = []
    for line in _instructions(dockerfile):
        if re.match(r"\s*FROM\s", line, re.IGNORECASE):
            final_stage = []
        final_stage.append(line)
    users = [
        line.split()[1]
        for line in final_stage
        if re.match(r"\s*USER\s", line, re.IGNORECASE)
    ]
    assert users, f"{dockerfile} runs its final stage as root"
    assert users[-1] == "10001:10001"


def _hash_locks() -> list[tuple[str, str]]:
    """(Dockerfile, lock file) for every hash-locked file a Dockerfile names."""
    found: list[tuple[str, str]] = []
    for dockerfile, builds in sorted(_builds().items()):
        text = "\n".join(_instructions(dockerfile))
        for path in sorted((ROOT / builds[0].context.path).rglob("*")):
            if path.suffix not in {".lock", ".txt"} or not path.is_file():
                continue
            if path.name in text and "--hash=sha256:" in path.read_text("utf-8"):
                found.append((dockerfile, path.relative_to(ROOT).as_posix()))
    return found


def _url_hosts(lock: str) -> set[str]:
    """The hosts a lock file downloads a pinned wheel from (comments do not fetch)."""
    lines = (ROOT / lock).read_text("utf-8").splitlines()
    return {
        host
        for line in lines
        if not line.lstrip().startswith("#")
        for host in URL_HOST.findall(line)
    }


def test_images_install_hash_locked_files() -> None:
    assert _hash_locks()


@pytest.mark.parametrize(("dockerfile", "lock"), _hash_locks())
def test_a_hash_locked_file_is_installed_with_its_hashes(
    dockerfile: str, lock: str
) -> None:
    commands = [
        command
        for line in _instructions(dockerfile)
        for command in re.split(r"&&|;|\|\|", line)
        if Path(lock).name in command and INSTALL.search(command)
    ]
    assert commands, f"{dockerfile} copies {lock} but never installs it"
    for command in commands:
        assert "--require-hashes" in command, command


def _url_locks() -> list[tuple[str, str]]:
    return [
        (dockerfile, lock) for dockerfile, lock in _hash_locks() if _url_hosts(lock)
    ]


def test_hash_locked_files_name_download_urls() -> None:
    assert _url_locks()


@pytest.mark.parametrize(("dockerfile", "lock"), _url_locks())
def test_a_hash_locked_download_host_is_a_declared_build_host(
    dockerfile: str, lock: str
) -> None:
    for build in _builds()[dockerfile]:
        assert _url_hosts(lock) <= set(build.network.hosts)


def test_no_image_rewrites_the_vllm_console_script() -> None:
    """vLLM starts its engine with spawn; a rewritten script without a __main__ guard re-runs
    in the child (sparkinfer, observed). Creator wrappers choose the venv via VLLM_PYTHON."""
    offenders = [
        f"{dockerfile}: {line.strip()[:120]}"
        for dockerfile in sorted(_builds())
        for line in _instructions(dockerfile)
        if VLLM_SCRIPT_WRITE.search(line)
    ]
    assert not offenders


@pytest.mark.parametrize("dockerfile", sorted(SPARK_KERNEL_PROOFS))
def test_a_cuda_extension_build_proves_its_spark_kernel(dockerfile: str) -> None:
    extension = SPARK_KERNEL_PROOFS[dockerfile]
    assert dockerfile in _builds()  # still a shipped image
    assert any(
        line.lstrip().startswith("RUN")
        and "cuobjdump --list-elf" in line
        and extension in line
        and re.search(r"sm_12(?:1|\[01\])", line)
        for line in _instructions(dockerfile)
    )

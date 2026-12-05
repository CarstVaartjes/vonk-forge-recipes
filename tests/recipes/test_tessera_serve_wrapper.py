"""KindlingAI's tessera wrapper maps the platform's arguments and placement onto tesserax's flags.

It also binds each recipe to its vendored creator recipe.toml: the recipe names the kit
recipe, the build context vendors the recipe.toml of that name, and its ``[weights] hf`` pin
is the Model the recipe mounts (the kit declares no image, so the tessera recipes carry no kit
lock that would check this). Every tessera adapter ships the same wrapper.
"""

import os
import re
import subprocess
import tomllib
from pathlib import Path, PurePosixPath

import pytest
from documents import model, recipe
from repo_root import ROOT

from vonk_forge_contracts import RecipeDefinition
from vonk_forge_contracts.model import ModelSource

ADAPTER = ROOT / "adapters/llm/kindlingai-tessera"
IMAGE_RECIPES = PurePosixPath("/opt/vonk/tessera/examples/recipes")
FAKE_TESSERAX = """#!/bin/bash
printf '%s\\n' "$@" > "$ARGV"
"""
SERVE = [
    "--recipe",
    "hy4-flash",
    "--profile",
    "gb10x2",
    "--host",
    "0.0.0.0",
    "--port",
    "8080",
    "--max-model-len",
    "1048576",
    "--slots",
    "11",
    "--served-model-name",
    "hy4-flash",
]


def tessera_recipes() -> list[RecipeDefinition]:
    documents = (recipe(path.stem) for path in sorted(ROOT.glob("recipes/*.json")))
    return [d for d in documents if d.runtime.engine == "tessera"]


@pytest.fixture
def run(tmp_path: Path):
    script = (ADAPTER / "tessera-serve").read_text()
    script = script.replace("/opt/vonk/tessera", str(ADAPTER.relative_to(ROOT)))
    wrapper = tmp_path / "tessera-serve"
    wrapper.write_text(script)
    wrapper.chmod(0o755)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "tesserax").write_text(FAKE_TESSERAX)
    (bin_dir / "tesserax").chmod(0o755)

    def call(env: dict[str, str], *args: str):
        argv = tmp_path / "argv"
        argv.unlink(missing_ok=True)
        done = subprocess.run(
            [str(wrapper), *args],
            cwd=ROOT,
            env={
                "PATH": f"{bin_dir}:{os.environ['PATH']}",
                "ARGV": str(argv),
                "HOME": str(tmp_path / "home"),
                "TESSERA_KERNEL_CACHE": str(tmp_path / "kernels"),
                **env,
            },
            capture_output=True,
            text=True,
            check=False,
        )
        return done, (argv.read_text().splitlines() if argv.exists() else None)

    return call


def placement(world: int, rank: int, hca: str) -> dict[str, str]:
    return {
        "VONK_RANK": str(rank),
        "VONK_WORLD_SIZE": str(world),
        "VONK_PEER_ADDRS": ",".join(f"10.9.0.{i + 1}" for i in range(world)),
        "VONK_MASTER_PORT": "29555",
        "NCCL_IB_HCA": hca,
    }


def test_one_spark_serves_the_vendored_recipe_on_the_mounted_model(run):
    done, argv = run({}, *SERVE)
    assert done.returncode == 0, done.stderr
    assert argv == [
        "--recipe",
        "adapters/llm/kindlingai-tessera/examples/recipes/hy4-flash",
        "--profile",
        "gb10x2",
        "--model",
        "/models/target",
        "serve",
        *SERVE[4:],
    ]


@pytest.mark.parametrize(
    ("hca", "verbs"),
    [
        ("=rocep1s0f1:1,roceP2p1s0f1:1", "rocep1s0f1,roceP2p1s0f1"),
        ("=rocep1s0f1:1", "rocep1s0f1"),
    ],
)
def test_ranks_get_peers_at_the_master_port_and_the_platform_devices(run, hca, verbs):
    done, argv = run(placement(2, 1, hca), *SERVE)
    assert done.returncode == 0, done.stderr
    assert argv is not None
    tail = argv[argv.index("--rank") :]
    # tessera reads ":n" after a device as a GID index, never a port
    assert tail == [
        "--rank",
        "1",
        "--peers",
        "10.9.0.1:29555,10.9.0.2:29555",
        "--verbs",
        verbs,
    ]


@pytest.mark.parametrize("hca", [None, ""])
def test_ranks_without_a_device_list_stop_before_tesserax(run, hca):
    env = placement(2, 0, hca or "")
    if hca is None:
        del env["NCCL_IB_HCA"]
    done, argv = run(env, *SERVE)
    assert done.returncode != 0
    assert argv is None


@pytest.mark.parametrize(
    "args",
    [
        ["--recipe", "../x"],
        [*SERVE, "--tp", "2"],
        ["--recipe", "hy4-flash", "--profile", "../x"],
    ],
)
def test_unknown_input_is_refused(run, args):
    done, argv = run({}, *args)
    assert done.returncode == 2
    assert argv is None


def installed_paths(context: Path, file: Path) -> set[PurePosixPath]:
    """Where the context's Dockerfile COPY lines put ``file`` in the image."""
    relative = PurePosixPath(file.relative_to(context).as_posix())
    paths = set()
    for line in (context / "Dockerfile").read_text().splitlines():
        words = [w for w in line.split() if not w.startswith("--")]
        if len(words) != 3 or words[0] != "COPY":
            continue
        source, target = PurePosixPath(words[1]), PurePosixPath(words[2])
        if relative == source:
            paths.add(target)
        elif source in relative.parents:
            paths.add(target / relative.relative_to(source))
    return paths


def tessera_adapters() -> list[Path]:
    return sorted({ROOT / r.execution.build.context.path for r in tessera_recipes()})


@pytest.mark.parametrize("context", tessera_adapters(), ids=lambda p: p.name)
def test_every_tessera_adapter_ships_the_same_wrapper(context):
    assert (context / "tessera-serve").read_bytes() == (
        ADAPTER / "tessera-serve"
    ).read_bytes()


@pytest.mark.parametrize("document", tessera_recipes(), ids=lambda r: r.identity.slug)
def test_each_recipe_mounts_the_model_its_creator_recipe_pins(document):
    arguments = {a.name: a.value for a in document.runtime.arguments}
    context = ROOT / document.execution.build.context.path
    named = [
        path
        for path in sorted(context.rglob("recipe.toml"))
        if tomllib.loads(path.read_text())["name"] == arguments["recipe"]
    ]
    (kit_file,) = named
    # The wrapper reads IMAGE_RECIPES/<name>/recipe.toml: the Dockerfile installs it there.
    assert IMAGE_RECIPES / str(arguments["recipe"]) / "recipe.toml" in installed_paths(
        context, kit_file
    )
    pinned = tomllib.loads(kit_file.read_text())
    # A recipe that names a profile runs that [profile.NAME] of the creator's recipe.toml.
    if "profile" in arguments:
        assert arguments["profile"] in pinned["profile"]
    repo, revision = pinned["weights"]["hf"].split("@")
    (selection,) = document.models
    source = model(selection.model.slug).source
    assert isinstance(source, ModelSource)
    assert re.fullmatch(r"[0-9a-f]{40}", revision)
    assert str(source.repository) == f"https://huggingface.co/{repo}"
    assert source.revision == revision

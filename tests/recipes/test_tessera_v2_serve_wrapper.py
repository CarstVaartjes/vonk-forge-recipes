"""KindlingAI's v2 tessera wrapper renders the selection a recipe pins and serves it.

A recipe whose adapter vendors a KindlingAI v2 model definition (``successor`` in its
``vendored-upstream.json``) names the installed definition, its variant and every component's
rung; the wrapper has tesserax render that selection and serves the render with the recipe's
own numbers. Each launch (the base and every option choice) runs a selection its adapter
declares, and a KV launch passes every KV number, so the render's own never apply.
"""

import json
import os
import shlex
import subprocess
from collections.abc import Mapping
from functools import partial
from pathlib import Path

import pytest
from documents import model, recipe
from repo_root import ROOT
from test_tessera_serve_wrapper import launches, placement, runs_v2, tessera_recipes

from recipe_tooling import kindling_v2, tessera_wrapper, vendored_kit_recipe
from recipe_tooling.build_context import adapter_dockerfiles
from vonk_forge_contracts import RecipeDefinition
from vonk_forge_contracts.model import ModelSource

WRAPPER = ROOT / tessera_wrapper.TOML_WRAPPER
# The same wrapper, whose render also names the Spark's architecture (``--arch sm_121``).
ARCH_WRAPPER = ROOT / tessera_wrapper.TOML_ARCH_WRAPPER
ARCH = ["--arch", "sm_121"]
# Reads the one-variant model.json that tesserax renders from 0.8.21 (a recipe.toml before); names the architecture.
JSON_WRAPPER = ROOT / tessera_wrapper.JSON_WRAPPER
# Records each call; the render (the `recipe` subcommand) prints $RENDER.
FAKE_TESSERAX = """#!/bin/bash
if printf '%s\\n' "$@" | grep -qx recipe; then
  printf '%s\\n' "$@" > "$ARGV.render"
  cat "$RENDER"
  exit 0
fi
printf '%s\\n' "$@" > "$ARGV"
"""
RENDER = (
    "# class: gb10\n# variant: k4 (only)\n# components: drafter=none, ple=bf16\n"
    f'name = "m"\n\n[weights]\nhf = "o/m@{"a" * 40}"\n\n[serve]\ntask = "generate"\n'
)
HF = f"o/m@{'a' * 40}"


def json_render(extra: dict[str, str] | None = None, **serve: object) -> str:
    """The k4 selection as tesserax 0.8.21 prints it (``model_json``, frontend/recipe/src/profile.rs)."""
    weights = {"hf": HF} | ({"extra": extra} if extra else {})
    variant = {"name": "k4", "note": "Resolved for gb10.", "weights": weights}
    variant["serve"] = {"task": "generate", **serve}
    head = {"id": "m", "title": "m", "workload": "llm", "default_model_name": "m"}
    document = {"schema": "2.0.1", "kind": "model", "model": head}
    return json.dumps(document | {"variants": [variant]}, indent=2) + "\n"


SELECTION = [
    "--recipe",
    "kit",
    "--variant",
    "k4",
    "--components",
    "ple=bf16,drafter=none",
]
NUMBERS = [
    "--max-model-len",
    "1048576",
    "--slots",
    "8",
    "--kv-dtype",
    "fp8",
    "--kv-cache-tokens",
    "4194304",
    "--served-model-name",
    "m",
]


def v2_recipes() -> list[RecipeDefinition]:
    return [d for d in tessera_recipes() if runs_v2(d)]


def definition_recipes() -> list[RecipeDefinition]:
    """Every recipe whose adapter runs a v2 definition, whatever engine word it has (a job runs one too)."""
    documents = (recipe(path.stem) for path in sorted(ROOT.glob("recipes/*.json")))
    return [d for d in documents if runs_v2(d)]


def allowed_wrappers(document: RecipeDefinition) -> tuple[Path, ...]:
    """The wrappers a recipe's placement and Tessera release allow.

    From 0.8.15 tesserax gives a described machine no architecture of its own. The creator's
    per-rank sizes are filed under one, so a render for two or more Sparks must name it.
    Everywhere else naming it is allowed, never wrong: every Spark is that architecture.
    From 0.8.21 tesserax renders a model.json, which only the JSON wrapper reads.
    """
    if tessera_wrapper.prints_json(document.release.version):
        return (JSON_WRAPPER,)
    release = tuple(map(int, document.release.version.split(".")))
    if document.topology.node_count > 1 and release >= (0, 8, 15):
        return (ARCH_WRAPPER,)
    return (WRAPPER, ARCH_WRAPPER)


@pytest.fixture(
    params=[WRAPPER, ARCH_WRAPPER, JSON_WRAPPER], ids=["no arch", "arch", "json"]
)
def wrapper_file(request: pytest.FixtureRequest) -> Path:
    return request.param


@pytest.fixture
def run(tmp_path: Path, wrapper_file: Path):
    default_render = json_render() if wrapper_file == JSON_WRAPPER else RENDER
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "tesserax").write_text(FAKE_TESSERAX)
    (bin_dir / "tesserax").chmod(0o755)
    image = tmp_path / "image"
    (image / "examples/recipes/kit").mkdir(parents=True)
    (image / "examples/recipes/kit/model.json").write_text("{}")

    def call(env: dict[str, str], *args: str, render: str = default_render):
        script = wrapper_file.read_text().replace("/opt/vonk/tessera", str(image))
        script = script.replace("mounts=/models", f"mounts={tmp_path / 'mounts'}")
        wrapper = tmp_path / "tessera-serve"
        wrapper.write_text(script)
        wrapper.chmod(0o755)
        (tmp_path / "render").write_text(render)
        argv = tmp_path / "argv"
        for path in (argv, tmp_path / "argv.render"):
            path.unlink(missing_ok=True)
        done = subprocess.run(
            [str(wrapper), *args],
            env={
                "PATH": f"{bin_dir}:{os.environ['PATH']}",
                "ARGV": str(argv),
                "RENDER": str(tmp_path / "render"),
                "HOME": str(tmp_path / "home"),
                "TESSERA_KERNEL_CACHE": str(tmp_path / "kernels"),
                **env,
            },
            capture_output=True,
            text=True,
            check=False,
        )
        read = {
            name: path.read_text().splitlines() if path.exists() else None
            for name, path in (("render", tmp_path / "argv.render"), ("serve", argv))
        }
        return done, read["render"], read["serve"]

    return call


def test_the_selection_is_rendered_and_served_with_the_recipes_numbers(
    run, tmp_path, wrapper_file
):
    done, render, serve = run({}, *SELECTION, *NUMBERS)
    assert done.returncode == 0, done.stderr
    assert render == [
        "--recipe",
        str(tmp_path / "image/examples/recipes/kit"),
        "--variant",
        "k4",
        "--component",
        "ple=bf16",
        "--component",
        "drafter=none",
        "recipe",
        "--vram-gib",
        "1024",
        "--host-gib",
        "1024",
        *(ARCH if wrapper_file != WRAPPER else []),
    ]
    rendered = tmp_path / "home/.cache/vonk-tessera/kit"
    if wrapper_file == JSON_WRAPPER:
        assert (rendered / "model.json").read_text() == json_render()
    else:
        assert (rendered / "recipe.toml").read_text() == RENDER
    assert serve == [
        "--recipe",
        str(rendered),
        "--model",
        "/models/target",
        "serve",
        *NUMBERS,
    ]


def test_ranks_render_for_their_placement(run):
    done, render, serve = run(placement(2, 1, "=rocep1s0f1:1"), *SELECTION)
    assert done.returncode == 0, done.stderr
    assert render is not None
    assert serve is not None
    assert render[-4:] == ["--gpus", "2", "--fabric", "mesh"]
    assert serve[-6:-4] == ["--rank", "1"]


toml_wrappers = pytest.mark.parametrize(
    "wrapper_file", [WRAPPER, ARCH_WRAPPER], ids=["no arch", "arch"]
)
json_wrapper = pytest.mark.parametrize("wrapper_file", [JSON_WRAPPER], ids=["json"])


@toml_wrappers
@pytest.mark.parametrize(
    "render",
    [
        RENDER.replace("variant: k4", "variant: bit2"),
        RENDER.replace("ple=bf16", "ple=nf4_row"),
        RENDER.replace("# components: drafter=none, ple=bf16\n", ""),
    ],
    ids=["another variant", "another rung", "no components"],
)
def test_a_render_of_another_selection_stops_before_serving(run, render):
    done, _, serve = run({}, *SELECTION, render=render)
    assert done.returncode == 2
    assert serve is None


@pytest.mark.parametrize(
    "args",
    [
        ["--recipe", "kit"],
        ["--recipe", "kit", "--variant", "../x"],
        [*SELECTION[:4], "--components", "ple"],
        ["--recipe", "other", "--variant", "k4"],
        [*SELECTION, "--profile", "fast"],
    ],
    ids=["no variant", "bad variant", "bad components", "no definition", "a profile"],
)
def test_unknown_input_is_refused(run, args):
    done, render, serve = run({}, *args)
    assert done.returncode == 2
    assert (render, serve) == (None, None)


def test_extras_are_staged_from_their_mounts_with_their_manifest(
    run, tmp_path, wrapper_file
):
    # tesserax renders extras as a [weights.extra] table; it asks for asr and tts with their
    # [serve] <name>_manifest and finds them offline only under .complete.<manifest> (hub.rs).
    asr, draft = f"kindlingai/asr@{'b' * 40}", f"kindlingai/draft@{'c' * 40}"
    render = RENDER.replace(
        "\n[serve]\n",
        f'\n[weights.extra]\nasr = "{asr}"\ndraft = "{draft}"\n\n[serve]\nasr_manifest = "k4"\n',
    )
    if wrapper_file == JSON_WRAPPER:
        render = json_render({"asr": asr, "draft": draft}, asr_manifest="k4")
    for name in ("asr", "draft"):
        (tmp_path / "mounts" / name).mkdir(parents=True)
        (tmp_path / "mounts" / name / "weights.bin").write_text(name)
    done, _, serve = run({}, *SELECTION, render=render)
    assert done.returncode == 0, done.stderr
    assert serve is not None
    hub = tmp_path / "home/.cache/tessera/recipes/hf"
    assert (hub / asr.replace("@", "/") / ".complete.k4").is_file()
    assert (hub / draft.replace("@", "/") / ".complete").is_file()
    linked = hub / draft.replace("@", "/") / "weights.bin"
    assert linked.resolve() == (tmp_path / "mounts/draft/weights.bin").resolve()


@json_wrapper
def test_an_earlier_releases_render_is_not_served(run, tmp_path):
    # tesserax reads a directory that holds a recipe.toml as that recipe.
    rendered = tmp_path / "home/.cache/vonk-tessera/kit"
    rendered.mkdir(parents=True)
    (rendered / "recipe.toml").write_text(RENDER)
    done, _, _ = run({}, *SELECTION)
    assert done.returncode == 0, done.stderr
    assert [path.name for path in rendered.iterdir()] == ["model.json"]


@json_wrapper
@pytest.mark.parametrize(
    "extra",
    [{"draft": "o/draft"}, {"draft": {"hf": HF}}],
    ids=["no commit", "an object"],
)
def test_an_extra_in_another_form_stops_before_serving(run, extra):
    done, _, serve = run({}, *SELECTION, render=json_render(extra))
    assert done.returncode == 2
    assert serve is None


@json_wrapper
def test_a_check_reads_the_render_back_and_serves_nothing(run, tmp_path):
    render = json_render({"draft": HF})
    done, read_back, serve = run({}, *SELECTION, "--check", render=render)
    assert done.returncode == 0, done.stderr
    assert read_back[:3] == [
        "--recipe",
        str(tmp_path / "home/.cache/vonk-tessera/kit"),
        "recipe",
    ]
    assert serve is None


def launched(document: RecipeDefinition):
    """Each launch of ``document`` with the selection it runs (None: none its adapter declares)."""
    for passed, arguments in launches(document):
        yield (
            passed,
            arguments,
            vendored_kit_recipe.selection(ROOT, document, arguments),
        )


@pytest.mark.parametrize("document", v2_recipes(), ids=lambda r: r.identity.slug)
def test_each_launch_runs_a_selection_its_adapter_declares(document):
    for _, arguments, chosen in launched(document):
        assert chosen is not None, arguments
        assert chosen.nodes == document.topology.node_count
    context = document.execution.build.context.path
    run_here = {
        s.model_dump_json()
        for d in v2_recipes()
        if d.execution.build.context.path == context
        for _, _, s in launched(d)
        if s is not None
    }
    assert {
        s.model_dump_json() for s in vendored_kit_recipe.successors(ROOT, document)
    } <= run_here


@pytest.mark.parametrize("document", v2_recipes(), ids=lambda r: r.identity.slug)
def test_a_kv_launch_passes_every_kv_number(document):
    # The render's KV numbers come from a roomy machine description: a KV launch never uses them.
    settings = {a.name: a.setting for a in document.runtime.arguments}

    def value(arguments: Mapping[str, object], name: str) -> object:
        """The argument's value, or the value of the setting it is bound to."""
        given = arguments.get(name)
        bound = settings.get(name)
        if given is None and bound is not None:
            given = getattr(getattr(document.settings, bound, None), "value", None)
        return given

    for passed, arguments, chosen in launched(document):
        assert chosen is not None
        if "kv" not in vendored_kit_recipe.definition(ROOT, document, chosen.model):
            continue
        numbers = {
            name: value(arguments, name)
            for name in ("kv-dtype", "kv-cache-tokens", "max-model-len", "slots")
        }
        assert None not in numbers.values(), (passed, numbers)
        assert int(str(numbers["slots"])) >= 1
        assert int(str(numbers["kv-cache-tokens"])) >= int(
            str(numbers["max-model-len"])
        )


@pytest.mark.parametrize("document", v2_recipes(), ids=lambda r: r.identity.slug)
def test_each_v2_recipe_mounts_its_selections_weights(document):
    flat = vendored_kit_recipe.selection_recipe(ROOT, document)
    assert flat is not None
    wanted = kindling_v2.weights(flat)
    mounted = {}
    for selection in document.models:
        (target,) = {f.mount.target for f in selection.files}
        mounted[target] = model(selection.model.slug)
    assert mounted.keys() == wanted.keys()
    for target, spec in wanted.items():
        repo, revision = spec.split("@")
        source = mounted[target].source
        assert isinstance(source, ModelSource)
        assert str(source.repository) == f"https://huggingface.co/{repo}"
        assert source.revision == revision
    # A selection that names one [weights] file is served from that file alone.
    file = (flat.get("weights") or {}).get("file")
    if file is not None:
        assert [str(f.path) for f in mounted["/models/target"].files] == [file]


@pytest.mark.parametrize(
    "document", definition_recipes(), ids=lambda r: r.identity.slug
)
def test_each_adapter_ships_the_wrapper_its_release_needs_and_checks_it(document):
    context = ROOT / document.execution.build.context.path
    shipped = (context / "tessera-serve").read_bytes()
    allowed = allowed_wrappers(document)
    assert shipped in {wrapper.read_bytes() for wrapper in allowed}
    if allowed != (JSON_WRAPPER,):
        return
    # The image build drives its own tesserax through the wrapper for every declared selection
    # but those of a definition only another of the adapter's Dockerfiles installs.
    dockerfile = ROOT / document.execution.build.dockerfile
    others = [path for path in adapter_dockerfiles(context) if path != dockerfile]
    text = dockerfile.read_text()
    checks = [
        shlex.split(command)
        for command in text.replace("\\\n", " ").replace("&&", "\n").splitlines()
        if command.rstrip().endswith("--check")
    ]
    checked = [
        (
            words[words.index("--variant") + 1],
            vendored_kit_recipe.components_argument(
                words[words.index("--components") + 1]
                if "--components" in words
                else None
            ),
            dict(w.split("=", 1) for w in words if "=" in w).get(
                "VONK_WORLD_SIZE", "1"
            ),
        )
        for words in checks
    ]
    for chosen in vendored_kit_recipe.successors(ROOT, document):
        definition = context / kindling_v2.files(chosen.model)[0]
        installs = partial(
            vendored_kit_recipe.installed_paths, context, file=definition
        )
        if not installs(dockerfile) and any(map(installs, others)):
            continue
        rungs = {name: rung or "none" for name, rung in chosen.components.items()}
        assert (chosen.variant, rungs, str(chosen.nodes)) in checked

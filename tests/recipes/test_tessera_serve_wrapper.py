"""KindlingAI's tessera wrapper maps the platform's arguments and placement onto tesserax's flags.

It also binds each recipe to its vendored creator recipe.toml: the recipe names the kit
recipe, the build context vendors the recipe.toml by its Dockerfile install path, its ``[weights] hf`` pin is the
Model the recipe mounts at /models/target and each ``[weights] extra`` pin the Model it mounts at
/models/<name> (the kit declares no image, so the tessera recipes carry no kit lock that would
check this). Every tessera adapter ships the same wrapper, or the copy that also reads a ``[weights.extra]`` or ``[profile.NAME.weights.extra]`` table.
"""

import os
import re
import subprocess
import tomllib
from pathlib import Path

import pytest
from documents import model, recipe
from repo_root import ROOT

from recipe_tooling import vendored_kit_recipe
from vonk_forge_contracts import RecipeDefinition
from vonk_forge_contracts.model import ModelSource

ADAPTER = ROOT / "adapters/llm/kindlingai-tessera"
# The copy of the wrapper that also reads the [weights.extra] and [profile.NAME.weights.extra] tables, for the kits whose recipe.toml uses either.
TABLE_ADAPTER = ROOT / "adapters/qwen/kindlingai-tessera-qwen3-tts-base-single"
TABLE_WRAPPER = "d969ab4b-tessera-serve"
# The copy that also writes ``.complete.<manifest>`` for an extra the recipe's [serve] table names a manifest for.
MANIFEST_ADAPTER = ROOT / "adapters/qwen/kindlingai-tessera-qwen4-live-single"
MANIFEST_WRAPPER = "1e7199d2-tessera-serve"
# The manifest copy that also forwards --kv-cache-tokens, for the kits whose recipe.toml carries no measured KV pool.
POOL_ADAPTER = ROOT / "adapters/llm/kindlingai-tessera-hy4-flash-single"
POOL_WRAPPER = "8974542d-tessera-serve"
# The pool copy that also forwards --kv-dtype, for the kits whose recipe.toml sets a KV dtype other than the creator's measured one.
DTYPE_ADAPTER = ROOT / "adapters/qwen/kindlingai-tessera-qwen4-exlr8-single"
DTYPE_WRAPPER = "982e9a70-tessera-serve"
FAKE_TESSERAX = """#!/bin/bash
printf '%s\\n' "$@" > "$ARGV"
"""
SERVE = [
    "--recipe",
    "glm53-gb10x4",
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
    # The Q4-dense Kimi recipe ships its own wrapper (`tests/recipes/test_tessera_q4d_serve_wrapper.py`), not a kit's.
    return [
        d
        for d in documents
        if d.runtime.engine == "tessera"
        and not (ROOT / d.execution.build.context.path / "tessera-q4d-serve").exists()
    ]


@pytest.fixture
def run(tmp_path: Path):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "tesserax").write_text(FAKE_TESSERAX)
    (bin_dir / "tesserax").chmod(0o755)

    def call(
        env: dict[str, str],
        *args: str,
        image: Path | None = None,
        context: Path = ADAPTER,
    ):
        # `image` stands in for the image's /opt/vonk/tessera; /models is tmp_path/mounts.
        script = (context / "tessera-serve").read_text()
        script = script.replace(
            "/opt/vonk/tessera", str(image or ADAPTER.relative_to(ROOT))
        )
        script = script.replace("mounts=/models", f"mounts={tmp_path / 'mounts'}")
        wrapper = tmp_path / "tessera-serve"
        wrapper.write_text(script)
        wrapper.chmod(0o755)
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
        "adapters/llm/kindlingai-tessera/examples/recipes/glm53-gb10x4",
        "--model",
        "/models/target",
        "serve",
        *SERVE[2:],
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


def test_a_profile_runs_that_profile_of_the_recipe(run):
    done, argv = run({}, *SERVE, "--profile", "fast")
    assert done.returncode == 0, done.stderr
    assert argv is not None
    assert argv[2:6] == ["--profile", "fast", "--model", "/models/target"]


def test_a_given_kv_pool_is_forwarded_after_the_recipes_own_values(run):
    # tesserax applies the flags after the recipe's [serve] table, so the creator's measured pool wins.
    done, argv = run({}, *SERVE, "--kv-cache-tokens", "5242880", context=POOL_ADAPTER)
    assert done.returncode == 0, done.stderr
    assert argv is not None
    assert argv.index("--kv-cache-tokens") > argv.index("serve")
    assert argv[argv.index("--kv-cache-tokens") :][:2] == [
        "--kv-cache-tokens",
        "5242880",
    ]


def test_a_given_kv_dtype_is_forwarded_after_the_recipes_own_values(run):
    # tesserax applies the flags after the recipe's [serve] table, so the creator's measured dtype wins.
    done, argv = run(
        {},
        *SERVE,
        "--kv-dtype",
        "bf16",
        "--kv-cache-tokens",
        "5242880",
        context=DTYPE_ADAPTER,
    )
    assert done.returncode == 0, done.stderr
    assert argv is not None
    tail = argv[argv.index("serve") :]
    assert tail[tail.index("--kv-dtype") :][:2] == ["--kv-dtype", "bf16"]


@pytest.mark.parametrize(
    "args",
    [
        ["--recipe", "../x"],
        [*SERVE, "--tp", "2"],
        [*SERVE, "--profile", "../x"],
    ],
)
def test_unknown_input_is_refused(run, args):
    done, argv = run({}, *args)
    assert done.returncode == 2
    assert argv is None


def recipe_name(document: RecipeDefinition) -> str:
    """The image recipe directory ``document``'s ``recipe`` argument names."""

    return str({a.name: a.value for a in document.runtime.arguments}["recipe"])


def kit_recipe(document: RecipeDefinition) -> Path:
    """The vendored recipe.toml the Dockerfile installs where ``document``'s ``recipe`` argument points.

    The directory is ours: a creator's ``name`` the wrapper refuses (GLM-5.3's ``glm-5.3``) is installed under another.
    """

    (kit_file,) = vendored_kit_recipe.kit_recipe_files(ROOT, document)
    return kit_file


def image_with(tmp_path: Path, kit_file: Path, name: str) -> Path:
    """An /opt/vonk/tessera stand-in holding ``kit_file`` where the wrapper reads ``--recipe name``."""

    image = tmp_path / "image"
    (image / "examples/recipes" / name).mkdir(parents=True)
    (image / "examples/recipes" / name / "recipe.toml").write_bytes(
        kit_file.read_bytes()
    )
    return image


@pytest.mark.parametrize("document", tessera_recipes(), ids=lambda r: r.identity.slug)
def test_extras_are_linked_from_their_mounts_so_tesserax_fetches_nothing(
    run, tmp_path, document
):
    kit_file = kit_recipe(document)
    pinned = tomllib.loads(kit_file.read_text())
    extras = pinned["weights"].get("extra", {})
    for name in extras:
        (tmp_path / "mounts" / name).mkdir(parents=True)
        (tmp_path / "mounts" / name / "model.safetensors").write_text(name)
        (tmp_path / "mounts" / name / "dense").mkdir()
        (tmp_path / "mounts" / name / "dense" / "x.safetensors").write_text(name)
    name = recipe_name(document)
    done, argv = run(
        {},
        "--recipe",
        name,
        image=image_with(tmp_path, kit_file, name),
        context=ROOT / document.execution.build.context.path,
    )
    assert done.returncode == 0, done.stderr
    assert argv is not None
    assert argv[2:4] == ["--model", "/models/target"]
    hub = tmp_path / "home/.cache/tessera/recipes/hf"
    serve = pinned.get("serve", {})
    for extra, spec in extras.items():
        manifest = serve.get(f"{extra}_manifest")
        marker = ".complete" if manifest is None else f".complete.{manifest}"
        assert (hub / spec.replace("@", "/") / marker).is_file()
    staged = sorted(p.parent for p in hub.rglob(".complete*")) if hub.exists() else []
    assert staged == sorted(hub / spec.replace("@", "/") for spec in extras.values())
    for extra, spec in extras.items():
        linked = hub / spec.replace("@", "/") / "model.safetensors"
        assert linked.read_text() == extra
        assert (linked.parent / "dense" / "x.safetensors").read_text() == extra


def test_an_extra_that_is_not_mounted_stops_before_tesserax(run, tmp_path):
    document = next(
        d
        for d in tessera_recipes()
        if "extra" in tomllib.loads(kit_recipe(d).read_text())["weights"]
    )
    name = recipe_name(document)
    image = image_with(tmp_path, kit_recipe(document), name)
    context = ROOT / document.execution.build.context.path
    done, argv = run({}, "--recipe", name, image=image, context=context)
    assert done.returncode == 2
    assert argv is None


CODEC = "Qwen/Qwen3-TTS-Tokenizer-12Hz@7dd38ad4e9bad454aae9cd937d0cd577604fe229"
DRAFT = "kindlingai/draft@" + "a" * 40
EXTRA_FORMS = {
    "inline": f'[weights]\nhf = "o/r@{"b" * 40}"\nextra = {{ codec_path = "{CODEC}", draft = "{DRAFT}" }}\n',
    "table": (
        f'[weights]\nhf = "o/r@{"b" * 40}"\n\n[weights.extra]\n# the speech codec\n'
        f'codec_path = "{CODEC}"\ndraft = "{DRAFT}"\n\n[serve]\ntask = "speech"\n'
    ),
}


def staged_extras(run, tmp_path: Path, toml: str, context: Path):
    for name in ("codec_path", "draft"):
        (tmp_path / "mounts" / name).mkdir(parents=True, exist_ok=True)
        (tmp_path / "mounts" / name / "model.safetensors").write_text(name)
    kit_file = tmp_path / "recipe.toml"
    kit_file.write_text(toml)
    image = image_with(tmp_path, kit_file, "kit")
    done, argv = run({}, "--recipe", "kit", image=image, context=context)
    hub = tmp_path / "home/.cache/tessera/recipes/hf"
    staged = sorted(p.parent.relative_to(hub) for p in hub.rglob(".complete"))
    return done, argv, staged


@pytest.mark.parametrize("form", EXTRA_FORMS)
def test_both_forms_of_extra_stage_each_repository_from_its_mount(run, tmp_path, form):
    # tesserax reads both forms into one map.
    done, argv, staged = staged_extras(run, tmp_path, EXTRA_FORMS[form], TABLE_ADAPTER)
    assert done.returncode == 0, done.stderr
    assert argv is not None
    assert staged == sorted(Path(s.replace("@", "/")) for s in (CODEC, DRAFT))
    hub = tmp_path / "home/.cache/tessera/recipes/hf"
    linked = hub / CODEC.replace("@", "/") / "model.safetensors"
    assert linked.read_text() == "codec_path"


def test_a_passed_profiles_extra_table_is_staged_from_its_mount(run, tmp_path):
    toml = (
        f'[weights]\nhf = "o/r@{"b" * 40}"\n\n[profile.small]\nabout = "x"\n\n'
        f'[profile.small.weights.extra]\ndraft = "{DRAFT}"\n\n[serve]\ntask = "generate"\n'
    )
    for name in ("codec_path", "draft"):
        (tmp_path / "mounts" / name).mkdir(parents=True, exist_ok=True)
        (tmp_path / "mounts" / name / "model.safetensors").write_text(name)
    kit_file = tmp_path / "recipe.toml"
    kit_file.write_text(toml)
    image = image_with(tmp_path, kit_file, "kit")
    done, argv = run(
        {}, "--recipe", "kit", "--profile", "small", image=image, context=TABLE_ADAPTER
    )
    assert done.returncode == 0, done.stderr
    assert argv is not None
    hub = tmp_path / "home/.cache/tessera/recipes/hf"
    staged = sorted(p.parent.relative_to(hub) for p in hub.rglob(".complete"))
    assert staged == [Path(DRAFT.replace("@", "/"))]
    linked = hub / DRAFT.replace("@", "/") / "model.safetensors"
    assert linked.resolve() == (tmp_path / "mounts/draft/model.safetensors").resolve()


@pytest.mark.parametrize(
    "toml",
    [
        EXTRA_FORMS["inline"]
        + EXTRA_FORMS["table"][EXTRA_FORMS["table"].index("\n[weights.extra]") :],
        EXTRA_FORMS["table"].replace('draft = "kindlingai', 'draft = "../x'),
        EXTRA_FORMS["table"].replace(CODEC, "Qwen/Qwen3-TTS-Tokenizer-12Hz@main"),
        EXTRA_FORMS["table"].replace("[weights.extra]", "[weights.extra] # codec"),
    ],
    ids=[
        "both forms",
        "malformed repository",
        "unpinned revision",
        "header with trailing text",
    ],
)
def test_an_extra_table_it_cannot_read_stops_before_tesserax(run, tmp_path, toml):
    done, argv, _ = staged_extras(run, tmp_path, toml, TABLE_ADAPTER)
    assert done.returncode == 2
    assert argv is None


@pytest.mark.parametrize("document", tessera_recipes(), ids=lambda r: r.identity.slug)
def test_each_tessera_adapter_ships_the_wrapper_its_kit_needs(document):
    # A recipe that passes a KV dtype ships the copy that forwards it and the pool; one that passes a KV pool the copy that forwards it; a kit whose recipe.toml has a [weights.extra] or [profile.NAME.weights.extra] table the copy that reads it; every other kit the shared one.
    table = re.search(
        r"^\[(profile\.[\w-]+\.)?weights\.extra\]",
        kit_recipe(document).read_text(),
        re.MULTILINE,
    )
    serve = tomllib.loads(kit_recipe(document).read_text()).get("serve", {})
    extras = tomllib.loads(kit_recipe(document).read_text())["weights"].get("extra", {})
    manifest = any(
        f"{name}_manifest" in serve for name in extras if name in ("asr", "tts")
    )
    pool = any(a.name == "kv-cache-tokens" for a in document.runtime.arguments)
    dtype = any(a.name == "kv-dtype" for a in document.runtime.arguments)
    wrapper = (
        DTYPE_WRAPPER
        if dtype
        else POOL_WRAPPER
        if pool
        else MANIFEST_WRAPPER
        if manifest
        else TABLE_WRAPPER
        if table
        else "tessera-serve"
    )
    wanted = ROOT / "adapters/_shared" / wrapper
    context = ROOT / document.execution.build.context.path
    assert (context / "tessera-serve").read_bytes() == wanted.read_bytes()


@pytest.mark.parametrize("document", tessera_recipes(), ids=lambda r: r.identity.slug)
def test_each_recipe_mounts_the_models_its_creator_recipe_pins(document):
    # [weights] hf is the Model at /models/target; each extra the Model at /models/<name>.
    # A passed profile's own [profile.<name>.weights] replaces what it names.
    wanted = vendored_kit_recipe.pinned_weights(ROOT, document)
    assert wanted is not None
    mounted = {}
    for selection in document.models:
        (target,) = {f.mount.target for f in selection.files}
        mounted[target] = model(selection.model.slug).source
    assert mounted.keys() == wanted.keys()
    for target, spec in wanted.items():
        repo, revision = spec.split("@")
        source = mounted[target]
        assert isinstance(source, ModelSource)
        assert re.fullmatch(r"[0-9a-f]{40}", revision)
        assert str(source.repository) == f"https://huggingface.co/{repo}"
        assert source.revision == revision
    # A kit that names one [weights] file is served from that file alone: the wrapper's
    # --model /models/target replaces the file, so the Model holds exactly it.
    file = tomllib.loads(kit_recipe(document).read_text())["weights"].get("file")
    if file is not None:
        target = next(s for s in document.models if s.id == "primary")
        assert [str(f.path) for f in model(target.model.slug).files] == [file]


@pytest.mark.parametrize("document", tessera_recipes(), ids=lambda r: r.identity.slug)
def test_every_profile_a_recipe_passes_is_a_table_of_its_creator_recipe(document):
    # The wrapper forwards --profile NAME unchanged; tesserax exits `unknown profile` unless
    # the vendored recipe.toml has a [profile.NAME] table.
    passed = {a.value for a in document.runtime.arguments if a.name == "profile"}
    passed |= {
        a.value
        for option in document.options
        for choice in option.choices
        for a in choice.args
        if a.name == "profile"
    }
    tables = tomllib.loads(kit_recipe(document).read_text()).get("profile", {})
    assert passed <= tables.keys(), (
        f"{sorted(passed - tables.keys())} not in {sorted(tables)}"
    )


def launches(document: RecipeDefinition):
    """Each launch of ``document`` as (the arguments its option choice passes, its runtime arguments); the base launch passes none."""

    yield [], {a.name: a.value for a in document.runtime.arguments}
    for option in document.options:
        for choice in option.choices:
            if choice.args:
                merged = document.with_option_choices({option.name: choice.value})
                yield (
                    [a.name for a in choice.args],
                    {a.name: a.value for a in merged.runtime.arguments},
                )


@pytest.mark.parametrize("document", tessera_recipes(), ids=lambda r: r.identity.slug)
def test_the_effective_kv_pool_holds_the_context(document):
    # The pool is the launch's kv-cache-tokens argument, else the vendored recipe.toml's [serve] value with the
    # passed profile's [profile.NAME.serve] laid over it (tesserax applies flags after both). Every option
    # choice that passes another profile is a launch of its own, and one whose profile sets its own KV dtype
    # passes its own measured pool (the toml's 262,208-token pool is not its).
    context = getattr(document.settings, "context_tokens", None)
    if context is None:
        return
    kit = tomllib.loads(kit_recipe(document).read_text())
    for passed, arguments in launches(document):
        serve = dict(kit.get("serve", {}))
        profile = kit.get("profile", {}).get(arguments.get("profile"), {})
        if arguments.get("profile"):
            serve |= profile.get("serve", {})
        own = profile.get("serve", {})
        if passed and "kv_dtype" in own and "kv_cache_tokens" not in own:
            assert "kv-cache-tokens" in passed, arguments
        pool = arguments.get("kv-cache-tokens", serve.get("kv_cache_tokens"))
        if pool is None:
            continue
        window = arguments.get("max-model-len") or context.value
        assert int(str(pool)) >= int(str(window)), arguments


def test_an_extra_with_a_manifest_is_staged_where_tesserax_looks_for_it(run, tmp_path):
    # tesserax asks for an extra with its [serve] <name>_manifest and finds it offline only under
    # <cache>/hf/<owner>/<repo>/<commit>/.complete.<manifest> (the shape hub.rs `snapshot` checks);
    # only asr and tts are paired with a manifest (live.rs companion_manifest), so any other extra, even one
    # with a <name>_manifest key, keeps the plain .complete.
    plain = f"kindlingai/diarizer@{'a' * 40}"
    asr = f"kindlingai/asr@{'b' * 40}"
    toml = (
        f'[weights]\nhf = "o/r@{"c" * 40}"\n\n[weights.extra]\nasr = "{asr}"\n'
        f'diarizer = "{plain}"\n\n[serve]\ntask = "live"\nasr_manifest = "k4"\n'
        'diarizer_manifest = "k4"\ntts_manifest = "bit300"\n\n[config."generation_config.json"]\nasr_manifest = "no"\n'
    )
    for name in ("asr", "diarizer"):
        (tmp_path / "mounts" / name).mkdir(parents=True)
        (tmp_path / "mounts" / name / "weights.bin").write_text(name)
    kit_file = tmp_path / "recipe.toml"
    kit_file.write_text(toml)
    image = image_with(tmp_path, kit_file, "kit")
    done, argv = run({}, "--recipe", "kit", image=image, context=MANIFEST_ADAPTER)
    assert done.returncode == 0, done.stderr
    assert argv is not None
    hub = tmp_path / "home/.cache/tessera/recipes/hf"
    assert (hub / asr.replace("@", "/") / ".complete.k4").is_file()
    assert not (hub / asr.replace("@", "/") / ".complete").exists()
    assert (hub / plain.replace("@", "/") / ".complete").is_file()
    assert (hub / asr.replace("@", "/") / "weights.bin").is_symlink()

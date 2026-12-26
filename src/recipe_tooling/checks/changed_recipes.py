"""Judge the recipes a change touches with the code that judges the whole library in CI.

A pull request is judged by the catalog build (``recipe_tooling.catalog_index``) and by
the dev platform's own validator (``scripts/recipes/validate-recipe-library`` of the signed
recipe-tools bundle, platform-validate.yml). Over the whole library they take minutes. This
check runs the same two over a library that holds only the changed recipes, with
``check-platform-contracts``' rules after them, so a local run gives the verdict CI will give:
a base image the Dockerfile does not build from, a ``FROM`` without a digest, an environment
name the platform owns, an entrypoint that is not the engine's launcher, an engine or
topology the platform lacks, qualification definitions that are missing, refused or invalid.

A recipe is changed when its document, display, API document or qualification definitions,
a Model it selects, or a file of its build context changes against ``--base``. A change to
the contracts or to the catalog builder itself reaches every recipe: only CI judges that.

The bundle is fetched and verified once per release (``recipe_tooling.recipe_tools``) and kept,
extracted, in ``~/.cache/vonk-forge-recipes``. Without a change to the library nothing is read
or fetched. In CI the jobs themselves judge the whole library, so the phase leaves this out.
"""

from __future__ import annotations

import argparse
import fcntl
import os
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Collection
from pathlib import Path

from recipe_tooling import catalog_index, recipe_tools
from recipe_tooling.adapter_sources import materialize_or_exit
from recipe_tooling.checks import platform_contracts
from recipe_tooling.paths import REPO_ROOT
from recipe_tooling.qualification.documents import recipe
from recipe_tooling.vendored_upstream import changed_paths
from vonk_forge_contracts import CONTRACT_MAJOR, RecipeDefinition

ROOT = REPO_ROOT

#: The bundle ``platform-validate.yml`` gates on.
CHANNEL = "dev"
#: The directories the catalog build reads besides the build contexts.
LIBRARY = ("recipes/", "models/", "display/", "api/", "qualification/")
#: The files a recipe owns, by its slug.
OWNED = ("recipes", "display/recipes", "api/recipes", "qualification/recipes")
VALIDATE_SECONDS = 600


def is_touched(definition: RecipeDefinition, changed: Collection[str]) -> bool:
    slug, build = definition.identity.slug, definition.execution.build
    models = [entry.model.slug for entry in definition.models]
    files = {
        *(f"{directory}/{slug}.json" for directory in OWNED),
        *(f"models/{name}.json" for name in models),
        *(f"display/models/{name}.json" for name in models),
        build.dockerfile,
        *(patch.path for patch in build.patches),
        *(
            name
            for check in definition.validation.serving.checks
            for name in check.fixture_paths()
        ),
    }
    context = f"{build.context.path}/"
    return any(name in files or name.startswith(context) for name in changed)


def touched(root: Path, changed: Collection[str]) -> frozenset[str]:
    """The slugs of the recipes a change to ``changed`` touches."""
    slugs = (path.stem for path in (root / "recipes").glob("*.json"))
    return frozenset(slug for slug in slugs if is_touched(recipe(slug, root), changed))


def build_library(directory: Path, slugs: frozenset[str]) -> None:
    """The catalog build of ``slugs`` in checkout layout, with the sources it names."""
    catalog_index.write_outputs(
        directory, source_commit="0" * 40, source_date_epoch=0, slugs=slugs
    )
    for name in ("models", "contracts"):
        (directory / name).symlink_to(ROOT / name)
    (directory / "recipes").mkdir()
    for slug in slugs:
        (directory / "recipes" / f"{slug}.json").symlink_to(
            ROOT / "recipes" / f"{slug}.json"
        )


def platform(cache: Path) -> Path:
    """The channel's newest verified bundle, extracted; a new release replaces both."""
    cache.parent.mkdir(parents=True, exist_ok=True)
    with cache.with_name(f"{cache.name}.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)  # held for one bounded fetch and extraction
        got = recipe_tools.obtain(
            CHANNEL,
            recipe_tools.channel_fetch(CHANNEL),
            recipe_tools.attestation_verify,
            cache,
        )
        if got.pointer is None:
            raise recipe_tools.Absent(f"the {CHANNEL} channel has no bundle")
        extracted, partial = cache / "platform", cache / "platform.partial"
        if not extracted.is_dir():
            shutil.rmtree(partial, ignore_errors=True)
            recipe_tools.extract(cache, got.pointer, partial)
            partial.rename(extracted)
        return extracted


def validate(library: Path, bundle: Path) -> int:
    """The bundle's validator over ``library``, as its ``validate-recipe-checkout`` runs it."""
    environment = {k: v for k, v in os.environ.items() if k != "VIRTUAL_ENV"}
    environment["UV_PYTHON"] = (bundle / ".python-version").read_text().strip()
    command = ["uv", "run", "--quiet", "--project", str(bundle / "control")]
    command += ["--frozen", "--no-dev", "--with-editable", str(ROOT / "contracts")]
    command += [str(bundle / "scripts/recipes/validate-recipe-library")]
    command += ["--library-root", str(library), "--platform-root", str(bundle)]
    return subprocess.run(
        command, env=environment, check=False, timeout=VALIDATE_SECONDS
    ).returncode


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--base", default="origin/main")
    arguments = parser.parse_args(argv)
    materialize_or_exit(ROOT)  # changed_paths compares placed files with base
    changed = changed_paths(ROOT, arguments.base)
    slugs = touched(ROOT, changed) if changed else frozenset[str]()
    if not slugs and not any(name.startswith(LIBRARY) for name in changed):
        print("No change to the library.")
        return 0
    with tempfile.TemporaryDirectory(prefix="recipes-cli-library-") as scratch:
        library = Path(scratch).resolve()
        try:
            build_library(library, slugs)
        except ValueError as error:
            raise SystemExit(
                f"the catalog build refuses the library: {error}"
            ) from error
        if not slugs:
            print("The library builds; no recipe is changed.")
            return 0
        try:
            bundle = platform(
                Path.home() / ".cache/vonk-forge-recipes/recipe-tools" / CHANNEL
            )
        except (
            recipe_tools.Absent,
            recipe_tools.Refused,
            recipe_tools.Unreachable,
            subprocess.SubprocessError,
            OSError,
        ) as error:
            raise SystemExit(
                f"not judged with the {CHANNEL} platform, which CI will do: {error}"
            ) from error
        failed = validate(library, bundle) != 0
    features = platform_contracts.read_features(
        (bundle / "platform-features.json").read_text(encoding="utf-8")
    )
    major = platform_contracts.major_problem(CONTRACT_MAJOR, features.contract_major)
    found = [major] if major else []
    found += platform_contracts.problems(ROOT, sorted(slugs), features)
    print("\n".join(found), file=sys.stderr, end="\n" if found else "")
    return 1 if failed or found else 0

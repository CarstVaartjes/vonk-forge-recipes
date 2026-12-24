"""A refresh that reaches Tessera 0.8.21 moves the adapter to the wrapper that reads its render."""

from __future__ import annotations

import json
import shlex
from pathlib import Path
from unittest.mock import patch

import pytest
from refresh_helpers import NEW, OLD, comparison

from recipe_tooling.adapter_mirror import documents
from recipe_tooling.adapter_sources import AdapterSources, materialize
from recipe_tooling.refresh_upstream import apply as refresh_apply
from recipe_tooling.refresh_upstream import assessment as refresh_assessment
from recipe_tooling.refresh_upstream import catalog_view as refresh_catalog_view
from recipe_tooling.refresh_upstream import items as refresh_items
from recipe_tooling.refresh_upstream import model as refresh_model
from recipe_tooling.refresh_upstream import publish as refresh_publish

IMAGE = "ghcr.io/kindlingai/tessera"
SOURCE = "kindlingai/tessera"
CONTEXT = "adapters/x"
WRAPPERS = {
    name: f"adapters/_shared/{name}-tessera-serve"
    for name in ("23f0641a", "b4f8728a", "d969ab4b", "ef2273c2")
}
INSTALLED = "/opt/vonk/tessera/examples/recipes"
DOCKERFILE = f"""# The wrapper is byte-identical to {{wrapper}}.
FROM {IMAGE}@sha256:{"1" * 64}
USER 0:0
{{copies}}
COPY --chmod=0755 tessera-serve /opt/vonk/bin/tessera-serve
RUN test -x /usr/local/bin/tesserax \\
    && groupadd --gid 10001 vonk

# Writable state.
ENV HOME=/outputs/cache/home
USER 10001:10001
"""
# Two recipes build from Dockerfile and one from Dockerfile.fast, all from one context.
RECIPES = {"small": "Dockerfile", "large": "Dockerfile", "fast": "Dockerfile.fast"}
SUCCESSOR = [
    {"model": "small", "variant": "k4", "components": {}, "nodes": 1},
    {"model": "large", "variant": "k4", "components": {"ple": "bf16"}, "nodes": 2},
    {"model": "fast", "variant": "k2", "components": {"draft": None}, "nodes": 1},
    {"model": "fast", "variant": "k3", "components": {"draft": "d2"}, "nodes": 1},
]


def write_tree(root: Path, wrapper: str = "23f0641a") -> None:
    context = root / CONTEXT
    context.mkdir(parents=True)
    for name in ("Dockerfile", "Dockerfile.fast"):
        copies = "\n".join(
            f"COPY {model}/model.json {INSTALLED}/kit-{model}/model.json"
            for model, builds in RECIPES.items()
            if builds == name
        )
        (context / name).write_text(
            DOCKERFILE.format(copies=copies, wrapper=WRAPPERS[wrapper])
        )
    (context / "vendored-upstream.json").write_text(
        json.dumps(
            {
                "ours": ["tessera-serve", "Dockerfile.fast"],
                "source": {"repo": "kindlingai/recipes", "commit": OLD},
                "successor": SUCCESSOR,
            }
        )
    )
    (root / "adapters/_shared").mkdir()
    for path in WRAPPERS.values():
        (root / path).write_text(path)
    sources = AdapterSources.model_validate_json(
        json.dumps(
            {
                "mirror": "https://github.com/o/r/releases/download/adapter-sources/",
                "sources": {},
                "shared": {
                    WRAPPERS[wrapper]: [f"{CONTEXT}/tessera-serve"],
                    WRAPPERS["ef2273c2"]: ["adapters/y/tessera-serve"],
                },
            }
        )
    )
    (root / "adapter-sources.json").write_text(documents(sources, "")[0])


def refresh(
    root: Path, version: str | None, digest: str = "2" * 64
) -> dict[str, refresh_model.Assessment]:
    """Every recipe's assessment when the image moves to ``version``."""
    catalog = refresh_catalog_view.Catalog(root)
    for slug, dockerfile in RECIPES.items():
        catalog.recipes[slug] = {
            "identity": {"slug": slug},
            "provenance": {"attribution": ["KindlingAI"]},
            "release": {"version": "0.8.14", "released_at": "2026-12-01"},
            "models": [],
            "execution": {
                "build": {
                    "context": {"path": CONTEXT},
                    "dockerfile": f"{CONTEXT}/{dockerfile}",
                }
            },
        }

    def moved_image(_catalog, slug: str, *_: object) -> refresh_model.Assessment:
        tag = None if version is None else f"v{version}"
        target = refresh_model.Target(
            "github", SOURCE, NEW, "2026-12-24", tag, version, "u"
        )
        item = refresh_model.Item("adapter", "github", SOURCE, OLD, target)
        item.comparison = comparison()
        item.image = (IMAGE, f"sha256:{digest}")
        return refresh_model.Assessment(slug, items=[item])

    assessor = refresh_assessment.Assessor(catalog, object(), None, {})  # pyright: ignore[reportArgumentType]
    with patch.object(refresh_items, "collect_items", moved_image):
        return {slug: assessor.assess(slug) for slug in RECIPES}


def apply(root: Path, assessed: dict[str, refresh_model.Assessment]) -> None:
    """The one refresh of the shared context, applied and placed as the publish run does
    (without the recipe documents, which are stubs here)."""
    combined = refresh_publish.combine_group(list(RECIPES), assessed)
    assert not isinstance(combined, str), combined
    adapter = {k: v for k, v in combined.edits.items() if not k.startswith("recipes/")}
    refresh_apply.apply_edits(root, adapter)
    materialize(root, cache=root / "cache")


def checks(root: Path, dockerfile: str) -> list[list[str]]:
    text = (root / CONTEXT / dockerfile).read_text().replace("\\\n", " ")
    commands = text.replace("&&", "\n").splitlines()
    return [shlex.split(c) for c in commands if c.rstrip().endswith("--check")]


@pytest.mark.parametrize("wrapper", ["23f0641a", "b4f8728a"])
def test_reaching_0_8_21_moves_the_wrapper_and_checks_every_selection(
    tmp_path: Path, wrapper: str
) -> None:
    write_tree(tmp_path, wrapper)
    apply(tmp_path, refresh(tmp_path, "0.8.21"))

    serve = "/opt/vonk/bin/tessera-serve"
    assert (tmp_path / CONTEXT / "tessera-serve").read_text() == WRAPPERS["ef2273c2"]
    small = [serve, "--recipe", "kit-small", "--variant", "k4", "--check"]
    large = ["VONK_WORLD_SIZE=2", serve, "--recipe", "kit-large", "--variant", "k4"]
    assert checks(tmp_path, "Dockerfile") == [
        small,
        [*large, "--components", "ple=bf16", "--check"],
    ]
    fast = [serve, "--recipe", "kit-fast", "--variant"]
    assert checks(tmp_path, "Dockerfile.fast") == [
        [*fast, "k2", "--components", "draft=none", "--check"],
        [*fast, "k3", "--components", "draft=d2", "--check"],
    ]
    assert WRAPPERS[wrapper] not in (tmp_path / CONTEXT / "Dockerfile").read_text()

    # A later refresh finds the new wrapper and moves only the image.
    before = (tmp_path / "adapter-sources.json").read_bytes()
    text = (tmp_path / CONTEXT / "Dockerfile").read_text()
    apply(tmp_path, refresh(tmp_path, "0.8.23", "3" * 64))
    assert (tmp_path / "adapter-sources.json").read_bytes() == before
    assert (tmp_path / CONTEXT / "Dockerfile").read_text() == text.replace(
        "2" * 64, "3" * 64
    )


@pytest.mark.parametrize(
    ("wrapper", "version"),
    [("23f0641a", "0.8.20"), ("d969ab4b", "0.8.23"), ("d969ab4b", None)],
    ids=["an older release", "a flat recipe", "a flat recipe, unnamed release"],
)
def test_other_moves_change_only_the_image(
    tmp_path: Path, wrapper: str, version: str | None
) -> None:
    write_tree(tmp_path, wrapper)
    assessed = refresh(tmp_path, version)["small"]
    assert assessed.mechanical
    assert "adapter-sources.json" not in assessed.edits
    text = (tmp_path / CONTEXT / "Dockerfile").read_text()
    assert assessed.edits[f"{CONTEXT}/Dockerfile"] == (
        text.replace("1" * 64, "2" * 64).encode()
    )


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("/opt/vonk/bin/tessera-serve", "/opt/vonk/bin/"),
        ("USER 0:0", f"RUN true\nFROM {IMAGE}@sha256:{'1' * 64}"),
        ("large/model.json", "other/model.json"),
        ("ENV HOME", "SHELL HOME"),
        (IMAGE, "example.com/other"),
    ],
    ids=[
        "no wrapper path",
        "two stages",
        "a selection not installed",
        "tail",
        "two images",
    ],
)
def test_a_dockerfile_it_cannot_edit_is_a_review(
    tmp_path: Path, old: str, new: str
) -> None:
    write_tree(tmp_path)
    dockerfile = tmp_path / CONTEXT / "Dockerfile"
    dockerfile.write_text(dockerfile.read_text().replace(old, new))
    assessed = refresh(tmp_path, "0.8.21")["small"]
    assert not assessed.prepared
    assert assessed.reasons
    assert "adapter-sources.json" not in assessed.edits


def test_an_image_that_names_no_release_is_a_review(tmp_path: Path) -> None:
    write_tree(tmp_path)
    assert refresh(tmp_path, None)["small"].reasons


def test_a_label_that_steps_past_0_8_21_without_the_image_moves_nothing(
    tmp_path: Path,
) -> None:
    write_tree(tmp_path)
    build = {"context": {"path": CONTEXT}, "dockerfile": f"{CONTEXT}/Dockerfile"}
    stepped = {"release": {"version": "0.8.21"}, "execution": {"build": build}}
    target = refresh_model.Target("huggingface", "o/m", NEW, "d", None, None, "u")
    move = refresh_model.Item("model", "huggingface", "o/m", OLD, target)
    result = refresh_model.Assessment("small")
    edits: dict[str, bytes | None] = {}
    catalog = refresh_catalog_view.Catalog(tmp_path)
    assessor = refresh_assessment.Assessor(catalog, object(), None, {})  # pyright: ignore[reportArgumentType]
    assessor._move_tessera_wrapper(stepped, [move], result, edits)
    assert (edits, result.reasons) == ({}, [])

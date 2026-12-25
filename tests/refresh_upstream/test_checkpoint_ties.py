"""A Model does not leave the checkpoint its adapter or its creator's kit was made for."""

from __future__ import annotations

import copy
import io
import json
import tarfile
from collections.abc import Callable
from pathlib import Path
from typing import Any
from urllib.request import Request

import pytest
from refresh_helpers import NEW, OLD, model_with
from upstream_fakes import patched_open

from recipe_tooling.refresh_upstream.assessment import Assessor
from recipe_tooling.refresh_upstream.catalog_view import Catalog
from recipe_tooling.refresh_upstream.model import Assessment, Item, Target
from recipe_tooling.upstream_http import UpstreamUnanswered

KIT_PINNED, KIT_HEAD = "1" * 40, "2" * 40
WEIGHTS = "model-00001-of-00002.safetensors"
OLD_SHA, NEW_SHA = "c" * 64, "d" * 64


def kit_archive(files: dict[str, str]) -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
        for name, text in files.items():
            info = tarfile.TarInfo(f"kit/{name}")
            info.size = len(text.encode())
            tar.addfile(info, io.BytesIO(text.encode()))
    return buffer.getvalue()


def move(
    root: Path,
    kits: dict[str, dict[str, str]] | Callable[..., Any],
    *,
    launcher: str = "exec engine\n",
    kit_moves: bool = False,
    cache: Path | None = None,
) -> tuple[Assessment, str]:
    """Assess re-quantized weights at NEW; the assessment and the Model the recipe would run."""
    adapter = root / "adapters/x"
    adapter.mkdir(parents=True, exist_ok=True)
    (adapter / "serve").write_text(launcher)
    old = model_with(("README.md", "config.json", WEIGHTS))
    old["source"]["repository"] = "https://huggingface.co/o/r"
    new = json.loads(json.dumps(old).replace(OLD_SHA, NEW_SHA))
    new["source"]["revision"] = NEW
    new["identity"]["slug"] = "demo-new"
    recipe: dict[str, Any] = {
        "identity": {"slug": "recipe"},
        "provenance": {
            "source_reference": f"https://github.com/o/kit/tree/{KIT_PINNED}"
        },
        "models": [
            {
                "id": "primary",
                "model": {"slug": old["identity"]["slug"]},
                "files": [
                    {
                        "file_id": f["id"],
                        "id": f["id"],
                        "mount": {"target": "/m"},
                        "roles": ["entrypoint"],
                    }
                    for f in old["files"]
                ],
            }
        ],
        "execution": {"build": {"context": {"path": "adapters/x"}}},
        "topology": {"roles": []},
    }
    assessor = Assessor(
        Catalog(
            root,
            recipes={"recipe": recipe},
            models={m["identity"]["slug"]: m for m in (old, new)},
        ),
        object(),  # pyright: ignore[reportArgumentType]
        cache,
        {},
    )
    assessor._inventory = lambda repo, revision: old["files"]

    def target(provider: str, repo: str, sha: str) -> Target:
        return Target(provider, repo, sha, "2026-12-25", None, None, "u")

    model = Item(
        "model",
        "huggingface",
        "o/r",
        OLD,
        target("huggingface", "o/r", NEW),
        old["identity"]["slug"],
    )
    source = Item(
        "source", "github", "o/kit", KIT_PINNED, target("github", "o/kit", KIT_HEAD)
    )
    result = Assessment("recipe", items=[source, model] if kit_moves else [model])
    proposed = copy.deepcopy(recipe)

    def download(request: Request, *_: Any, **__: Any) -> io.BytesIO:
        assert isinstance(kits, dict)
        return io.BytesIO(kit_archive(kits[request.full_url.rsplit("/", 1)[1]]))

    with patched_open(download if isinstance(kits, dict) else kits):
        assessor._model(model, recipe, proposed, result, {})
    return result, proposed["models"][0]["model"]["slug"]


OLD_SLUG = "demo-" + OLD[:8]


def test_a_model_the_kit_pins_does_not_move_without_the_kit(tmp_path: Path) -> None:
    kit = {"install.sh": f'HF_REV="{OLD}"\nSIZE0=105694580736\n'}
    result, runs = move(tmp_path, {KIT_PINNED: kit})
    assert result.reasons
    assert runs == OLD_SLUG


def test_a_model_moves_together_with_a_kit_that_names_the_new_revision(
    tmp_path: Path,
) -> None:
    kits = {
        KIT_PINNED: {"install.sh": f"HF_REV={OLD}\n"},
        KIT_HEAD: {"install.sh": f"HF_REV={NEW}\n"},
    }
    result, runs = move(tmp_path, kits, kit_moves=True)
    assert not result.reasons
    assert runs == "demo-new"


@pytest.mark.parametrize(
    "kit",
    [{"install.sh": "hf download o/r\n"}, {"README.md": f"measured at {OLD}\n"}],
    ids=["names-no-revision", "only-documentation-names-it"],
)
def test_a_kit_that_pins_no_revision_leaves_the_model_free(
    tmp_path: Path, kit: dict[str, str]
) -> None:
    result, runs = move(tmp_path, {KIT_PINNED: kit})
    assert not result.reasons
    assert runs == "demo-new"


def test_an_adapter_that_holds_a_digest_of_the_old_weights_keeps_the_model(
    tmp_path: Path,
) -> None:
    result, runs = move(
        tmp_path, {KIT_PINNED: {}}, launcher=f"echo '{OLD_SHA}  x' | sha256sum -c\n"
    )
    assert result.reasons
    assert runs == OLD_SLUG


def test_a_kit_download_that_breaks_off_is_asked_again_next_run(tmp_path: Path) -> None:
    whole = kit_archive({"install.sh": f"HF_REV={OLD}\n" * 50})
    with pytest.raises(UpstreamUnanswered):
        move(tmp_path, lambda *_a, **_k: io.BytesIO(whole[: len(whole) // 2]))


def test_a_kit_commit_is_read_once(tmp_path: Path) -> None:
    kit = {KIT_PINNED: {"install.sh": f"HF_REV={OLD}\n"}}
    first, _ = move(tmp_path, kit, cache=tmp_path / "cache")
    again, _ = move(tmp_path, {}, cache=tmp_path / "cache")
    assert again.reasons == first.reasons

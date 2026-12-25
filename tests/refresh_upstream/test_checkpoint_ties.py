"""A Model stays on the checkpoint its creator's kit or its adapter was made for."""

from __future__ import annotations

import gzip
import io
import json
import tarfile
from collections.abc import Callable
from pathlib import Path
from typing import Any
from unittest.mock import patch
from urllib.request import Request

import pytest
from refresh_helpers import DATE, NEW, OLD, comparison, display_of, files, model_with
from upstream_fakes import patched_open

from recipe_tooling import vendored_upstream
from recipe_tooling.kit_pins.model import kit_of
from recipe_tooling.refresh_upstream.assessment import Assessor
from recipe_tooling.refresh_upstream.catalog_view import Catalog
from recipe_tooling.refresh_upstream.model import Assessment, Target
from recipe_tooling.vendored_upstream import Report, Tree

KIT_PINNED, KIT_HEAD = "1" * 40, "2" * 40
WEIGHTS = "model-00001-of-00002.safetensors"
RENAMED = "model-00001-of-00003.safetensors"
OLD_SHA = "c" * 64


def tar_of(files: dict[str, str]) -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as tar:
        for name, text in files.items():
            info = tarfile.TarInfo(f"kit/{name}")
            info.size = len(text.encode())
            tar.addfile(info, io.BytesIO(text.encode()))
    return buffer.getvalue()


def assess(
    root: Path,
    pinned: str | Callable[..., Any],
    head: str | None = None,
    *,
    launcher: str = "exec engine\n",
    weights: str = WEIGHTS,
    kit_file: str = "install.sh",
    source: str = f"https://github.com/o/kit/tree/{KIT_PINNED}",
    cache: Path | None = None,
) -> Assessment:
    """Assess a recipe whose Model has new weights at NEW, which no recipe catalogues.

    ``pinned`` is what the kit's file says at the pinned commit (or the opener itself),
    ``head`` what it says at the kit's newest commit; ``None`` when the kit did not move.
    """
    (root / "adapters/x").mkdir(parents=True, exist_ok=True)
    (root / "adapters/x/serve").write_text(launcher)
    (root / "adapters/x/Dockerfile").write_text(
        "RUN git clone https://github.com/o/kit /kit\n"
    )
    old = model_with(("README.md", "config.json", WEIGHTS))
    old["source"]["repository"] = "https://huggingface.co/o/r"
    slug = old["identity"]["slug"]
    display = root / "display/models" / f"{slug}.json"
    display.parent.mkdir(parents=True, exist_ok=True)
    display.write_text(json.dumps(display_of(old)))
    selected = [
        {
            "file_id": f["id"],
            "id": f["id"],
            "mount": {"target": "/m"},
            "roles": ["entrypoint"],
        }
        for f in old["files"]
    ]
    recipe: dict[str, Any] = {
        "identity": {"slug": "recipe"},
        "provenance": {"source_reference": source},
        "release": {"version": "1.2.3", "released_at": "2026-11-05"},
        "models": [{"id": "primary", "model": {"slug": slug}, "files": selected}],
        "execution": {"build": {"context": {"path": "adapters/x"}}},
        "topology": {"roles": []},
    }
    catalog = Catalog(root, recipes={"recipe": recipe}, models={slug: old})
    assessor = Assessor(catalog, object(), cache, {})  # pyright: ignore[reportArgumentType]
    heads = {"o/kit": KIT_HEAD if head is not None else KIT_PINNED, "o/r": NEW}
    inventories = {
        OLD: old["files"],
        NEW: files("README.md", "config.json", weights, sha="d" * 64),
    }

    def download(request: Request, *_: Any, **__: Any) -> io.BytesIO:
        text = {KIT_PINNED: pinned, KIT_HEAD: head}[request.full_url.rsplit("/", 1)[1]]
        assert isinstance(text, str)
        return io.BytesIO(gzip.compress(tar_of({kit_file: text})))

    with (
        patch.object(
            Assessor,
            "target",
            lambda _self, provider, repo: Target(
                provider, repo, heads[repo], DATE, None, None, "u"
            ),
        ),
        patch.object(Assessor, "_inventory", lambda _s, _repo, sha: inventories[sha]),
        patched_open(download if isinstance(pinned, str) else pinned),
        patch(
            "recipe_tooling.refresh_upstream.items.compare_commits",
            return_value=comparison(files=("src/engine.py",)),
        ),
        patch(
            "recipe_tooling.refresh_upstream.pinning.follow_huggingface_branch",
            return_value=None,
        ),
        patch(
            "recipe_tooling.refresh_upstream.assessment.Assessor.written_recipe",
            lambda _self, new_recipe, _edits: json.dumps(new_recipe).encode(),
        ),
    ):
        return assessor.assess("recipe")


def refreshed(result: Assessment) -> tuple[str, str]:
    """The kit commit and the Model the prepared recipe names."""
    data = result.edits["recipes/recipe.json"]
    assert data is not None
    recipe = json.loads(data)
    kit = kit_of(recipe)
    assert kit is not None
    return kit[1], recipe["models"][0]["model"]["slug"]


OLD_SLUG = "demo-" + OLD[:8]


def test_a_kit_that_moves_and_still_names_the_revision_leaves_only_the_model(
    tmp_path: Path,
) -> None:
    result = assess(tmp_path, f"HF_REV={OLD}\n", f"HF_REV={OLD}\nTUNED=1\n")
    assert not result.reasons
    assert refreshed(result) == (KIT_HEAD, OLD_SLUG)
    assert set(result.edits) == {"recipes/recipe.json"}


def test_a_model_the_current_kit_names_is_no_drift(tmp_path: Path) -> None:
    assert not assess(tmp_path, f"HF_REV={OLD}\n").drifted


def test_a_model_moves_together_with_a_kit_that_names_the_new_revision(
    tmp_path: Path,
) -> None:
    result = assess(tmp_path, f"HF_REV={OLD}\n", f"HF_REV={NEW}\n")
    assert not result.reasons
    assert refreshed(result) == (KIT_HEAD, "demo-" + NEW[:8])


def test_a_kit_that_leaves_the_revision_for_an_unknown_one_is_a_review(
    tmp_path: Path,
) -> None:
    result = assess(tmp_path, f"HF_REV={OLD}\n", "HF_REV=main\n")
    assert result.reasons
    assert not result.edits


@pytest.mark.parametrize("kit_file", ["install.sh", "README.md"])
def test_a_kit_that_pins_no_revision_leaves_the_model_free(
    tmp_path: Path, kit_file: str
) -> None:
    says = "hf download o/r\n" if kit_file == "install.sh" else f"measured at {OLD}\n"
    result = assess(tmp_path, says, kit_file=kit_file)
    assert not result.reasons
    assert refreshed(result) == (KIT_PINNED, "demo-" + NEW[:8])


@pytest.mark.parametrize(
    ("launcher", "weights"),
    [
        (f"echo '{OLD_SHA}  x' | sha256sum -c\n", WEIGHTS),
        (f"test -f /m/{WEIGHTS}\n", RENAMED),
    ],
    ids=["digest", "file-name"],
)
def test_an_adapter_made_for_the_old_files_keeps_the_model_and_not_the_kit(
    tmp_path: Path, launcher: str, weights: str
) -> None:
    result = assess(tmp_path, "", "", launcher=launcher, weights=weights)
    assert not result.reasons
    assert refreshed(result) == (KIT_HEAD, OLD_SLUG)


def test_a_reference_to_the_model_repository_stays_with_the_kept_model(
    tmp_path: Path,
) -> None:
    """The adapter's own source moves; the recipe's label names the Model it runs."""
    source = f"https://huggingface.co/o/r/tree/{OLD}"
    (tmp_path / "adapters/x").mkdir(parents=True)
    (tmp_path / "adapters/x/vendored-upstream.json").write_text(
        json.dumps({"source": {"repo": "o/kit", "commit": KIT_PINNED}})
    )
    with (
        patch.object(vendored_upstream, "fetch_tree", return_value=Tree({}, True)),
        patch.object(vendored_upstream, "check_adapter", return_value=Report("x")),
    ):
        result = assess(
            tmp_path,
            "",
            "",
            launcher=f"test -f /m/{WEIGHTS}\n",
            weights=RENAMED,
            source=source,
        )
    assert "adapters/x/vendored-upstream.json" in result.edits
    data = result.edits.get("recipes/recipe.json")
    assert data is not None
    assert json.loads(data)["provenance"]["source_reference"] == source


def test_an_adapter_made_for_the_old_files_does_not_follow_the_kits_new_revision(
    tmp_path: Path,
) -> None:
    launcher = f"echo '{OLD_SHA}  x' | sha256sum -c\n"
    result = assess(tmp_path, f"HF_REV={OLD}\n", f"HF_REV={NEW}\n", launcher=launcher)
    assert result.reasons


def test_a_download_cut_inside_a_later_header_is_asked_again(tmp_path: Path) -> None:
    kit = {"a.sh": "x\n", "install.sh": f"HF_REV={OLD}\n"}
    # The first member is a header and one block; the cut leaves half the next header.
    whole, first = tar_of(kit), 2 * tarfile.BLOCKSIZE
    buffer = io.BytesIO()
    with gzip.GzipFile(fileobj=buffer, mode="wb") as stream:
        stream.write(whole[: first + 100])
        stream.flush()
        cut = buffer.tell()
        stream.write(whole[first + 100 :])
    data, cache = buffer.getvalue(), tmp_path / "cache"

    broken = assess(tmp_path, lambda *_a, **_k: io.BytesIO(data[:cut]), cache=cache)
    assert broken.unreachable
    assert not assess(tmp_path, lambda *_a, **_k: io.BytesIO(data), cache=cache).drifted


def test_a_kit_commit_is_read_once(tmp_path: Path) -> None:
    cache = tmp_path / "cache"
    assess(tmp_path, f"HF_REV={OLD}\n", cache=cache)

    def refuse(*_a: Any, **_k: Any) -> io.BytesIO:
        raise AssertionError("read again")

    assert not assess(tmp_path, refuse, cache=cache).drifted

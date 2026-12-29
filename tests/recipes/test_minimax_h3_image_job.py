"""The MiniMax-H3-Image job: inputs, the creator's requests and a dead server."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from types import SimpleNamespace

import pytest
from repo_root import ROOT

from recipe_tooling.qualification.documents import recipe as load_recipe
from recipe_tooling.qualification.documents import recipe_api as load_recipe_api
from vonk_forge_contracts import ImageGenerationApi
from vonk_forge_contracts.api import ApiJobSizeWidthHeight
from vonk_forge_contracts.recipe import RecipeJobSettings

CONTEXT = ROOT / "adapters/image/minimax-h3-image-sglang"


@pytest.fixture
def job(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("h3_image_job", CONTEXT / "job.py")
    assert spec
    assert spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "INPUT_ROOT", tmp_path)
    payloads = {
        "a.png": ("image", "image/png", b"first"),
        "b.png": ("image", "image/png", b"second"),
        "prompt.txt": ("prompt", "text/plain", b"Keep <Picture 1>, use <Picture 2>."),
    }
    files = []
    for name, (slot, media_type, payload) in payloads.items():
        (tmp_path / name).write_bytes(payload)
        files.append(
            {
                "slot": slot,
                "name": name,
                "media_type": media_type,
                "size_bytes": len(payload),
                "sha256": hashlib.sha256(payload).hexdigest(),
            }
        )
    manifest = {
        "schema_version": 1,
        "total_bytes": sum(len(p[2]) for p in payloads.values()),
        "files": files,
    }
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    return module, tmp_path


ARGS = argparse.Namespace(width=2048, height=2048, quality="lossless", seed=42)


def test_edit_request_sends_references_in_order_with_the_pickers_fields(job):
    module, _ = job
    prompt, images = module.load_inputs()
    assert [p.name for p in images] == ["a.png", "b.png"]
    request = module.edit_request(
        module.request_fields(ARGS, prompt), [(p.name, p.read_bytes()) for p in images]
    )
    body = request.data.decode()
    assert request.full_url.endswith("/v1/images/edits")
    assert body.index("first") < body.index("second") < body.index('name="model"')
    for field in (
        'name="size"\r\n\r\n2048x2048',
        'name="seed"\r\n\r\n42',
        'name="generator_device"\r\n\r\ncpu',
    ):
        assert field in body


def test_generation_request_is_the_pickers_json(job):
    module, _ = job
    sent = json.loads(module.generation_request(module.request_fields(ARGS, "a")).data)
    assert sent == {
        "model": "MiniMaxAI/MiniMax-H3-Image",
        "prompt": "a",
        "size": "2048x2048",
        "quality": "lossless",
        "seed": 42,
        "generator_device": "cpu",
        "response_format": "b64_json",
        "output_format": "png",
    }


def test_non_square_size_and_seed_reach_generation_and_edit(job):
    module, _ = job
    args = argparse.Namespace(width=1536, height=1024, quality="lossless", seed=7)
    fields = module.request_fields(args, "a")
    assert fields["size"] == "1536x1024"
    sent = json.loads(module.generation_request(fields).data)
    assert (sent["size"], sent["seed"]) == ("1536x1024", 7)
    prompt, images = module.load_inputs()
    edit_body = module.edit_request(
        module.request_fields(args, prompt), [(images[0].name, images[0].read_bytes())]
    ).data.decode()
    assert 'name="size"\r\n\r\n1536x1024' in edit_body
    assert 'name="seed"\r\n\r\n7' in edit_body


@pytest.mark.parametrize(
    ("width", "height"),
    [(1025, 1024), (1024, 1023), (0, 1024), (16, 1024), (1024, 2080)],
)
def test_dimensions_off_the_32px_grid_or_out_of_bounds_are_refused(job, width, height):
    module, _ = job
    args = argparse.Namespace(width=width, height=height, quality="lossless", seed=42)
    with pytest.raises(SystemExit, match=r"multiples of 32 in 32\.\.2048"):
        module.request_fields(args, "a")


def test_a_server_that_died_fails_the_job_instead_of_waiting(job):
    module, _ = job
    dead = SimpleNamespace(poll=lambda: 1, returncode=1)
    with pytest.raises(SystemExit, match="exited with 1"):
        module.wait_healthy(dead, deadline=module.time.monotonic() + 3600)


def test_recipe_binds_width_height_seed_knobs_matching_api_facts():
    recipe = load_recipe("minimax-h3-image-sglang-single")
    api = load_recipe_api("minimax-h3-image-sglang-single")
    assert api is not None
    assert isinstance(recipe.settings, RecipeJobSettings)
    for name in ("width", "height"):
        knob = recipe.settings.knobs[name]
        assert knob.value == 2048
        assert (knob.minimum, knob.maximum, knob.step) == (32, 2048, 32)
        assert knob.allowed_values is None
    seed = recipe.settings.knobs["seed"]
    assert seed.value == 42
    assert (seed.minimum, seed.maximum) == (0, 2147483647)
    args = {arg.name: arg.setting for arg in recipe.runtime.arguments}
    assert args["width"] == "width"
    assert args["height"] == "height"
    assert args["seed"] == "seed"
    assert isinstance(api.api, ImageGenerationApi)
    assert api.api.seed_knob == "seed"
    assert api.api.image_slot == "image"
    assert isinstance(api.api.size, ApiJobSizeWidthHeight)
    assert api.api.size.width_knob == "width"
    assert api.api.size.height_knob == "height"

"""Contract, check and forward-tolerance tests for job API modes."""

from __future__ import annotations

import copy
import json
import shutil
from pathlib import Path
from typing import Any

import pytest
from documents import model_display, recipe, recipe_display
from pydantic import ValidationError
from repo_root import ROOT

from recipe_tooling.checks import recipe_api as recipe_api_guard
from recipe_tooling.qualification.api_checks import (
    RecipeApiError,
    check_api_models,
    check_recipe_api,
    served_capabilities,
)
from vonk_forge_contracts import (
    CapabilityName,
    ImageGenerationApi,
    ModelDisplay,
    RecipeApi,
    UnrecognisedApiBlock,
    VideoGenerationApi,
    published_json,
    read_recipe_api,
)
from vonk_forge_contracts.unrecognised import read_context

EXAMPLES = ROOT / "contracts/src/vonk_forge_contracts/examples"


def _json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _minimax_fl2va_api() -> dict[str, Any]:
    return {
        "kind": "recipe-api",
        "identity": {
            "publisher": "vonk-forge",
            "slug": "minimax-h3-fl2va-diffusers-single",
        },
        "api": {
            "mode": "video_generation",
            "prompt_slot": "prompt",
            "output_slot": "video",
            "first_frame_slot": "first-image",
            "last_frame_slot": "last-image",
            "reference_slot": None,
            "references_exclude_frames": False,
            "size": {
                "kind": "width_height_knobs",
                "width_knob": "width",
                "height_knob": "height",
            },
            "length": {"kind": "frames_knob", "knob": "num-frames", "fps": 24},
            "seed_knob": "seed",
        },
        "option_choices": [],
    }


def _minimax_image_api() -> dict[str, Any]:
    return {
        "kind": "recipe-api",
        "identity": {
            "publisher": "vonk-forge",
            "slug": "minimax-h3-image-sglang-single",
        },
        "api": {
            "mode": "image_generation",
            "prompt_slot": "prompt",
            "image_slot": "image",
            "output_slot": "image",
            "size": {
                "kind": "width_height_knobs",
                "width_knob": "width",
                "height_knob": "height",
            },
            "seed_knob": "seed",
        },
        "option_choices": [],
    }


def test_video_generation_api_matches_minimax_fl2va_and_full() -> None:
    fl2va = recipe("minimax-h3-fl2va-diffusers-single")
    api = RecipeApi.model_validate(_minimax_fl2va_api())
    assert isinstance(api.api, VideoGenerationApi)
    check_recipe_api(fl2va, api)
    models = [model_display(s.model.slug) for s in fl2va.models]
    check_api_models(fl2va, api, models)
    assert read_recipe_api(published_json(api)) == api

    full = recipe("minimax-h3-diffusers-single")
    full_raw = _minimax_fl2va_api()
    full_raw["identity"]["slug"] = "minimax-h3-diffusers-single"
    full_raw["api"]["reference_slot"] = "references"
    full_raw["api"]["references_exclude_frames"] = True
    full_api = RecipeApi.model_validate(full_raw)
    check_recipe_api(full, full_api)
    check_api_models(full, full_api, [model_display(s.model.slug) for s in full.models])


def test_image_generation_api_matches_minimax_image_and_size_knob_recipe() -> None:
    img = recipe("minimax-h3-image-sglang-single")
    api = RecipeApi.model_validate(_minimax_image_api())
    assert isinstance(api.api, ImageGenerationApi)
    check_recipe_api(img, api)
    models = [model_display(s.model.slug) for s in img.models]
    check_api_models(img, api, models)
    assert read_recipe_api(published_json(api)) == api

    nemotron = recipe("nemotron-labs-image-30b-a3b-nvfp4-zacksample-pytorch-single")
    nemotron_api = RecipeApi.model_validate(
        {
            "kind": "recipe-api",
            "identity": {
                "publisher": "vonk-forge",
                "slug": "nemotron-labs-image-30b-a3b-nvfp4-zacksample-pytorch-single",
            },
            "api": {
                "mode": "image_generation",
                "prompt_slot": "prompt",
                "image_slot": None,
                "output_slot": "images",
                "size": {"kind": "size_knob", "knob": "size"},
                "seed_knob": "seed",
            },
            "option_choices": [],
        }
    )
    check_recipe_api(nemotron, nemotron_api)
    shown = recipe_display(nemotron.identity.slug)
    check_api_models(
        nemotron,
        nemotron_api,
        [
            model_display(s.model.slug)
            for s in nemotron.models
            if shown.is_endpoint(s.id)
        ],
    )


def test_video_generation_contract_rejects_invalid_shapes() -> None:
    base = _minimax_fl2va_api()
    bad_blocks: list[dict[str, Any]] = [
        {**base["api"], "first_frame_slot": "prompt"},
        {**base["api"], "last_frame_slot": "first-image"},
        {**base["api"], "references_exclude_frames": True},
        {
            **base["api"],
            "size": {
                "kind": "width_height_knobs",
                "width_knob": "width",
                "height_knob": "width",
            },
        },
        {**base["api"], "seed_knob": "width"},
        {
            **base["api"],
            "length": {"kind": "frames_knob", "knob": "num-frames", "fps": 0},
        },
        {**base["api"], "size": {"kind": "fixed", "width": 0, "height": 544}},
    ]
    for block in bad_blocks:
        with pytest.raises(ValidationError):
            RecipeApi.model_validate({**base, "api": block})


def test_image_generation_contract_rejects_invalid_shapes() -> None:
    base = _minimax_image_api()
    for block in (
        {**base["api"], "image_slot": "prompt"},
        {
            **base["api"],
            "size": {"kind": "size_knob", "knob": "seed"},
            "seed_knob": "seed",
        },
    ):
        with pytest.raises(ValidationError):
            RecipeApi.model_validate({**base, "api": block})


def test_check_recipe_api_rejects_mismatched_slots_knobs_and_adapters() -> None:
    fl2va = recipe("minimax-h3-fl2va-diffusers-single")
    base = _minimax_fl2va_api()
    for patch, pattern in (
        ({"prompt_slot": "first-image", "first_frame_slot": None}, "prompt_slot"),
        ({"output_slot": "missing"}, "output_slot"),
        ({"first_frame_slot": "missing"}, "first_frame_slot"),
        ({"reference_slot": "missing"}, "reference_slot"),
        (
            {
                "size": {
                    "kind": "width_height_knobs",
                    "width_knob": "missing",
                    "height_knob": "height",
                }
            },
            "width_knob",
        ),
        ({"size": {"kind": "size_knob", "knob": "width"}}, "size knob"),
        (
            {"length": {"kind": "frames_knob", "knob": "missing", "fps": 24}},
            "length knob",
        ),
        ({"seed_knob": "missing"}, "seed_knob"),
    ):
        api = RecipeApi.model_validate({**base, "api": {**base["api"], **patch}})
        with pytest.raises(RecipeApiError, match=pattern):
            check_recipe_api(fl2va, api)

    # Video block on an image-job recipe is refused.
    img = recipe("minimax-h3-image-sglang-single")
    wrong_adapter = copy.deepcopy(base)
    wrong_adapter["identity"]["slug"] = img.identity.slug
    with pytest.raises(RecipeApiError, match="video-job"):
        check_recipe_api(img, RecipeApi.model_validate(wrong_adapter))

    # Image block on a video-job recipe is refused.
    wrong_img = _minimax_image_api()
    wrong_img["identity"]["slug"] = fl2va.identity.slug
    with pytest.raises(RecipeApiError, match="image-job"):
        check_recipe_api(fl2va, RecipeApi.model_validate(wrong_img))


def test_check_api_models_enforces_generator_capabilities() -> None:
    fl2va = recipe("minimax-h3-fl2va-diffusers-single")
    api = RecipeApi.model_validate(_minimax_fl2va_api())
    text_only = ModelDisplay.model_validate(
        {
            **_json(EXAMPLES / "model-display.json"),
            "modalities": ["text"],
            "capabilities": ["chat"],
        }
    )
    with pytest.raises(RecipeApiError, match="video-generation"):
        check_api_models(fl2va, api, [text_only])

    img = recipe("minimax-h3-image-sglang-single")
    img_api = RecipeApi.model_validate(_minimax_image_api())
    gen_only = ModelDisplay.model_validate(
        {
            **_json(EXAMPLES / "model-display.json"),
            "modalities": ["image"],
            "capabilities": ["image-generation"],
        }
    )
    # minimax-h3-image declares image_slot, so the Model must declare image-editing too.
    with pytest.raises(RecipeApiError, match="image-editing"):
        check_api_models(img, img_api, [gen_only])


def test_served_capabilities_keeps_generator_capabilities_unchanged() -> None:
    api = RecipeApi.model_validate(_minimax_fl2va_api())
    caps = (CapabilityName.AUDIO_GENERATION, CapabilityName.VIDEO_GENERATION)
    assert served_capabilities(caps, api) == caps


def test_recipe_api_guard_allows_job_recipes_with_and_without_api_file(
    tmp_path: Path,
) -> None:
    slug = "minimax-h3-fl2va-diffusers-single"
    doc = recipe(slug)
    for rel in (
        f"recipes/{slug}.json",
        f"display/recipes/{slug}.json",
        *(f"models/{m.model.slug}.json" for m in doc.models),
        *(f"display/models/{m.model.slug}.json" for m in doc.models),
    ):
        target = tmp_path / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / rel, target)

    # Optional: missing api/recipes/<slug>.json is allowed for a job recipe.
    assert recipe_api_guard.problems(tmp_path, [slug]) == []

    # Valid api/recipes/<slug>.json is accepted.
    api_path = tmp_path / f"api/recipes/{slug}.json"
    api_path.parent.mkdir(parents=True, exist_ok=True)
    api_path.write_text(json.dumps(_minimax_fl2va_api()), encoding="utf-8")
    assert recipe_api_guard.problems(tmp_path, [slug]) == []

    # Invalid api/recipes/<slug>.json is refused.
    bad = _minimax_fl2va_api()
    bad["api"]["seed_knob"] = "missing"
    api_path.write_text(json.dumps(bad), encoding="utf-8")
    found = recipe_api_guard.problems(tmp_path, [slug])
    assert len(found) == 1
    assert "seed_knob" in found[0]


def test_unknown_future_job_mode_stays_unrecognised_for_older_readers() -> None:
    raw = _minimax_fl2va_api()
    raw["api"]["mode"] = "music_generation"
    with pytest.raises(ValidationError):
        RecipeApi.model_validate(raw)
    parsed = RecipeApi.model_validate(raw, extra="ignore", context=read_context())
    assert isinstance(parsed.api, UnrecognisedApiBlock)
    assert parsed.api.mode == "music_generation"
    assert served_capabilities([CapabilityName.AUDIO_GENERATION], parsed) == (
        CapabilityName.AUDIO_GENERATION,
    )

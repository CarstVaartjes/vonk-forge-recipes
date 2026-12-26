"""Nonfitting dual recipes must expose their demand instead of waiving it."""

import pytest
from catalog_documents import catalog_models
from repo_root import ROOT
from warning_asserts import assert_warns, declare_peak, disagreement_texts

from recipe_tooling.qualification.memory_need.args import (
    memory_variants,
    rank_weight_bytes,
)
from recipe_tooling.qualification.memory_need.constants import (
    LIMIT_BYTES,
    OVERHEAD_BYTES,
)
from recipe_tooling.qualification.memory_need.evidence import load_inputs
from recipe_tooling.qualification.memory_need.need import (
    calculate_need,
    declaration_problems,
    per_rank_need,
)
from recipe_tooling.qualification.memory_need.warnings import memory_estimate_warnings
from recipe_tooling.qualification.recipe_source import read_recipe_document
from vonk_forge_contracts import RecipeDefinition
from vonk_forge_contracts.recipe import RecipeRuntimeEnvironment

RECIPES = ("glm-5-3-flash-exl3-dflash2-reederey87-vllm-dual",)
POOLED = RECIPES


def recipe_for(slug: str) -> RecipeDefinition:
    return RecipeDefinition.model_validate(
        read_recipe_document(ROOT / "recipes" / f"{slug}.json")
    )


@pytest.mark.parametrize("slug", POOLED)
def test_capacity_profiles_declare_the_loading_floor(slug: str) -> None:
    recipe = recipe_for(slug)
    declare_peak(recipe)
    variants = [recipe]
    variants.extend(
        recipe.with_option_choices({option.name: choice.value})
        for option in recipe.options
        for choice in option.choices
    )
    for variant in variants:
        need = per_rank_need(variant, catalog_models(), load_inputs())
        assert not declaration_problems(variant, need)
        assert (
            disagreement_texts(
                variant, catalog_models(), load_inputs(), document_digest=""
            )
            == []
        )


@pytest.mark.parametrize("slug", POOLED)
@pytest.mark.parametrize("rank", [0, 1])
def test_guard_rejects_hidden_demand(slug: str, rank: int) -> None:
    recipe = recipe_for(slug)
    need = per_rank_need(recipe, catalog_models(), load_inputs())
    declare_peak(recipe, need.peak_bytes)
    memory = recipe.topology.roles[rank].resources.memory
    memory.peak_bytes = need.peak_bytes - 1
    assert any("peak understates" in p for p in declaration_problems(recipe, need))
    assert_warns(
        memory_estimate_warnings(
            recipe, catalog_models(), load_inputs(), document_digest=""
        ),
        "peak understates",
    )
    # The reserve is informational: the proven GLM 5.3 Flash EXL3 dual runs
    # with 2 GB, under the 2 GiB platform floor that admission holds itself.
    memory.peak_bytes = need.peak_bytes
    memory.reserve_bytes = 2_000_000_000
    assert declaration_problems(recipe, need) == []
    assert (
        disagreement_texts(recipe, catalog_models(), load_inputs(), document_digest="")
        == []
    )


def test_loading_floor_does_not_double_count_the_fraction_draft_term() -> None:
    recipe = recipe_for(RECIPES[0])
    need = per_rank_need(recipe, catalog_models(), load_inputs())
    # The old 17 GB measurement was outside a utilization budget, not another
    # model beside the explicitly selected target/draft weight bytes.
    assert need.peak_bytes > 100_000_000_000
    assert need.peak_bytes < 125_650_657_280


@pytest.mark.parametrize("slug", RECIPES)
def test_lower_fraction_cannot_hide_selected_weight_or_absolute_kv_floor(
    slug: str,
) -> None:
    recipe = recipe_for(slug)
    fraction = next(
        a for a in recipe.runtime.arguments if a.name == "gpu-memory-utilization"
    )
    fraction.value = "0.10"
    need = per_rank_need(recipe, catalog_models(), load_inputs())
    assert need.peak_bytes > LIMIT_BYTES


@pytest.mark.parametrize("slug", RECIPES)
def test_four_rank_memory_projection_with_retuned_budget(slug: str) -> None:
    # Memory projection only. A distinct four-Spark recipe must also port the
    # GLM TP2-only launcher and validate the actual startup/context fit.
    recipe = recipe_for(slug)
    recipe.topology.node_count = 4
    recipe.topology.parallelism.tensor = 4
    recipe.topology.roles[1].count = 3
    next(
        a for a in recipe.runtime.arguments if a.name == "tensor-parallel-size"
    ).value = 4
    next(
        a for a in recipe.runtime.arguments if a.name == "gpu-memory-utilization"
    ).value = "0.60"
    recipe = RecipeDefinition.model_validate(recipe.model_dump(mode="json"))
    need = per_rank_need(recipe, catalog_models(), load_inputs())
    assert need.fits
    assert need.verdict == "fits 4 Sparks"


ENGRAM = "deepseek-v4-1-flash-exl3-mia-dual"


def test_every_selected_engram_file_is_excluded_from_per_rank_need() -> None:
    # Owner rule (2026-10-26): Engram tables are never memory usage. Any recipe
    # selecting a known Engram file is covered without registration.
    models, inputs = catalog_models(), load_inputs()
    inflated = {
        digest: model.model_copy(
            update={
                "files": [
                    item.model_copy(update={"size_bytes": item.size_bytes * 10})
                    if item.sha256 in inputs.engram_files
                    else item
                    for item in model.files
                ]
            }
        )
        for digest, model in models.items()
    }
    checked = 0
    for path in sorted((ROOT / "recipes").glob("*.json")):
        recipe = RecipeDefinition.model_validate(read_recipe_document(path))
        if recipe.runtime.engine not in {"vllm", "sglang"} or not any(
            item.sha256 in inputs.engram_files
            for selection in recipe.models
            for item in models[selection.model.content_sha256].files
            if item.id in {f.file_id for f in selection.files}
        ):
            continue
        for variant in memory_variants(recipe):
            if variant.topology.node_count == 1:
                assert calculate_need(variant, models, inputs) == calculate_need(
                    variant, inflated, inputs
                ), path.stem
            else:
                assert (
                    per_rank_need(variant, models, inputs).peak_bytes
                    == per_rank_need(variant, inflated, inputs).peak_bytes
                ), path.stem
        checked += 1
    assert checked > 0


def test_single_spark_calculator_excludes_engram_files() -> None:
    # No single-Spark vLLM/SGLang recipe selects an Engram file today; mark
    # the Mosaic recipe's largest weight file as one to exercise the path.
    models, inputs = catalog_models(), load_inputs()
    recipe = recipe_for("glm-5-3-flash-exl3-mosaic-12l-0xsero-sglang-single")
    need = calculate_need(recipe, models, inputs)
    ids = {f.file_id for f in recipe.models[0].files}
    largest = max(
        (
            f
            for f in models[recipe.models[0].model.content_sha256].files
            if f.id in ids and "weights" in f.roles
        ),
        key=lambda f: f.size_bytes,
    )
    marked = inputs.model_copy(
        update={"engram_files": {**inputs.engram_files, largest.sha256: "test"}}
    )
    assert (
        need.weights_bytes - calculate_need(recipe, models, marked).weights_bytes
        == largest.size_bytes
    )


def test_a_component_that_only_supplies_tables_has_no_cache() -> None:
    models, inputs = catalog_models(), load_inputs()
    recipe = recipe_for("glm-5-3-flash-exl3-mosaic-12l-0xsero-sglang-single")
    primary = recipe.models[0]
    file = next(
        f
        for f in models[primary.model.content_sha256].files
        if "weights" in f.roles and f.id in {s.file_id for s in primary.files}
    )
    selected = next(s for s in primary.files if s.file_id == file.id)
    second = primary.model_copy(update={"id": "second", "files": [selected]})
    both = recipe.model_copy(update={"models": [primary, second]})
    tables = inputs.model_copy(
        update={"engram_files": {**inputs.engram_files, file.sha256: "test"}}
    )
    alone = calculate_need(recipe, models, tables)
    assert calculate_need(both, models, tables) == alone
    # The same component with that file in memory is a model that runs.
    assert calculate_need(both, models, inputs).kv_bytes == 2 * alone.kv_bytes


def test_proven_mia_engram_dual_fits_without_its_engram_shards() -> None:
    # Hardware-passed (aa385fa2) with a 120,370,379,081-byte peak.
    recipe = recipe_for(ENGRAM)
    models, inputs = catalog_models(), load_inputs()
    need = per_rank_need(recipe, models, inputs)
    target = models[recipe.models[0].model.content_sha256]
    ids = {f.file_id for f in recipe.models[0].files}
    loaded = sum(
        f.size_bytes for f in target.files if f.id in ids and "weights" in f.roles
    )
    assert need.fits
    assert need.peak_bytes == (loaded + 1) // 2 + 2_684_354_560 + OVERHEAD_BYTES
    # Fault injection: counted as weights, the Engram shards cannot fit.
    assert not per_rank_need(
        recipe, models, inputs.model_copy(update={"engram_files": {}})
    ).fits


def test_explicit_row_cache_is_charged_per_rank() -> None:
    models, inputs = catalog_models(), load_inputs()
    four = recipe_for("deepseek-v4-1-flash-1017-mia-sglang-four")
    floor = per_rank_need(four, models, inputs).peak_bytes
    cache = next(e for e in four.runtime.environment if e.name == "DSV41_CACHE_GIB")
    assert cache.value == "4"
    cache.value = "0"
    # Four Sparks, one rank each: 4 GiB of row cache per rank.
    assert floor - per_rank_need(four, models, inputs).peak_bytes == 4 * 2**30
    # Unset or zero counts nothing; an explicit size is a memory setting.
    recipe = recipe_for(ENGRAM)
    floor = per_rank_need(recipe, models, inputs).peak_bytes
    recipe.runtime.environment = [
        e for e in recipe.runtime.environment if e.name != "DSV41_CACHE_GIB"
    ]
    assert per_rank_need(recipe, models, inputs).peak_bytes == floor
    recipe.runtime.environment.append(
        RecipeRuntimeEnvironment(name="DSV41_CACHE_GIB", value="8")
    )
    assert per_rank_need(recipe, models, inputs).peak_bytes - floor == 8 * 2**30


PLE_TABLE_BYTES = 51_200_245_760  # 320,001,536 rows x 160 B in model-fp8-mtp-ple


def rank_weights(slug: str, **choices: str) -> int:
    recipe = recipe_for(slug)
    if choices:
        recipe = recipe.with_option_choices(choices)
    return rank_weight_bytes(recipe, catalog_models(), load_inputs())


def without_disk_residency(slug: str) -> int:
    inputs = load_inputs().model_copy(update={"disk_resident_bytes": {}})
    return rank_weight_bytes(recipe_for(slug), catalog_models(), inputs)


def test_disk_resident_table_leaves_only_the_single_that_reads_it_from_disk() -> None:
    # Residency is a launch property (QWEN4EXP_PLE_MMAP=1), not a file property.
    single = "qwen3-8-flash-next-nvfp4-tonyd2wild-vllm-single"
    assert without_disk_residency(single) - rank_weights(single) == PLE_TABLE_BYTES
    # The dual's base launch does not read the table from disk: weights unchanged.
    dual = "qwen3-8-flash-next-nvfp4-tonyd2wild-vllm-dual"
    assert rank_weights(dual) == without_disk_residency(dual)
    assert 66.3e9 < rank_weights(dual) < 66.4e9
    # A recipe selecting the same file under another engine is unchanged.
    sglang = "qwen3-8-flash-next-nvfp4-r0b0tlab-sglang-single"
    assert rank_weights(sglang) == without_disk_residency(sglang)


FP4_LOCAL_TABLE_BYTES = 28_800_138_244  # ngram_embedding tensors, shards 15-21


@pytest.mark.parametrize(
    ("slug", "table_bytes"),
    [
        # The creators' VLLM_PLE_TABLE_MEMORY=disk: b12x reads the table from disk.
        ("qwen3-8-flash-next-nvfp4-eugr-vllm-single", FP4_LOCAL_TABLE_BYTES),
        ("qwen3-8-flash-next-fp4-local-vcruz-vllm-single", FP4_LOCAL_TABLE_BYTES),
        # NVIDIA's own shared table and eugr's additional-config device stay resident.
        ("qwen3-8-flash-next-fp4-local-nvidia-vllm-dual", 0),
        ("qwen3-8-flash-next-nvfp4-eugr-vllm-dual", 0),
    ],
)
def test_ple_disk_table_is_not_resident(slug: str, table_bytes: int) -> None:
    assert without_disk_residency(slug) - rank_weights(slug) == table_bytes


def test_four_table_option_keeps_the_table_resident() -> None:
    four = "qwen3-8-flash-next-nvfp4-tonyd2wild-vllm-four"
    disk = rank_weights(four, table="disk")
    memory = rank_weights(four, table="memory")
    assert memory - disk == (PLE_TABLE_BYTES + 3) // 4

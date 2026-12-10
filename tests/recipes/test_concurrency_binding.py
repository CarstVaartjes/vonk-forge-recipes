"""A change never leaves a recipe's concurrency argument newly unbound.

GLM 5.3 Flash NVFP4 four declared a concurrency of 6 while a modification turned its
bound ``--max-num-seqs`` into a literal 64 (the creator raised it): two owners of one
fact had drifted.
"""

from __future__ import annotations

from repo_root import ROOT

from recipe_tooling.checks.concurrency_binding import regressions
from recipe_tooling.qualification.documents import recipe
from vonk_forge_contracts import RecipeDefinition

GLM_FOUR = "glm-5-3-flash-nvfp4-vllm-four"
# Its ``slots=single`` choice adds a literal ``--parallel 1`` the base launch lacks.
MIA_SLOTS = "qwen3-6-27b-ud-q8-k-xl-llama-cpp-mia-single"


def _literal(document: RecipeDefinition) -> RecipeDefinition:
    arguments = [
        argument.model_copy(update={"setting": None, "value": 64})
        if argument.name == "max-num-seqs"
        else argument
        for argument in document.runtime.arguments
    ]
    return document.model_copy(
        update={"runtime": document.runtime.model_copy(update={"arguments": arguments})}
    )


def _without_choice_parallel(document: RecipeDefinition) -> RecipeDefinition:
    options = [
        option.model_copy(
            update={
                "choices": [
                    choice.model_copy(
                        update={
                            "args": [a for a in choice.args if a.name != "parallel"]
                        }
                    )
                    for choice in option.choices
                ]
            }
        )
        for option in document.options
    ]
    return document.model_copy(update={"options": options})


def test_a_change_that_unbinds_the_argument_is_refused() -> None:
    bound = recipe(GLM_FOUR, ROOT)
    assert regressions(bound, bound) == []
    assert len(regressions(bound, _literal(bound))) == 1
    assert len(regressions(None, _literal(bound))) == 1  # an added recipe


def test_a_literal_the_base_already_had_is_allowed() -> None:
    literal = _literal(recipe(GLM_FOUR, ROOT))
    assert regressions(literal, literal) == []


def test_a_choice_that_adds_a_literal_argument_is_refused() -> None:
    head = recipe(MIA_SLOTS, ROOT)
    assert len(regressions(_without_choice_parallel(head), head)) == 1
    assert regressions(head, head) == []


def test_renaming_an_option_that_carries_a_literal_is_allowed() -> None:
    head = recipe(MIA_SLOTS, ROOT)
    renamed = head.model_copy(
        update={
            "options": [
                option.model_copy(update={"name": f"{option.name}x"})
                for option in head.options
            ]
        }
    )
    assert regressions(renamed, head) == []

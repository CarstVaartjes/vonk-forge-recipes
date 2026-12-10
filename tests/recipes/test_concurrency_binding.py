"""An added recipe binds its engine's concurrency argument to the ``concurrency`` setting.

GLM 5.3 Flash NVFP4 four declared a concurrency of 6 while its launch passed a literal
``--max-num-seqs 64`` (the creator raised it): two owners of one fact had drifted.
"""

from __future__ import annotations

from repo_root import ROOT

from recipe_tooling.checks.concurrency_binding import problems
from recipe_tooling.qualification.api_checks import unbound_concurrency
from recipe_tooling.qualification.documents import recipe

GLM_FOUR = "glm-5-3-flash-nvfp4-vllm-four"


def test_a_bound_concurrency_argument_passes() -> None:
    assert problems(ROOT, [GLM_FOUR]) == []


def test_a_literal_concurrency_argument_is_refused() -> None:
    document = recipe(GLM_FOUR, ROOT)
    arguments = [
        argument.model_copy(update={"setting": None, "value": 64})
        if argument.name == "max-num-seqs"
        else argument
        for argument in document.runtime.arguments
    ]
    literal = document.model_copy(
        update={"runtime": document.runtime.model_copy(update={"arguments": arguments})}
    )
    assert len(unbound_concurrency(literal)) == 1

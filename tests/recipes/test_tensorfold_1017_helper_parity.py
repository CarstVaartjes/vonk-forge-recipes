"""The DeepSeek 1017 TensorFold adapters carry identical copies of their shared helpers.

A build context cannot share files, so each adapter holds its own copy; these tests keep the copies equal.
Functions are compared by AST (docstrings included), whole files by bytes. Only what is truly identical is
asserted: the dual-Spark Mia adapter differs in `prepare_rank` (no parity layout), and bertholomus differs in the rest."""

import ast

import pytest
from repo_root import ROOT

ADAPTERS = ROOT / "adapters/deepseek"
ALL = [
    "bertholomus-1017-tensorfold-tp4",
    "blackfold-1017-tensorfold-tp2",
    "mia-1017-tensorfold-dual",
    "mia-1017-tensorfold-four",
    "tonyd2wild-1017-tensorfold-tp2",
    "tonyd2wild-1017-tensorfold-tp4",
]
PARITY_RANK = [name for name in ALL if name != "mia-1017-tensorfold-dual"]


def function(adapter: str, filename: str, name: str) -> str:
    tree = ast.parse((ADAPTERS / adapter / filename).read_text())
    found = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name]
    assert len(found) == 1, f"{adapter}/{filename} must define {name} once"
    return ast.dump(found[0])


@pytest.mark.parametrize(
    ("filename", "name", "adapters"),
    [
        ("launcher.py", "fabric", ALL),
        ("prepare_cache.py", "sync_dir", ALL),
        ("prepare_cache.py", "atomic_bytes", ALL),
        ("prepare_cache.py", "rank_cache_valid", ALL),
        ("prepare_cache.py", "prepare_rank", PARITY_RANK),
    ],
)
def test_shared_function_is_identical(
    filename: str, name: str, adapters: list[str]
) -> None:
    dumps = {adapter: function(adapter, filename, name) for adapter in adapters}
    assert len(set(dumps.values())) == 1, f"{name} differs between {sorted(dumps)}"


def test_tensorfold_serve_is_byte_identical() -> None:
    reference = (ADAPTERS / ALL[0] / "tensorfold-serve").read_bytes()
    for adapter in ALL:
        assert (ADAPTERS / adapter / "tensorfold-serve").read_bytes() == reference, (
            adapter
        )


@pytest.mark.parametrize("name", ["sync_dir", "atomic_bytes", "model_view"])
def test_inkling_small_serve_reuses_the_checkpoint_view_helpers(name: str) -> None:
    """Rank 0 of Inkling 2 Small serves a symlink view with the kit's chat template: the same helpers."""
    reference = function("mia-1017-tensorfold-dual", "prepare_cache.py", name)
    tree = ast.parse(
        (ROOT / "adapters/inkling/mia-small-tensorfold/tensorfold-serve").read_text()
    )
    found = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name]
    assert len(found) == 1
    assert ast.dump(found[0]) == reference

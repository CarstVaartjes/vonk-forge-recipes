"""The Ling 3.3 Flash launcher serves the creator's hybrid checkpoint, built once per Spark from the two Models.

The creator's own ``merge_fp8_trunk.py`` runs here on tiny shards, through ``prepare_checkpoint.py`` as in the image.
"""

import json
import os
import struct
import subprocess
import sys
from pathlib import Path

import pytest
from repo_root import ROOT

from tests.documents import model, recipe

SLUG = "ling-3-3-flash-nvfp4-fp8-1890peachypeachy-vllm-four"
ADAPTER = ROOT / "adapters/ling/1890peachypeachy-ling33-flash-four"
EXPERT = "model.layers.4.mlp.experts.0.up_proj.weight"
TRUNK = "model.layers.4.attention.dense.weight"
RUN = """
import sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from prepare_checkpoint import prepare
print(prepare(*map(Path, sys.argv[2:6])))
"""


def _shard(path: Path, tensors: dict[str, bytes]) -> None:
    header, offset = {}, 0
    for name, data in tensors.items():
        header[name] = {
            "dtype": "U8",
            "shape": [len(data)],
            "data_offsets": [offset, offset + len(data)],
        }
        offset += len(data)
    encoded = json.dumps(header).encode()
    path.write_bytes(
        struct.pack("<Q", len(encoded)) + encoded + b"".join(tensors.values())
    )


def _tensors(path: Path) -> dict[str, bytes]:
    data = path.read_bytes()
    start = 8 + struct.unpack("<Q", data[:8])[0]
    return {
        name: data[start + entry["data_offsets"][0] : start + entry["data_offsets"][1]]
        for name, entry in json.loads(data[8:start]).items()
        if name != "__metadata__"
    }


@pytest.fixture
def mounts(tmp_path: Path) -> tuple[Path, Path]:
    experts, trunk = tmp_path / "target", tmp_path / "trunk"
    experts.mkdir()
    trunk.mkdir()
    _shard(experts / "experts-04.safetensors", {EXPERT: b"nvfp4"})
    index = {
        "weight_map": {EXPERT: "experts-04.safetensors", TRUNK: "rest-04.safetensors"}
    }
    (experts / "model.safetensors.index.json").write_text(json.dumps(index))
    (experts / "config.json").write_text('{"quantization_config": {"q": "nvfp4"}}')
    (experts / "tokenizer.json").write_text("tokens")
    _shard(
        trunk / "model-00001-of-00053.safetensors", {EXPERT: b"fp8", TRUNK: b"trunk"}
    )
    (trunk / "config.json").write_text('{"quantization_config": {"q": "fp8"}}')
    return experts, trunk


def _prepare(mounts: tuple[Path, Path], cache: Path, revision: str = "a" * 40) -> Path:
    script = ADAPTER / "scripts/merge_fp8_trunk.py"
    done = subprocess.run(
        [sys.executable, "-c", RUN, ADAPTER, *mounts, cache, script],
        env={
            **os.environ,
            "VONK_MODEL_REVISION": revision,
            "VONK_TRUNK_REVISION": "b" * 40,
        },
        capture_output=True,
        text=True,
        check=True,
    )
    return Path(done.stdout.splitlines()[-1])


def test_the_merge_links_the_experts_and_rewrites_the_trunk(
    mounts: tuple[Path, Path], tmp_path: Path
) -> None:
    merged = _prepare(mounts, tmp_path / "cache")
    index = json.loads((merged / "model.safetensors.index.json").read_text())
    served = {
        name: _tensors(merged / shard)[name]
        for name, shard in index["weight_map"].items()
    }
    assert served == {EXPERT: b"nvfp4", TRUNK: b"trunk"}
    assert (merged / "experts-04.safetensors").is_symlink()
    assert (merged / "tokenizer.json").read_text() == "tokens"
    assert json.loads((merged / "config.json").read_text()) == {
        "quantization_config": {"q": "fp8", "expert_dtype": "nvfp4a16"}
    }


def test_a_finished_checkpoint_is_reused_until_a_revision_moves(
    mounts: tuple[Path, Path], tmp_path: Path
) -> None:
    cache = tmp_path / "cache"
    (cache / "checkpoint.partial").mkdir(parents=True)  # an interrupted first start
    mark = _prepare(mounts, cache) / "mark"
    mark.touch()
    _prepare(mounts, cache)
    assert mark.exists()
    _prepare(mounts, cache, "c" * 40)
    assert not mark.exists()


def test_the_recipe_names_the_revisions_it_mounts() -> None:
    document = recipe(SLUG)
    environment = {item.name: item.value for item in document.runtime.environment}
    revisions = {
        binding.id: model(binding.model.slug).model_dump()["source"]["revision"]
        for binding in document.models
    }
    assert environment["VONK_MODEL_REVISION"] == revisions["primary"]
    assert environment["VONK_TRUNK_REVISION"] == revisions["trunk"]

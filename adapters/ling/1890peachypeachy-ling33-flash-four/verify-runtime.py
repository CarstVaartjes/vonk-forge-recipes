"""Check, while the image is built, what the four-Spark launch relies on without saying so when it is missing."""

from __future__ import annotations

import importlib.metadata as metadata
import inspect
import os
import sys
from pathlib import Path

import vllm

package = Path(vllm.__file__).parent
installed = metadata.version("vllm")
if installed != os.environ["VLLM_VERSION"]:
    raise SystemExit(f"vLLM {installed} is installed, not {os.environ['VLLM_VERSION']}")
registry = (package / "model_executor/models/registry.py").read_text(encoding="utf-8")
if "BailingMoeV3VLForConditionalGeneration" not in registry:
    raise SystemExit("this vLLM build does not register Ling 3.3")

# VLLM_DISABLED_KERNELS ignores a name it does not know, and B12x is what is left once the four are off.
kernels = "".join(
    path.read_text(encoding="utf-8")
    for path in (package / "model_executor/kernels/linear/fp8").glob("*.py")
)
for name in (
    "B12xFp8BlockLinearKernel",
    "CutlassFp8BlockLinearKernel",
    "DeepGemmFp8BlockLinearKernel",
    "FlashInferFp8DeepGemmDynamicBlockLinearKernel",
    "FlashInferTrtllmFp8BlockLinearKernel",
):
    if f"class {name}(" not in kernels:
        raise SystemExit(f"this vLLM build has no {name}")

# The creator's SparkNet plugin replaces these methods; an engine with other parameters would fail on the first collective.
from vllm.distributed.device_communicators.cuda_communicator import CudaCommunicator

before = {name: getattr(CudaCommunicator, name) for name in ("__init__", "all_reduce", "all_gather", "destroy")}
[plugin] = [
    entry for entry in metadata.entry_points(group="vllm.general_plugins") if entry.name == "ling32_sparknet"
]
plugin.load()()
for name, original in before.items():
    patched = getattr(CudaCommunicator, name)
    if patched is original:
        raise SystemExit(f"the SparkNet plugin did not replace CudaCommunicator.{name}")
    if set(inspect.signature(patched).parameters) != set(inspect.signature(original).parameters):
        raise SystemExit(f"the SparkNet plugin does not fit this vLLM's CudaCommunicator.{name}")

import tilelang  # noqa: F401  SparkNet's kernels are TileLang programs
from cuda.bindings import runtime  # noqa: F401  and it reads the GPU through cuda-python
from sparknet.integration.vllm import SparknetOneShotAllReduce
from sparknet.oneshot._proxy import load
from vllm.distributed.parallel_state import in_the_same_node_as

# The plugin makes these two calls only when the engine's process group starts.
inspect.signature(in_the_same_node_as).bind(None, source_rank=0)
inspect.signature(SparknetOneShotAllReduce).bind(
    group=None, device_group=None, device=None, global_ranks=None, nccl_available=True, in_the_same_node=None
)

print("SparkNet proxy ABI", load().roce_abi_version())  # compiled here, once, into SPARKNET_ROCE_CACHE_DIR

sys.path.append("/opt/vonk/bin")
from prepare_checkpoint import MERGE, merge_source

merge_source(MERGE, Path("/tmp"))

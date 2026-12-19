import importlib.metadata as metadata
import os
from pathlib import Path
import torch

assert metadata.version("dgx-spark-networking") == os.environ["SPARKNET_VERSION"]
assert metadata.version("mistral-common") == os.environ["MISTRAL_COMMON_VERSION"]

from sparknet.oneshot._proxy import load as load_sparknet
from sparknet.integration.vllm import SparknetOneShotAllReduce
abi = load_sparknet().roce_abi_version()
print("sparknet v0.9.4 RoCE proxy ABI:", abi, "adapter:", SparknetOneShotAllReduce.backend_name)
assert abi == 10

so_path = Path("/opt/spark-ernie55/native/m5nano_sm121_ops.so")
assert so_path.is_file(), f"missing {so_path}"
torch.ops.load_library(str(so_path))
for op_name in (
    "moe_reserve_workspace",
    "moe_mxfp4_forward",
    "cake_gdp_mtp",
    "gdp_prefill_in_pool",
    "mxfp4_linear",
    "wide_write_read_rmsnorm_mxfp8",
):
    assert hasattr(torch.ops.m5nano_sm121, op_name), f"missing op {op_name}"

from vllm.tokenizers.mistral import MistralTokenizer  # noqa: F401
from vllm.model_executor.layers.quantization import get_quantization_config
from vllm.v1.attention.backends.registry import AttentionBackendEnum
from vllm.model_executor.models import ModelRegistry

get_quantization_config("mistral_modelopt_mxfp8_mxfp4_mxfp8_routed_experts")
get_quantization_config("mistral_bf16_mxfp4_mxfp8_routed_experts")
AttentionBackendEnum.MISTRAL_SPARSE_MQA.get_class()
for arch in (
    "MistralLarge5ForCausalLM",
    "MistralLarge5ForConditionalGeneration",
    "MistralLarge5MTP",
):
    cls = ModelRegistry._try_load_model_cls(arch)
    assert cls is not None, f"failed to load {arch}"
    print("Resolved", arch, "->", cls)

print("spark-m5nano build verification passed")

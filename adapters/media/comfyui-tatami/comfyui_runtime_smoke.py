"""CPU smoke: the pinned ComfyUI registers every node the Tatami workflow uses."""

import asyncio
import json
import sys
from pathlib import Path

# model_management may query the current device unless ComfyUI is put in CPU mode.
sys.argv.insert(1, "--cpu")

import comfy.options

# ComfyUI parses command-line flags only when its entry point opts in.
comfy.options.enable_args_parsing()
from comfy.cli_args import args

assert args.cpu

import comfy.quant_ops
import nodes

# The transformer is an INT8 tensorwise ConvRot checkpoint, loaded by stock ComfyUI.
assert "int8_tensorwise" in comfy.quant_ops.QUANT_ALGOS

failed = asyncio.run(nodes.init_extra_nodes(init_custom_nodes=False, init_api_nodes=False))
workflow = json.loads(
    (Path(__file__).parent / "comfy-tatami-i2mat.json").read_text(encoding="utf-8")
)
needed = {node["class_type"] for node in workflow["prompt"].values()}
missing = sorted(needed - set(nodes.NODE_CLASS_MAPPINGS))
assert not missing, f"pinned ComfyUI lacks {missing}; failed extras: {failed}"

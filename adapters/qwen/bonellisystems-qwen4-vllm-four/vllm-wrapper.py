#!/usr/bin/env python3
"""Bind Controller placement to bonellisystems' Qwen4 vLLM TP=4 native-mp launch.

The kit starts ranks 1-3 with ``--headless`` and rank 0 as the API server, all with
``--nnodes 4 --node-rank N --master-addr --master-port``. The Controller renders the
ranks; this wrapper checks its rendezvous and fabric, pins the node address, adds the
master address and port, makes the cache directories and execs vLLM through the peer
watch. Every engine option comes from the authored Recipe.
"""

from __future__ import annotations

import os
import shutil
import sys
from ipaddress import ip_address
from pathlib import Path

sys.path.append(os.path.dirname(os.path.abspath(__file__)))  # peer_watch.py sits next to this launcher
import peer_watch

CACHE_ENV = (
    "HOME",
    "XDG_CACHE_HOME",
    "XDG_CONFIG_HOME",
    "HF_HOME",
    "VLLM_CACHE_ROOT",
    "TRITON_CACHE_DIR",
    "FLASHINFER_WORKSPACE_BASE",
    "TORCH_HOME",
    "TORCH_EXTENSIONS_DIR",
    "TORCHINDUCTOR_CACHE_DIR",
    "CUDA_CACHE_PATH",
)


def _value(arguments: list[str], option: str) -> str | None:
    if option not in arguments:
        return None
    index = arguments.index(option)
    if index + 1 >= len(arguments):
        raise SystemExit(f"{option} requires a value")
    return arguments[index + 1]


arguments = sys.argv[1:]
node_count = _value(arguments, "--nnodes")
node_rank = _value(arguments, "--node-rank")
mechanism = _value(arguments, "--distributed-executor-backend")
headless = "--headless" in arguments

local_address = os.environ.get("VONK_LOCAL_ADDR")
master_address = os.environ.get("VONK_MASTER_ADDR")
master_port = os.environ.get("VONK_MASTER_PORT")
fabric_names = (
    "NCCL_SOCKET_IFNAME",
    "NCCL_IB_HCA",
    "NCCL_IB_GID_INDEX",
    "GLOO_SOCKET_IFNAME",
)
try:
    if (
        mechanism != "mp"
        or node_count != "4"
        or node_rank not in {"0", "1", "2", "3"}
        or headless != (node_rank != "0")
        or not local_address
        or not master_address
        or not master_port
        or any(not os.environ.get(name) for name in fabric_names)
        or not master_port.isascii()
        or not master_port.isdigit()
        or not 1024 <= int(master_port) <= 65535
    ):
        raise ValueError
    ip_address(local_address)
    ip_address(master_address)
except ValueError:
    raise SystemExit(
        "the four-Spark vLLM TP=4 launch requires exact Controller rendezvous, ranks, and fabric"
    ) from None

for name in CACHE_ENV:
    if os.environ.get(name):
        Path(os.environ[name]).mkdir(parents=True, exist_ok=True)

os.environ["VLLM_HOST_IP"] = local_address
os.environ["MASTER_ADDR"] = master_address
os.environ["MASTER_PORT"] = master_port
arguments.extend(("--master-addr", master_address, "--master-port", master_port))

vllm = shutil.which("vllm")
if vllm is None:
    raise SystemExit("the pinned vLLM executable is missing")
peer_watch.exec_engine(vllm, (vllm, *arguments))

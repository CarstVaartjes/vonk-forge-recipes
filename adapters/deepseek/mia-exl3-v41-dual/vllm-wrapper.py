#!/usr/bin/env python3
"""Bind Controller placement to MiaAI-Lab's native-mp DeepSeek V4.1 EXL3 TP2 runtime."""

from __future__ import annotations

import os
import sys
from ipaddress import ip_address
from pathlib import Path

sys.path.append(os.path.dirname(os.path.abspath(__file__)))  # peer_watch.py sits next to this launcher
import peer_watch

TARGET = Path("/models/target")
ENGRAM = Path("/models/engram")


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
    "TP_SOCKET_IFNAME",
    "GLOO_SOCKET_IFNAME",
)
try:
    if (
        mechanism != "mp"
        or node_count != "2"
        or node_rank not in {"0", "1"}
        or headless != (node_rank == "1")
        or not local_address
        or not master_address
        or not master_port
        or any(not os.environ.get(name) for name in fabric_names)
        or not os.environ["NCCL_IB_GID_INDEX"].isascii()
        or not os.environ["NCCL_IB_GID_INDEX"].isdigit()
        or not master_port.isascii()
        or not master_port.isdigit()
        or not 1024 <= int(master_port) <= 65535
    ):
        raise ValueError
    ip_address(local_address)
    ip_address(master_address)
except ValueError:
    raise SystemExit(
        "EXL3 TP2 requires exact Controller rendezvous, ranks, and fabric"
    ) from None

if str(TARGET) not in arguments:
    raise SystemExit("the immutable /models/target checkpoint argument is required")
for path in (
    TARGET / "config.json",
    TARGET / "model.safetensors.index.json",
    ENGRAM / "config.json",
    ENGRAM / "model.safetensors.index.json",
    ENGRAM / "model-00047-of-00048.safetensors",
    ENGRAM / "model-00048-of-00048.safetensors",
):
    if not path.is_file():
        raise SystemExit(f"immutable model artifact is missing: {path}")

# The n-gram (Engram) tables stay in the official checkpoint's shards 47 and 48.
# DSV41_SPECULATION=off is the "Speculation: off" option; upstream's SPEC_METHOD=none
# simply omits --speculative-config.
if os.environ.get("DSV41_SPECULATION") == "off" and "--speculative-config" in arguments:
    index = arguments.index("--speculative-config")
    del arguments[index : index + 2]

# Controller owns placement transport. Recipe-authored engine arguments, including
# ordinary vLLM flags and opaque runtime extensions, pass through unchanged.
arguments.extend(("--master-addr", master_address, "--master-port", master_port))

os.environ["VLLM_HOST_IP"] = local_address
os.environ["MASTER_ADDR"] = master_address
os.environ["MASTER_PORT"] = master_port

vllm = next(
    (
        candidate
        for candidate in ("/usr/local/bin/vllm", "/opt/vllm/.venv/bin/vllm")
        if Path(candidate).is_file() and os.access(candidate, os.X_OK)
    ),
    None,
)
if vllm is None:
    raise SystemExit("the pinned vLLM executable is missing")
peer_watch.exec_engine(vllm, (vllm, *arguments))

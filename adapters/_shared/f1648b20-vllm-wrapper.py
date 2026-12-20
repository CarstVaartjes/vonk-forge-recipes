#!/usr/bin/env python3
"""Bind Controller placement to lastingchild's spark-ernie55 ``vllm serve`` launch on two Sparks.

The Controller renders vLLM's native multi-node launch (``--distributed-executor-backend mp``, ``--nnodes 2``,
``--node-rank``, ``--headless`` on the worker), which is the release's own ``scripts/tp2.sh up``; the wrapper checks the
Controller rendezvous and fabric, pins the node address, makes the engine's cache directories and execs vLLM. Engine
options come from the Recipe; checkpoint I/O (``--load-format direct``, io_uring) is the creator's.
"""

from __future__ import annotations

import os
import shutil
import sys
from ipaddress import ip_address
from pathlib import Path

sys.path.append(os.path.dirname(os.path.abspath(__file__)))  # peer_watch.py sits next to this launcher
import peer_watch

# The vllm console script; PYTHONPATH (/opt/spark-ernie55/vllm) makes it import the release's vLLM tree.
VLLM_PATH = "/usr/local/bin:/usr/bin"
# The release's only shape: tp2 on two Sparks.
NODES = {"2"}
CACHE_VARIABLES = (
    "HOME",
    "XDG_CACHE_HOME",
    "VLLM_CACHE_ROOT",
    "CUDA_CACHE_PATH",
    "TILELANG_CACHE_DIR",
)


def _value(arguments: list[str], option: str) -> str | None:
    if option not in arguments:
        return None
    index = arguments.index(option)
    if index + 1 >= len(arguments):
        raise SystemExit(f"{option} requires a value")
    return arguments[index + 1]


def placement(arguments: list[str]) -> None:
    """Validate and append the Controller's multi-node rendezvous."""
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
            or node_count not in NODES
            or node_rank is None
            or not node_rank.isascii()
            or not node_rank.isdigit()
            or not 0 <= int(node_rank) < int(node_count)
            or headless != (node_rank != "0")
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
            "the multi-Spark launch requires exact Controller rendezvous, ranks, and fabric"
        ) from None
    # Placement transport is the only wrapper-owned launch policy.
    os.environ["VLLM_HOST_IP"] = local_address
    os.environ["MASTER_ADDR"] = master_address
    os.environ["MASTER_PORT"] = master_port
    arguments.extend(("--master-addr", master_address, "--master-port", master_port))


def main() -> None:
    arguments = sys.argv[1:]
    placement(arguments)
    for name in CACHE_VARIABLES:
        if os.environ.get(name):
            Path(os.environ[name]).mkdir(parents=True, exist_ok=True)
    vllm = shutil.which("vllm", path=VLLM_PATH)
    if vllm is None:
        raise SystemExit("the pinned vLLM executable is missing")
    peer_watch.exec_engine(vllm, (vllm, *arguments))


if __name__ == "__main__":
    main()

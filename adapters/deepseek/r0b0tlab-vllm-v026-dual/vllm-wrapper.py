#!/usr/bin/env python3
"""Native exec wrapper binding placement rendezvous to r0b0tlab DSpark vLLM 0.26 flags."""

from __future__ import annotations

import os
import sys
from ipaddress import ip_address
from pathlib import Path

sys.path.append(os.path.dirname(os.path.abspath(__file__)))  # peer_watch.py sits next to this launcher
import peer_watch

arguments = sys.argv[1:]
# The published parent image carries an empty compatibility ENV value; treat only
# that empty inherited value as absent (upstream dspark-native-entrypoint.sh).
if not os.environ.get("VLLM_USE_BREAKABLE_CUDAGRAPH", "x"):
    del os.environ["VLLM_USE_BREAKABLE_CUDAGRAPH"]
for cache_directory in (
    "/outputs/cache/b12x-cute-compile",
    "/outputs/cache/nccl-fr",
):
    Path(cache_directory).mkdir(parents=True, exist_ok=True)
if "--nnodes" in arguments:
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
            not local_address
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
            "distributed vLLM requires complete placement rendezvous and fabric"
        ) from None
    os.environ["VLLM_HOST_IP"] = local_address
    os.environ["MASTER_ADDR"] = master_address
    os.environ["MASTER_PORT"] = master_port
    arguments.extend(("--master-addr", master_address, "--master-port", master_port))
peer_watch.exec_engine("/usr/local/bin/vllm", ("/usr/local/bin/vllm", *arguments))

#!/usr/bin/env python3
"""Bind Controller placement to tonyd2wild's four-Spark GLM 5.4 vLLM launch."""

from __future__ import annotations

import os
import re
import sys
from ipaddress import ip_address

sys.path.append(os.path.dirname(os.path.abspath(__file__)))  # peer_watch.py sits next to this launcher
import peer_watch

VLLM = "/usr/local/bin/vllm"
FABRIC_NAMES = (
    "NCCL_SOCKET_IFNAME",
    "NCCL_IB_HCA",
    "NCCL_IB_GID_INDEX",
    "TP_SOCKET_IFNAME",
    "GLOO_SOCKET_IFNAME",
)

arguments = sys.argv[1:]
local_address = os.environ.get("VONK_LOCAL_ADDR", "")
master_address = os.environ.get("VONK_MASTER_ADDR", "")
master_port = os.environ.get("VONK_MASTER_PORT", "")
device = re.match(r"=?([A-Za-z0-9_.-]+)", os.environ.get("NCCL_IB_HCA", ""))
try:
    if (
        "--nnodes" not in arguments
        or device is None
        or any(not os.environ.get(name) for name in FABRIC_NAMES)
        or not master_port.isascii()
        or not master_port.isdigit()
        or not 1024 <= int(master_port) <= 65535
    ):
        raise ValueError
    ip_address(local_address)
    ip_address(master_address)
except ValueError:
    raise SystemExit("GLM 5.4 on four Sparks requires complete placement rendezvous and fabric") from None

# The creator's RDMA helper opens one device by name; it reads the GID index from NCCL_IB_GID_INDEX.
os.environ["VLLM_ROCE_1SHOT_DEV"] = device[1]
os.environ["VLLM_HOST_IP"] = local_address
os.environ["MASTER_ADDR"] = master_address
os.environ["MASTER_PORT"] = master_port
arguments.extend(("--master-addr", master_address, "--master-port", master_port))
peer_watch.exec_engine(VLLM, (VLLM, *arguments))

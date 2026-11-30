#!/usr/bin/env python3
"""Bind Vonk placement rendezvous variables to native multi-node vLLM (GLM 5.3 TP4)."""

from __future__ import annotations

import os
import sys
from ipaddress import ip_address

sys.path.append(os.path.dirname(os.path.abspath(__file__)))  # peer_watch.py sits next to this launcher
import peer_watch

arguments = sys.argv[1:]
nccl = "/opt/vonk/lib/libnccl.so.2"
if not os.path.isfile(nccl):
    raise SystemExit("the pinned NCCL runtime is missing from the adapter image")
os.environ["LD_PRELOAD"] = nccl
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
# The recipe's speculative-decoding option cannot remove an argument, so
# VONK_GLM53_SPEC=off drops --speculative-config here (upstream SPEC_MODE=none).
if os.environ.get("VONK_GLM53_SPEC") == "off" and "--speculative-config" in arguments:
    index = arguments.index("--speculative-config")
    del arguments[index : index + 2]
peer_watch.exec_engine("/usr/local/bin/vllm", ("/usr/local/bin/vllm", *arguments))

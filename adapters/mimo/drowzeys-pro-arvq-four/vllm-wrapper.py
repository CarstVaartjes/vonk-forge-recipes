#!/usr/bin/env python3
"""Bind Vonk placement rendezvous variables to the ARVQ fork of vLLM."""

from __future__ import annotations

import os
import sys
from ipaddress import ip_address

sys.path.append(os.path.dirname(os.path.abspath(__file__)))  # peer_watch.py sits next to this launcher
import peer_watch

arguments = sys.argv[1:]
python = "/opt/arvq/.venv/bin/python"
if not os.access(python, os.X_OK):
    raise SystemExit("the ARVQ vLLM runtime is missing from the adapter image")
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
peer_watch.exec_engine(python, (python, "-m", "vllm.entrypoints.cli.main", *arguments))

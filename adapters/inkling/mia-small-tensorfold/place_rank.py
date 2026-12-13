#!/usr/bin/env python3
"""Rank placement helper (run by the shell entrypoint tensorfold-serve) for one rank of MiaAI-Lab's Inkling-2-Small TensorFold recipes (two or four Sparks).

The recipe passes named `tensorfold-native serve` options. The platform appends `--tp`, `--rank`,
`--master VONK_MASTER_ADDR` and `--master-port VONK_MASTER_PORT`. The kit's start.sh places a rank through the
environment instead (scripts/tp4.sh tp4_rank_env: TF_INKLING2_RANK, TF_INKLING2_WORLD and
NCCL_COMM_ID=<rank 0's address>:<port>) and passes no rank flags, so this wrapper moves the four flags into those
variables, resolving the two placeholders from the platform's environment, and fails closed when any is missing or
malformed. Every rank runs the same serve command, as start.sh does. The Controller supplies NCCL_SOCKET_IFNAME,
NCCL_IB_HCA and NCCL_IB_GID_INDEX for the link. The checkpoint is mounted at /models/ink on every rank (the kit's
MODEL_MOUNT); rank 0 serves a symlink view of it with the kit's chat template. The engine is TensorFold 1.3.5, which takes no shared rank key (that arrived in 1.3.8).
"""

import os
import sys
import tempfile
from ipaddress import IPv4Address, ip_address
from pathlib import Path

PLACEMENT = ("--tp", "--rank", "--master", "--master-port")
WORLDS = ("2", "4")
CHECKPOINT = Path("/models/ink")
TEMPLATE = Path("/opt/vonk/chat_template.jinja")


def sync_dir(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def atomic_bytes(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=".write-", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
        sync_dir(path.parent)
    finally:
        Path(name).unlink(missing_ok=True)


def model_view(source, destination, template):
    destination.mkdir(parents=True, exist_ok=True)
    for item in source.iterdir():
        if item.name == "chat_template.jinja":
            continue
        target = destination / item.name
        if target.is_symlink() and target.resolve() == item.resolve():
            continue
        temporary = destination / (".link-" + item.name)
        temporary.unlink(missing_ok=True)
        temporary.symlink_to(item)
        os.replace(temporary, target)
    atomic_bytes(destination / "chat_template.jinja", template.read_bytes())
    sync_dir(destination)


def fail(message):
    raise SystemExit(f"tensorfold-serve: {message}")


def split(arguments):
    """The serve options, and the platform's placement flags by name."""
    serve, placement, index = [], {}, 0
    while index < len(arguments):
        name = arguments[index]
        if name in PLACEMENT:
            if name in placement or index + 1 == len(arguments):
                fail(f"{name} needs exactly one value")
            placement[name] = arguments[index + 1]
            index += 2
        else:
            serve.append(name)
            index += 1
    return serve, placement


def resolve(value, name):
    return os.environ.get(name, "") if value == name else value


def place(placement, environ):
    """TF_INKLING2_RANK, TF_INKLING2_WORLD and NCCL_COMM_ID for this rank."""
    if set(placement) != set(PLACEMENT):
        fail("the engine runs on ranks placed by the platform (--tp, --rank, --master, --master-port)")
    world, rank = placement["--tp"], placement["--rank"]
    if world not in WORLDS or not (rank.isascii() and rank.isdigit() and int(rank) < int(world)):
        fail(f"the kit runs two or four ranks (TP=2 or TP=4), not rank {rank} of {world}")
    address = resolve(placement["--master"], "VONK_MASTER_ADDR")
    port = resolve(placement["--master-port"], "VONK_MASTER_PORT")
    try:
        if not isinstance(ip_address(address), IPv4Address):
            raise ValueError(address)
    except ValueError:
        fail("the engine needs rank 0's IPv4 rendezvous address")
    if not (port.isascii() and port.isdigit() and 1024 <= int(port) <= 65535):
        fail("the engine needs a valid rendezvous port")
    return dict(environ, TF_INKLING2_RANK=rank, TF_INKLING2_WORLD=world, NCCL_COMM_ID=f"{address}:{port}")


def main(arguments):
    for name in ("HOME", "TMPDIR", "CUDA_CACHE_PATH"):
        if not os.environ.get(name):
            fail(f"{name} is not set")
    serve, placement = split(arguments)
    environ = place(placement, os.environ)
    # The platform binds /outputs/cache; the engine's cache and temporary directories below it are created here
    # (nothing else is writable).
    for path in (os.path.join(environ["HOME"], ".cache", "tensorfold"), environ["TMPDIR"], environ["CUDA_CACHE_PATH"]):
        os.makedirs(path, exist_ok=True)
    model = CHECKPOINT
    if environ["TF_INKLING2_RANK"] == "0":
        # Rank 0 renders the kit's chat template (model/chat_template.jinja, the kit's CHAT_TEMPLATE default): a view of the
        # read-only checkpoint with that file in place of the checkpoint's own. Not --chat-template, which turns off the
        # engine's native Inkling 2 reply handling. The workers render nothing.
        model = Path(environ["HOME"]) / ".cache" / "tensorfold" / "model-view"
        model_view(CHECKPOINT, model, TEMPLATE)
    os.execvpe("tensorfold-native", ["tensorfold-native", "serve", str(model), *serve], environ)


if __name__ == "__main__":
    main(sys.argv[1:])

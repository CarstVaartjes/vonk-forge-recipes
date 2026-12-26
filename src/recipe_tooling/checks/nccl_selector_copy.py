"""Reject an added adapter line that copies NCCL's exact-match selector into another variable.

The helper exports ``NCCL_SOCKET_IFNAME==<netdev>`` and ``NCCL_IB_HCA==<dev>:<port>[,...]``:
the leading ``=`` is NCCL's exact-match prefix (``TP_SOCKET_IFNAME`` and
``GLOO_SOCKET_IFNAME`` are bare). Only NCCL understands it; UCX, Open MPI, ``MN_IF_NAME``,
``ip``/``ethtool``, sockets and RDMA libraries that take the value get a name that does not
exist. A value that leaves NCCL drops the ``=`` first (``${NCCL_IB_HCA#=}``,
``environ["NCCL_SOCKET_IFNAME"].lstrip("=")``).

A hit is the inherited value itself (``$NCCL_SOCKET_IFNAME``, ``${NCCL_IB_HCA:-x}``,
``environ["NCCL_IB_HCA"]``, ``environ.get(...)``, ``getenv(...)``, the same on a dict named
``*env``) as the whole value of another environment variable: ``environ[x] =``, ``env[x] =``,
``setdefault(x, ...)``, a ``"NAME":`` entry, ``NAME=`` (an upper-case name, or any name after
``export``/``-e``/``--env``), also as its default (``NAME=${NAME:-$NCCL_SOCKET_IFNAME}``); or
as the value of a ``--option`` on the same line (``--iface X``, ``"--iface", X``,
``--mca name X``). Forwarding the same name, a lower-case shell or Python local (the
read-then-strip idiom), and any read with a method or expansion on it are not judged.
Comment lines and prose files (``.md``, ``.rst``, ``.txt``) are not judged.

Only lines added by the diff given with ``--diff FILE|-`` are checked, under ``adapters/``.
A file that ``vendored-upstream.json`` classifies as a verbatim creator copy
(``recipe_tooling.verbatim_copies``) is not checked. There is no count and no allowlist.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

from recipe_tooling.added_lines import parse_added, read_diff
from recipe_tooling.paths import REPO_ROOT
from recipe_tooling.verbatim_copies import verbatim_copy

ROOT = REPO_ROOT

PROSE = (".md", ".rst", ".txt")
SELECTOR = re.compile(r"NCCL_SOCKET_IFNAME|NCCL_IB_HCA")
_NAME = SELECTOR.pattern
# ``os.environ``, or a dict that holds a child's environment (``env``, ``child_env``).
_ENVIRON = r"(?:os\.)?\w*env(?:iron(?:ment)?)?"
# The inherited value with nothing applied to it, up to the end of the value.
READ = (
    rf"""["']?(?:\$\{{(?:{_NAME})(?::[-?][^}}]*)?\}}|\$(?:{_NAME})\b"""
    rf"""|{_ENVIRON}\[\s*["'](?:{_NAME})["']\s*\]"""
    rf"""|(?:{_ENVIRON}\.get|(?:os\.)?getenv)\(\s*["'](?:{_NAME})["'][^()]*\))"""
    r"""["']?(?=\s*(?:[,;)}\]\\#]|$|\s))(?!\s*\.)"""
)
# The receiver: an environ subscript, a setdefault/putenv name, a "NAME" key, NAME=, or a --option.
TARGETS = (
    rf"""{_ENVIRON}\[\s*(?P<subscript>[^\]]+?)\s*\]\s*=(?!=)\s*{READ}""",
    rf"""(?:setdefault|putenv)\(\s*(?P<argument>[^,]+?)\s*,\s*{READ}""",
    rf"""["'](?P<key>[A-Za-z_]\w*)["']\s*:\s*{READ}""",
    (
        rf"""(?:(?P<exported>\bexport\s+|(?<!\S)(?:-e|--env)[\s=]+["']?)|(?<![\w$.{{\["']))"""
        rf"""(?P<name>[A-Za-z_]\w*)\s*=(?!=)\s*(?:["']?\$\{{\w+:?[-=])?{READ}"""
    ),
    (
        r"""(?P<option>--[A-Za-z][\w-]*)"""
        r"""(?:=|\s+(?:\w+\s+)?|["']\s*,\s*(?:["']\w+["']\s*,\s*)?)"""
        rf"""{READ}"""
    ),
)
COPY = re.compile("|".join(f"(?:{target})" for target in TARGETS))
ADVICE = (
    "copies NCCL's exact-match '=' selector to a reader other than NCCL; strip it "
    "first (${VAR#=}, or .lstrip('=') per element)"
)


def _target(match: re.Match[str]) -> str | None:
    """The receiving name, or None when the copy is NCCL forwarding to itself or a local."""
    source = SELECTOR.findall(match[0])[-1]
    if match["subscript"] is not None or match["argument"] is not None:
        receiver = (match["subscript"] or match["argument"]).strip("\"' ")
        return None if receiver == source else receiver
    if match["option"] is not None:
        return match["option"]
    if match["key"] is not None:
        return None if match["key"] == source else match["key"]
    name = match["name"]
    if name == source or (not match["exported"] and not name.isupper()):
        return None
    return name


def scan(source: str, added: set[int] | None) -> list[int]:
    """Line numbers of added lines that pass the raw selector to another variable."""
    hits: list[int] = []
    for number, line in enumerate(source.splitlines(), 1):
        if added is not None and number not in added:
            continue
        if line.lstrip().startswith(("#", "//")):
            continue
        if any(_target(match) for match in COPY.finditer(line)):
            hits.append(number)
    return hits


def judged(name: str) -> bool:
    return name.startswith("adapters/") and not name.endswith(PROSE)


def check(root: Path, diff: str) -> list[str]:
    problems: list[str] = []
    for name, lines in sorted(parse_added(diff, judged).items()):
        if not judged(name) or verbatim_copy(root, name):
            continue
        source = (root / name).read_text(encoding="utf-8")
        problems.extend(f"{name}:{number}: {ADVICE}" for number in scan(source, lines))
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument(
        "--diff",
        required=True,
        help="unified -U0 diff to judge: a file, or - for stdin",
    )
    parser.add_argument("--root", type=Path, default=ROOT)
    arguments = parser.parse_args(argv)
    problems = check(arguments.root, read_diff(arguments.diff))
    print("\n".join(problems))
    return 1 if problems else 0

"""The one reader of Dockerfile instructions.

It reads a file the way BuildKit does: a line that ends in a backslash continues, comment
and empty lines inside a continuation are dropped, and a heredoc body is data. A Python
``from x import y`` inside a ``RUN`` is therefore never a ``FROM``.
"""

from __future__ import annotations

import re
from typing import NamedTuple

HEREDOC = re.compile(
    r"""(?:^|\s)\d*<<(?P<dash>-?)(?P<quote>["']?)(?P<end>\w+)(?P=quote)"""
)
FROM = re.compile(
    r"(?:--platform=(?P<platform>\S+)\s+)?(?P<image>(?!--)\S+)(?:\s+AS\s+(?P<alias>\S+))?",
    re.IGNORECASE,
)


class Instruction(NamedTuple):
    line: int  # the first and the last source line, from 1; a heredoc body is not included
    last: int
    keyword: str  # upper case
    argument: str  # continuations joined with one space


class From(NamedTuple):
    line: int
    image: str
    platform: str | None
    alias: str | None


def _body_end(lines: list[str], start: int, argument: str) -> int:
    """The index after the heredoc bodies ``argument`` opens; ``start`` when it opens none
    (a body without its end word is not a heredoc)."""
    at = start
    for match in HEREDOC.finditer(argument):
        for index in range(at, len(lines)):
            line = lines[index].lstrip("\t") if match["dash"] else lines[index]
            if line == match["end"]:
                at = index + 1
                break
        else:
            return start
    return at


def instructions(text: str) -> list[Instruction]:
    lines = text.splitlines()
    found: list[Instruction] = []
    parts: list[str] = []
    first = index = 0
    while index < len(lines):
        line = lines[index].strip()
        index += 1
        if line.startswith("#") or not line:
            if index < len(lines) or not parts:
                continue
            line = ""  # the file ends inside a continuation
        if not parts:
            first = index
        continues = line.endswith("\\")
        parts.append(line[:-1].rstrip() if continues else line)
        if continues and index < len(lines):
            continue
        words = " ".join(filter(None, parts)).split(maxsplit=1)
        parts = []
        keyword, argument = (*words, "", "")[:2]
        keyword = keyword.upper()
        found.append(Instruction(first, index, keyword, argument))
        if keyword in {"RUN", "COPY", "ADD"}:
            index = _body_end(lines, index, argument)
    return found


def base_images(text: str) -> list[From]:
    """Every ``FROM``, in order."""
    found: list[From] = []
    for item in instructions(text):
        if item.keyword != "FROM":
            continue
        match = FROM.fullmatch(item.argument)
        if match is None:
            raise ValueError(f"FROM syntax is invalid: FROM {item.argument}")
        found.append(From(item.line, match["image"], match["platform"], match["alias"]))
    return found


def final_stage(text: str) -> list[Instruction]:
    """The last ``FROM`` and every instruction after it; all of them without a ``FROM``."""
    found = instructions(text)
    starts = [at for at, item in enumerate(found) if item.keyword == "FROM"]
    return found[starts[-1] :] if starts else found

"""The one reader of Dockerfile instructions.

It splits and joins lines exactly as the parser of the Spark builder (Podman) does: a line
that ends in a backslash continues, comment and empty lines inside a continuation are
dropped, and a heredoc body is data. A Python ``from x import y`` inside a ``RUN`` is
therefore never a ``FROM``. The platform's ``vonk_control.source_policy`` has the same rules.
"""

from __future__ import annotations

import re
from typing import NamedTuple

CONTINUATION = re.compile(r"\\[ \t]*\Z")
#: The white space that may stand before a comment (Go's ``unicode.IsSpace``); ``str.strip()``
#: also drops U+001C to U+001F.
BLANKS = "".join(
    c for c in map(chr, range(0x3001)) if c.isspace() and not "\x1c" <= c <= "\x1f"
)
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
    argument: str  # continuations joined, as Podman does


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
            line = lines[index].rstrip("\r")
            if (line.lstrip("\t") if match["dash"] else line) == match["end"]:
                at = index + 1
                break
        else:
            return start
    return at


def instructions(text: str) -> list[Instruction]:
    lines = [
        line.removesuffix("\r")
        for line in text.removeprefix("\ufeff").removesuffix("\n").split("\n")
    ]
    found: list[Instruction] = []
    index = 0
    while index < len(lines):
        first = index + 1
        logical = ""
        continues = False
        while index < len(lines):
            line = lines[index]
            index += 1
            content = line.lstrip(BLANKS)
            if content and not content.startswith("#"):
                logical += CONTINUATION.sub("", line)
                continues = CONTINUATION.search(line) is not None
            if not continues:
                break
        words = re.split(r"[\t\v\f\r ]+", logical.strip(BLANKS), maxsplit=1)
        if not words[0]:
            continue
        keyword, argument = (*words, "")[:2]
        keyword, argument = keyword.upper(), argument.rstrip()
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

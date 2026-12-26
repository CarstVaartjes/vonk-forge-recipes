"""Only ``added_lines`` names the range of a change and its untracked files, so every check
that diffs against a base judges what CI judges, also before the commit."""

from __future__ import annotations

import ast

from repo_root import ROOT

SOURCE = ROOT / "src"
OWNER = SOURCE / "recipe_tooling" / "added_lines.py"


def spells_a_range(value: str) -> bool:
    """A git argument (no whitespace, so never prose) naming a range: ``..HEAD`` and
    ``...HEAD`` see only committed work; ``--merge-base`` fails on a criss-cross history;
    ``--others`` (untracked files) is the owner's."""
    if any(character.isspace() for character in value):
        return False
    return "..HEAD" in value or value in {"--merge-base", "--others"}


def test_only_the_owner_spells_the_change_range() -> None:
    offenders = [
        f"{path.relative_to(ROOT)}:{node.lineno}"
        for path in sorted(SOURCE.rglob("*.py"))
        if path != OWNER
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
        if isinstance(node, ast.Constant)
        and isinstance(node.value, str)
        and spells_a_range(node.value)
    ]
    assert not offenders, offenders

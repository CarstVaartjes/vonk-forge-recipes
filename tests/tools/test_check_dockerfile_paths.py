"""An added ``/ "Dockerfile"`` join in the tooling fails; the helper, prose and old lines pass."""

from __future__ import annotations

from pathlib import Path

from recipe_tooling.checks import dockerfile_paths as guard


def test_a_literal_dockerfile_join_is_a_hit_and_the_helper_is_not() -> None:
    source = (
        'dockerfile = directory / "Dockerfile"\n'
        "dockerfiles = adapter_dockerfiles(directory)\n"
        '"""Never directory / "Dockerfile"."""\n'
        'name = "Dockerfile"\n'
    )
    assert guard.scan(source, {1, 2, 3, 4}) == [1]
    assert guard.scan(source, {2, 3, 4}) == []


def test_only_added_lines_of_the_tooling_are_judged(tmp_path: Path) -> None:
    for name in ("src/recipe_tooling/x.py", "tests/x.py"):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text('old = a / "Dockerfile"\nnew = b / "Dockerfile"\n')
    diff = "".join(
        f'+++ b/{name}\n@@ -1,0 +2 @@\n+new = b / "Dockerfile"\n'
        for name in ("src/recipe_tooling/x.py", "tests/x.py")
    )
    problems = guard.check(tmp_path, diff)
    assert [p.split(": ")[0] for p in problems] == ["src/recipe_tooling/x.py:2"]

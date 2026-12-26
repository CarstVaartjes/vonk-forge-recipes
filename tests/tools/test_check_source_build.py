"""A changed Dockerfile pins rustup and scans the kernels it compiles; others are not judged."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from added_diff import added_diff

from recipe_tooling.checks import source_build as guard

NAME = "adapters/x/y/Dockerfile"
ARCHIVE = "https://static.rust-lang.org/rustup/archive/1.29.4/aarch64-unknown-linux-gnu/rustup-init"


@pytest.mark.parametrize(
    ("text", "count"),
    [
        ("RUN curl -fsSL https://sh.rustup.rs | sh\n", 1),
        (f"RUN curl {ARCHIVE.replace('archive/1.29.4', 'dist')} -o r\n", 1),
        (
            f"# not https://sh.rustup.rs\nRUN curl {ARCHIVE} -o r && sha256sum -c r.sum\n",
            0,
        ),
        ("ENV CUDA_HOME=/c\nRUN cargo build --release\n", 1),
        ("RUN cmake -B b -DGGML_CUDA=ON \\\n  && cmake --build b\n", 1),
        ("RUN TORCH_CUDA_ARCH_LIST=12.1 pip install --no-deps .\n", 1),
        ("ENV CUDA_HOME=/c\nRUN make -j4\nRUN python3 /t/scan-sm121.py b/engine\n", 0),
        ('ENV CUDA_HOME=/c\nRUN --network=none CFLAGS="-O3 -g" make -j4\n', 1),
        # nothing is compiled against CUDA
        ("ENV CUDA_HOME=/c\nRUN pip install cmake ninja -r requirements.txt\n", 0),
        ("RUN cargo build --release\n", 0),
        ("ENV TORCH_CUDA_ARCH_LIST=12.1\nRUN pip install x && nvcc --version\n", 0),
        ("ENV CUDA_HOME=/c\nRUN apt-get install -y cmake ninja-build\n", 0),
    ],
)
def test_what_a_source_build_must_do(text: str, count: int) -> None:
    dockerfile = f"FROM base\n{text}"
    added = range(1, dockerfile.count("\n") + 1)
    assert len(guard.problems(dockerfile, added)) == count


def test_only_what_the_change_reaches_is_judged(tmp_path: Path) -> None:
    text = "FROM base\nRUN curl https://sh.rustup.rs | sh\nLABEL a=b\n"
    copy = "adapters/x/y/docker/Dockerfile"
    for name in (NAME, copy):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(text)
    (tmp_path / "recipes").mkdir()
    (tmp_path / "recipes/y.json").write_text(
        json.dumps({"execution": {"build": {"dockerfile": NAME}}})
    )
    assert len(guard.check(tmp_path, added_diff({NAME: text}))) == 1
    # a label edit adds no rustup line, and no recipe builds a creator's own copy
    assert guard.check(tmp_path, added_diff({NAME: text}, old_lines={NAME: 2})) == []
    assert guard.check(tmp_path, added_diff({copy: text})) == []

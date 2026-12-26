"""A changed Dockerfile pins rustup and scans the kernels it compiles; others are not judged."""

from __future__ import annotations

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
        # nothing is compiled against CUDA
        ("RUN cargo build --release\n", 0),
        ("ENV TORCH_CUDA_ARCH_LIST=12.1\nRUN pip install x && nvcc --version\n", 0),
        ("ENV CUDA_HOME=/c\nRUN apt-get install -y cmake ninja-build\n", 0),
    ],
)
def test_what_a_source_build_must_do(text: str, count: int) -> None:
    assert len(guard.problems(f"FROM base\n{text}")) == count


def test_only_changed_dockerfiles_are_judged(tmp_path: Path) -> None:
    text = "FROM base\nRUN curl https://sh.rustup.rs | sh\nLABEL a=b\n"
    (tmp_path / NAME).parent.mkdir(parents=True)
    (tmp_path / NAME).write_text(text)
    label = added_diff({NAME: text}, old_lines={NAME: 2})
    assert len(guard.check(tmp_path, label)) == 1
    assert guard.check(tmp_path, added_diff({"adapters/z/Dockerfile": text})) == []

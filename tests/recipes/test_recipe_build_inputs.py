from __future__ import annotations

from pathlib import Path

import pytest

from recipe_tooling import catalog_index, dockerfile
from recipe_tooling.build_context import copied_context_sources

TOOL = vars(catalog_index)


def test_multistage_digest_pins_are_manifested_once_and_stage_reuse_is_internal() -> (
    None
):
    content = b"""FROM --platform=linux/arm64 registry.example/base:builder@sha256:%s AS build
RUN true
FROM registry.example/base:runtime@sha256:%s
COPY --from=build /x /x
FROM registry.example/base:runtime@sha256:%s
""" % (b"a" * 64, b"b" * 64, b"b" * 64)
    assert TOOL["_dockerfile_build_inputs"](content, label="Dockerfile") == [
        {
            "kind": "oci-image",
            "reference": "registry.example/base:builder@sha256:" + "a" * 64,
            "platform": "linux/arm64",
        },
        {
            "kind": "oci-image",
            "reference": "registry.example/base:runtime@sha256:" + "b" * 64,
            "platform": "linux/arm64",
        },
    ]


@pytest.mark.parametrize(
    "run",
    [
        "RUN python3 -c 'import os; \\\n  # a comment\n\nfrom x import y'",
        "RUN python3 - <<'PY'\nfrom x import y\nPY",
        "RUN python3 - <<-PY && \\\n true\nfrom x import y\n\tPY",
    ],
)
def test_python_in_a_run_is_no_base_image_and_scratch_has_none(run: str) -> None:
    image = "registry.example/base@sha256:" + "a" * 64
    content = (
        f"FROM --platform=linux/arm64/v8 \\\n  {image} AS build\n{run}\n"
        f"FROM scratch\nFROM {image}\nUSER 1\n"
    )
    assert TOOL["_dockerfile_build_inputs"](content.encode(), label="Dockerfile") == [
        {"kind": "oci-image", "reference": image, "platform": "linux/arm64/v8"},
        {"kind": "oci-image", "reference": image, "platform": "linux/arm64"},
    ]
    assert [i.keyword for i in dockerfile.final_stage(content)] == ["FROM", "USER"]


def test_a_shift_or_an_unended_heredoc_hides_no_later_instruction() -> None:
    text = "RUN echo $((1 <<N))\nRUN cat <<EOF\nFROM base\n"
    assert [base.image for base in dockerfile.base_images(text)] == ["base"]


@pytest.mark.parametrize(
    "lines",
    [
        "RUN true \\\f\nFROM hidden",
        "RUN true \\\r\r\nFROM hidden",
        "RUN true \\\n\x1c# not a comment\nFROM hidden",
        "\f# a comment \\\nFROM hidden",
        "FR\\\nOM hidden",
    ],
)
def test_no_line_shape_hides_a_base_image(lines: str) -> None:
    """Podman's parser sees the second ``FROM`` in each of these files."""
    text = f"FROM base\n{lines}\n"
    assert [base.image for base in dockerfile.base_images(text)] == ["base", "hidden"]


def test_a_comment_inside_a_copy_does_not_hide_its_source(tmp_path: Path) -> None:
    (tmp_path / "Dockerfile").write_text(
        "FROM base\nCOPY \\\n  # the creator's launcher\n  serve.py /opt/serve.py\n"
    )
    assert copied_context_sources("ctx", "Dockerfile", "/opt/serve.py", tmp_path) == [
        "ctx/serve.py"
    ]


@pytest.mark.parametrize(
    ("content", "message"),
    [
        (b"FROM registry.example/base:latest\n", "digest pinned"),
        (b"FROM\tregistry.example/base:latest AS b\n", "digest pinned"),
        (
            b"FROM --unknown=x registry.example/base@sha256:" + b"a" * 64 + b"\n",
            "syntax is invalid",
        ),
        (b"FROM scratch\n", "no FROM image"),
        (b"FROM ${BASE}\n", "digest pinned"),
        (
            b"FROM --platform=linux/amd64 registry.example/base@sha256:"
            + b"a" * 64
            + b"\n",
            "ARM64",
        ),
        (
            b"FROM later\nFROM registry.example/base@sha256:"
            + b"a" * 64
            + b" AS later\n",
            "digest pinned",
        ),
        (
            b"FROM registry.example/base@sha256:"
            + b"a" * 64
            + b" AS creator\nFROM creator\n",
            "digest pinned",
        ),
    ],
)
def test_build_inputs_reject_unsafe_external_from(content: bytes, message: str) -> None:
    with pytest.raises(SystemExit, match=message):
        TOOL["_dockerfile_build_inputs"](content, label="Dockerfile")

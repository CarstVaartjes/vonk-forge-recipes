# runtimenoteslabs/DeepSeek-V4.1-Flash-1214-1x-DGX-Spark (MIT): DeepSeek-V4.1-Flash-1214 on ONE DGX Spark, a fork of fly9i's
# spark-engine (a from-scratch Rust and CUDA inference engine) that streams the 2-bit EXL3 routed experts from the SSD
# (O_DIRECT, io_uring) and runs DeepSeek's DSpark draft model for speculative decoding, behind fly9i's Python OpenAI front end.
#
# The creator publishes no image and no binary (source only), so this builds the pinned commit the way one-box/1-build.sh
# does: Rust 1.100.1 (rustup), a Python 3.12 venv with the creator's exact packages from a hash lock (requirements.in), the pinned
# third-party sources of scripts/fetch-deps.sh (torch-sys 0.20.0 patched for libtorch 2.13, NCCL's header template), the
# exllamav3 v1.4.9 CUDA library (scripts/build-exllamav3.sh, sm 12.1) and `cargo build --release --locked` in engine-rs (the
# engine's CUDA kernels for sm_121). The commit is pinned by full sha and by the sha256 of its codeload archive; the sources the
# creator's scripts fetch are pinned by sha256 or commit and the build fails closed if any differs. The driver library comes
# from the host at run time. Bases: nvcr.io/nvidia/cuda 13.0.2 devel/runtime (ubuntu24.04), each its linux/arm64 image by
# digest. Thin layer on top: the Vonk placement wrapper (spark-engine-serve, the launcher the engine word requires), the licence texts and the non-root user.
ARG RTN_COMMIT=4a0b61cf42b6bf632115608560f0b4e3813e57b6
ARG RTN_ARCHIVE_SHA256=fd168ac2922c09da0212f0dd1571ae7f8fe4766a814edb92b6608058f9e20162
ARG RUST_TOOLCHAIN=1.100.1
ARG RUSTUP_INIT_SHA256=62688ed6e38d7331725d3d7d6029811188350be85d74f07f6edf22929a8a9125
ARG TORCH_SYS_SHA256=ad6fa4ac5662b84047081375b007f102d4968d5a0191f567a9776294445af9ac
ARG NCCL_HEADER_SHA256=ee39e5b44c9da5c680b0e6ddc440f1dbf1ff8a5f2ed183d744d3d15309d76d6c
ARG NCCL_LICENSE_SHA256=c1f53beabe4dbf05bd87c00f7ca6084c0cb541c3f7bf8edab7913f266018b7be
ARG EXLLAMAV3_COMMIT=5be886578ec80324c2c715269387be2058724b6e

FROM nvcr.io/nvidia/cuda:13.0.2-devel-ubuntu24.04@sha256:5dc1bca23d05bd37b011be68ec470c03b403a5da07ec3a86e41af9470e9d0cc6 AS build
ARG RTN_COMMIT
ARG RTN_ARCHIVE_SHA256
ARG RUST_TOOLCHAIN
ARG RUSTUP_INIT_SHA256
ARG TORCH_SYS_SHA256
ARG NCCL_HEADER_SHA256
ARG NCCL_LICENSE_SHA256
ARG EXLLAMAV3_COMMIT
ENV DEBIAN_FRONTEND=noninteractive \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    CUDA_HOME=/usr/local/cuda-13.0 \
    TORCH_CUDA_ARCH_LIST=12.1 \
    RUSTUP_HOME=/opt/rust/rustup \
    CARGO_HOME=/opt/rust/cargo \
    CARGO_BUILD_JOBS=4 \
    BUILD_JOBS=2 \
    MAX_JOBS=2
# g++ and libibverbs-dev (the engine's C++ shim and its RDMA link), git (the exllamav3 checkout), patch (torch-sys), python3-dev
# and python3-venv (Python 3.12's headers, which build.rs includes, and the venv).
RUN apt-get update \
    && apt-get install --no-install-recommends --yes build-essential ca-certificates curl git libibverbs-dev patch python3 python3-dev python3-venv \
    && rm -rf /var/lib/apt/lists/*
RUN test "$(uname -m)" = aarch64 \
    && curl -fsSL "https://codeload.github.com/runtimenoteslabs/DeepSeek-V4.1-Flash-1214-1x-DGX-Spark/tar.gz/${RTN_COMMIT}" -o /tmp/engine.tar.gz \
    && echo "${RTN_ARCHIVE_SHA256}  /tmp/engine.tar.gz" | sha256sum -c - \
    && mkdir -p /opt/spark-engine \
    && tar -xzf /tmp/engine.tar.gz -C /opt/spark-engine --strip-components=1 \
    && rm /tmp/engine.tar.gz \
    && test -f /opt/spark-engine/engine-rs/Cargo.lock \
    && test -f /opt/spark-engine/engine-rs/serve/ds41-rank.sh \
    && test -f /opt/spark-engine/engine-rs/serve/ds41_server.py \
    && test -f /opt/spark-engine/scripts/build-exllamav3.sh \
    && test -f /opt/spark-engine/one-box/settings.env
# one-box/1-build.sh: rustup (the installer is checked against its pinned sha256, as the script checks it against the
# published one), minimal profile, toolchain 1.100.1.
RUN curl -sSfL https://static.rust-lang.org/rustup/archive/1.29.4/aarch64-unknown-linux-gnu/rustup-init -o /tmp/rustup-init \
    && echo "${RUSTUP_INIT_SHA256}  /tmp/rustup-init" | sha256sum -c - \
    && chmod +x /tmp/rustup-init \
    && /tmp/rustup-init -y -q --no-modify-path --profile minimal --default-toolchain "${RUST_TOOLCHAIN}" \
    && rm /tmp/rustup-init
ENV PATH=/opt/rust/cargo/bin:/usr/local/cuda-13.0/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
# one-box/1-build.sh: the Python 3.12 venv in the repository (/opt/spark-engine/.venv), here from the hash lock.
COPY requirements.lock /tmp/requirements.lock
RUN python3 -m venv /opt/spark-engine/.venv \
    && /opt/spark-engine/.venv/bin/python -m pip install --no-cache-dir --require-hashes \
        --extra-index-url https://download.pytorch.org/whl/cu130 --requirement /tmp/requirements.lock \
    && rm /tmp/requirements.lock \
    && /opt/spark-engine/.venv/bin/python -c 'import torch, tokenizers, numpy, PIL, jinja2, sympy; assert torch.__version__.startswith("2.13.0")'
WORKDIR /opt/spark-engine
# scripts/fetch-deps.sh, with its downloads pinned: torch-sys 0.20.0 patched for libtorch 2.13 and NCCL 2.29.7's header template.
# The script finds both in place and downloads nothing.
RUN mkdir -p third_party/nccl \
    && curl -fsSL -A "spark-engine-build (https://github.com/fly9i/spark-engine)" -o /tmp/torch-sys.crate https://crates.io/api/v1/crates/torch-sys/0.20.0/download \
    && echo "${TORCH_SYS_SHA256}  /tmp/torch-sys.crate" | sha256sum -c - \
    && tar -xzf /tmp/torch-sys.crate -C third_party \
    && rm /tmp/torch-sys.crate \
    && patch -d third_party/torch-sys-0.20.0 -p1 < patches/torch-sys-0.20.0-libtorch-2.13.patch \
    && touch third_party/torch-sys-0.20.0/.patched \
    && curl -fsSL -o third_party/nccl/nccl.h.in https://raw.githubusercontent.com/NVIDIA/nccl/v2.29.7-1/src/nccl.h.in \
    && echo "${NCCL_HEADER_SHA256}  third_party/nccl/nccl.h.in" | sha256sum -c - \
    && curl -fsSL -o third_party/nccl/LICENSE.txt https://raw.githubusercontent.com/NVIDIA/nccl/v2.29.7-1/LICENSE.txt \
    && echo "${NCCL_LICENSE_SHA256}  third_party/nccl/LICENSE.txt" | sha256sum -c - \
    && scripts/fetch-deps.sh
# scripts/build-exllamav3.sh: exllamav3 v1.4.9 (the script checks the tag out of this clone), which must be the pinned commit.
RUN git clone -q https://github.com/turboderp-org/exllamav3 third_party/exllamav3-src \
    && git -C third_party/exllamav3-src checkout -q "${EXLLAMAV3_COMMIT}" \
    && PYTHON=/opt/spark-engine/.venv/bin/python scripts/build-exllamav3.sh \
    && test "$(git -C third_party/exllamav3-src rev-parse HEAD)" = "${EXLLAMAV3_COMMIT}" \
    && test -f third_party/exllamav3/lib/libexllamav3_ext.so
# one-box/1-build.sh: cargo build --release --locked in engine-rs, against the venv's libtorch.
RUN export LIBTORCH="$(/opt/spark-engine/.venv/bin/python -c 'import os, torch; print(os.path.dirname(torch.__file__))')" \
    && cd engine-rs \
    && cargo build --release --locked \
    && test -x target/release/spark-engine
# Build-time sm_121 kernel scan (scan-sm121.py; rules in docs/recipe-authoring.md): the engine's and exllamav3's device code must
# carry an image a GB10 loads.
COPY scan-sm121.py /opt/vonk-build/scan-sm121.py
RUN python3 /opt/vonk-build/scan-sm121.py --require /opt/spark-engine/engine-rs/target/release/spark-engine --require /opt/spark-engine/third_party/exllamav3/lib/libexllamav3_ext.so

FROM nvcr.io/nvidia/cuda:13.0.2-runtime-ubuntu24.04@sha256:bbfc230dfd4c3bb2eadacdc22cb7e2ea3453e93bb3ee40e241357eb0bcd5c6a6
ARG RTN_COMMIT
ARG RTN_ARCHIVE_SHA256
LABEL org.opencontainers.image.source="https://github.com/runtimenoteslabs/DeepSeek-V4.1-Flash-1214-1x-DGX-Spark" \
      org.opencontainers.image.revision="${RTN_COMMIT}" \
      org.opencontainers.image.licenses="MIT" \
      io.vonk.source-archive-sha256="${RTN_ARCHIVE_SHA256}" \
      ai.vonkforge.runtime-interface="v1"
ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1
# python3 (3.12, the venv's interpreter), libibverbs1 + ibverbs-providers (the engine links libibverbs; mlx5 provider for the
# ConnectX-7), procps (the creator's stop script calls pgrep and pkill).
RUN apt-get update \
    && apt-get install --no-install-recommends --yes ibverbs-providers libibverbs1 procps python3 \
    && rm -rf /var/lib/apt/lists/* \
    && if ! getent group 10001 >/dev/null; then groupadd --gid 10001 vonk; fi \
    && if ! getent passwd 10001 >/dev/null; then useradd --uid 10001 --gid 10001 --home-dir /outputs/cache/home --no-create-home --shell /usr/sbin/nologin vonk; fi
# Only what the serve scripts use (the layout scripts/env.sh and the engine's rpath expect under /opt/spark-engine).
COPY --from=build /opt/spark-engine/.venv /opt/spark-engine/.venv
COPY --from=build /opt/spark-engine/engine-rs/serve /opt/spark-engine/engine-rs/serve
COPY --from=build /opt/spark-engine/scripts/env.sh /opt/spark-engine/scripts/env.sh
COPY --from=build /opt/spark-engine/third_party/exllamav3/lib /opt/spark-engine/third_party/exllamav3/lib
COPY --from=build /opt/spark-engine/third_party/exllamav3/LICENSE /opt/spark-engine/third_party/exllamav3/LICENSE
COPY --from=build /opt/spark-engine/LICENSE /opt/spark-engine/THIRD_PARTY.md /opt/spark-engine/
COPY --from=build --chmod=0755 /opt/spark-engine/engine-rs/target/release/spark-engine /opt/spark-engine/engine-rs/target/release/spark-engine
# The libraries scripts/env.sh puts on the path (the exllamav3 library, torch's and its NVIDIA wheels', the CUDA runtime);
# libcuda (the driver) comes from the host at run time.
RUN bash -c 'SPARK_PYTHON=/opt/spark-engine/.venv/bin/python; source /opt/spark-engine/scripts/env.sh; unset LD_PRELOAD; \
      ! ldd /opt/spark-engine/engine-rs/target/release/spark-engine /opt/spark-engine/third_party/exllamav3/lib/libexllamav3_ext.so \
        | grep "not found" | grep -v -e libcuda.so -e libnvidia'
COPY --chmod=0755 ds41-one-box-serve /opt/vonk/bin/spark-engine-serve

ENV PATH=/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
WORKDIR /opt/vonk
USER 10001:10001
ENTRYPOINT []

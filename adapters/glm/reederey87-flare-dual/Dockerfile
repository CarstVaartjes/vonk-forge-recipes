# Reederey87's GLM-5.3-Flash-FP4-Local Flare path (glm53-flash-fp4-b12x-2x-dgx-spark at 0507c3a, Apache-2.0): NVIDIA's Flare
# (NVIDIA/hyperflare-inference 571a4471) serving a core that Ignition exports on the two Sparks. The creator publishes no
# image of this path (its scripts/flare_build.sh, flare_native_deps.sh and flare_prepare_recipes_env.sh build on the Spark),
# so this builds the same pieces, pinned the way recipes/flare-glm53.json pins them:
#   - the serving binary: flare 571a4471 with the creator's patches/flare-mixed-prefill-cap.patch (a decode-aware cap on
#     prefill tokens per step; the kit's native arm f754cd21), `cargo build --release --locked --manifest-path flare-cli/Cargo.toml`;
#   - the export stack, Python 3.12: hyperflare-recipes 339ca580, ignition and flare-heliopause from the unpatched flare
#     571a4471, flashinfer e34540cc7 (BUILD_NVEP=0, FLASHINFER_BUILD_NO_PIP=1, CUTE_DSL_ARCH=sm_121a), the Python packages
#     locked in requirements.lock (our resolution: the creator's uv.lock was left unlocked).
# Both flare trees and hyperflare-recipes are pinned by full commit and by the sha256 of their codeload archive; flashinfer
# (dynamic version from git) is fetched by its commit and checked. The build fails closed if any differs. CUDA 13.0 is the
# creator hosts' toolkit. Thin layer on top: the launcher, the committed development signing identity, the licence texts and
# the non-root user.
ARG FLARE_COMMIT=571a44712a281dd2b523585ad57a8811405d063d
ARG FLARE_ARCHIVE_SHA256=18f537c27544e5666e69f1956169df867e7057230a80b6ef352a87f27cab8e6d
ARG RECIPES_COMMIT=339ca580a3447e6c2d75afc163c3efe4491c64dc
ARG RECIPES_ARCHIVE_SHA256=405652ef8b53da5bb46ad24944a5add11a570771a803302294f60e91457a64aa
ARG FLASHINFER_COMMIT=e34540cc795c7a0be67943e9db1bf0518ec459ae

FROM nvcr.io/nvidia/cuda:13.0.2-devel-ubuntu24.04@sha256:5dc1bca23d05bd37b011be68ec470c03b403a5da07ec3a86e41af9470e9d0cc6
ARG FLARE_COMMIT
ARG FLARE_ARCHIVE_SHA256
ARG RECIPES_COMMIT
ARG RECIPES_ARCHIVE_SHA256
ARG FLASHINFER_COMMIT

LABEL org.opencontainers.image.source="https://github.com/Reederey87/glm53-flash-fp4-b12x-2x-dgx-spark" \
      org.opencontainers.image.revision="0507c3a24554ab3d899cecd2655d997696aed68e" \
      org.opencontainers.image.licenses="Apache-2.0" \
      io.vonk.source-archive-sha256="${FLARE_ARCHIVE_SHA256}"

ENV DEBIAN_FRONTEND=noninteractive LC_ALL=C.UTF-8 PATH="/root/.cargo/bin:${PATH}"
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        build-essential ca-certificates cmake curl git ibverbs-providers libibverbs-dev liburing-dev libpython3.12-dev \
        libssl-dev nasm ninja-build patch pkg-config protobuf-compiler python3.12 python3.12-dev python3.12-venv \
    && rm -rf /var/lib/apt/lists/*
RUN curl --proto '=https' --tlsv1.2 -fsSL https://sh.rustup.rs -o /tmp/rustup-init.sh \
    && sh /tmp/rustup-init.sh -y --profile minimal --default-toolchain 1.94.1 \
    && rm /tmp/rustup-init.sh \
    && test "$(rustc --version | cut -d' ' -f2)" = 1.94.1

# The export stack's Python packages, from the hash lock.
COPY requirements.lock /opt/flare/requirements.lock
RUN python3.12 -m venv /opt/flare/venv \
    && /opt/flare/venv/bin/python -m pip install --no-cache-dir --require-hashes --no-deps -r /opt/flare/requirements.lock

# The unpatched flare tree (ignition and the heliopause extension) and hyperflare-recipes.
WORKDIR /opt/flare/src
RUN curl -fsSL --retry 3 -o /tmp/flare.tar.gz "https://codeload.github.com/NVIDIA/hyperflare-inference/tar.gz/${FLARE_COMMIT}" \
    && echo "${FLARE_ARCHIVE_SHA256}  /tmp/flare.tar.gz" | sha256sum -c - \
    && mkdir flare \
    && tar -xzf /tmp/flare.tar.gz -C flare --strip-components=1 \
    && curl -fsSL --retry 3 -o /tmp/recipes.tar.gz "https://codeload.github.com/local-inference-lab/hyperflare-recipes/tar.gz/${RECIPES_COMMIT}" \
    && echo "${RECIPES_ARCHIVE_SHA256}  /tmp/recipes.tar.gz" | sha256sum -c - \
    && mkdir hyperflare-recipes \
    && tar -xzf /tmp/recipes.tar.gz -C hyperflare-recipes --strip-components=1 \
    && rm /tmp/flare.tar.gz /tmp/recipes.tar.gz
# flashinfer takes its version from git, so it is a checkout of the commit, not an archive.
RUN git init -q flashinfer \
    && git -C flashinfer fetch -q --depth 1 https://github.com/local-inference-lab/flashinfer.git "${FLASHINFER_COMMIT}" \
    && git -C flashinfer checkout -q --detach FETCH_HEAD \
    && test "$(git -C flashinfer rev-parse HEAD)" = "${FLASHINFER_COMMIT}"

# Local packages without their dependencies (the lock holds those). BUILD_NVEP=0 FLASHINFER_BUILD_NO_PIP=1 CUTE_DSL_ARCH=sm_121a
# are the creator's build environment (scripts/flare_env.sh); the jobs are its CARGO_BUILD_JOBS=2 MAX_JOBS=2.
# The import smoke runs from /, not WORKDIR: /opt/flare/src/flashinfer (the checkout) would shadow the package as a namespace package.
# --no-build-isolation: the build backends' CLIs (maturin, ninja) come from the venv, so its bin is on PATH for these steps.
ENV PATH="/opt/flare/venv/bin:${PATH}" BUILD_NVEP=0 FLASHINFER_BUILD_NO_PIP=1 CUTE_DSL_ARCH=sm_121a CARGO_BUILD_JOBS=2 MAX_JOBS=2 CUDA_HOME=/usr/local/cuda
RUN /opt/flare/venv/bin/python -m pip install --no-cache-dir --no-deps --no-build-isolation /opt/flare/src/flare/heliopause \
    && /opt/flare/venv/bin/python -m pip install --no-cache-dir --no-deps --no-build-isolation -e /opt/flare/src/flashinfer \
    && /opt/flare/venv/bin/python -m pip install --no-cache-dir --no-deps --no-build-isolation -e /opt/flare/src/flare \
    && /opt/flare/venv/bin/python -m pip install --no-cache-dir --no-deps --no-build-isolation -e /opt/flare/src/hyperflare-recipes \
    && cd / \
    && /opt/flare/venv/bin/python -c "import torch, flashinfer, b12x, ignition, hyperflare_recipes, flare_heliopause" \
    && test -x /opt/flare/venv/bin/ignition

# The serving binary: a separate patched copy of the same flare tree (the creator's native arm).
COPY patches/flare-mixed-prefill-cap.patch /opt/flare/patches/flare-mixed-prefill-cap.patch
RUN test "$(sha256sum /opt/flare/patches/flare-mixed-prefill-cap.patch | cut -d' ' -f1)" = 5459b44d7011a4951ebfe11dd1b57cbb3089f06f5bc5f0af5ed64145778ed252 \
    && mkdir -p /opt/flare/native \
    && cp -a /opt/flare/src/flare/. /opt/flare/native/ \
    && cd /opt/flare/native \
    && patch -p1 --no-backup-if-mismatch < /opt/flare/patches/flare-mixed-prefill-cap.patch \
    && cargo build --release --locked --manifest-path flare-cli/Cargo.toml \
    && install -D -m 0755 flare-cli/target/release/flare /opt/flare/bin/flare \
    && ! ldd /opt/flare/bin/flare | grep 'not found' \
    && /opt/flare/bin/flare --version \
    && cd / && rm -rf /opt/flare/native /root/.cargo/registry /root/.cargo/git

RUN install -D -m 0644 /opt/flare/src/flare/LICENSE /opt/vonk/licenses/flare/LICENSE \
    && install -D -m 0644 /opt/flare/src/flare/NOTICE /opt/vonk/licenses/flare/NOTICE \
    && install -D -m 0644 /opt/flare/src/hyperflare-recipes/LICENSE /opt/vonk/licenses/hyperflare-recipes/LICENSE \
    && install -D -m 0644 /opt/flare/src/hyperflare-recipes/NOTICE /opt/vonk/licenses/hyperflare-recipes/NOTICE \
    && install -D -m 0644 /opt/flare/src/flashinfer/LICENSE /opt/vonk/licenses/flashinfer/LICENSE \
    && install -D -m 0644 /opt/flare/src/flashinfer/NOTICE /opt/vonk/licenses/flashinfer/NOTICE
COPY LICENSE NOTICE /opt/vonk/licenses/kit/

# The launcher (it derives the public development signing identity at start; see its note).
COPY --chmod=0755 flare-serve /opt/vonk/bin/flare-serve

RUN test -x /opt/vonk/bin/flare-serve \
    && if ! getent group 10001 >/dev/null; then groupadd --gid 10001 vonk; fi \
    && if ! getent passwd 10001 >/dev/null; then useradd --uid 10001 --gid 10001 --home-dir /state --no-create-home --shell /usr/sbin/nologin vonk; fi \
    && install --directory --owner 10001 --group 10001 /state /outputs /outputs/cache

ENV HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    DO_NOT_TRACK=1 \
    HOME=/state \
    XDG_CACHE_HOME=/outputs/cache \
    TRITON_CACHE_DIR=/outputs/cache/triton \
    TORCHINDUCTOR_CACHE_DIR=/outputs/cache/inductor \
    TORCH_EXTENSIONS_DIR=/outputs/cache/torch_extensions \
    PATH="/opt/flare/bin:/opt/flare/venv/bin:/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"

# Ignition starts the flare binary itself (checkpoint-transport); it must resolve to the patched one.
RUN cd / && /opt/flare/venv/bin/python -c "from ignition.cli.runtime import binary; assert str(binary()) == '/opt/flare/bin/flare', binary()"

WORKDIR /state
USER 10001:10001
ENTRYPOINT []

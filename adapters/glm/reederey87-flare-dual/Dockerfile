# Reederey87's GLM-5.3-Flash-FP4-Local Flare path (glm53-flash-fp4-b12x-2x-dgx-spark, Apache-2.0): NVIDIA's Flare
# (NVIDIA/hyperflare-inference 4c89a8c9, v0.7.8) serving a core that Ignition exports on the two Sparks with the v0.7.5 stack. The creator publishes no
# image of this path (its scripts/flare_build_binary_arm.sh, flare_native_deps.sh and the stack-075 window kit build on the Spark),
# so this builds the same pieces, pinned the way its v0.7.5 vision production pins them (stack-075, RELEASES of
# https://github.com/Reederey87/glm53-flash-fp4-b12x-2x-dgx-spark/blob/5108022a5607c3f8035a5a1ccdb4d96ae839e541/scripts/flare_refresh_stack.py
# and the launch of .../scripts/flare_candidate.py at the same commit; a change to that RELEASES list is a reason to review this recipe):
#   - the serving binary: flare 4c89a8c9 with the creator's patches/flare-078-mixed-prefill-cap.patch (a decode-aware cap on prefill
#     tokens per step; the kit's native arm 789188f6, recipes/flare-production-decision-20261222.json). The creator serves the core
#     of the v0.7.5 stack with it (REVIEWED_PAIRINGS in its scripts/flare_run.py) and did not export again;
#   - the exporting binary, which Ignition starts: flare a0df39ba with the creator's patches/stack-075/flare-mixed-prefill-cap.patch (a decode-aware cap on
#     prefill tokens per step; the kit's native arm 1b719af9), `cargo build --release --locked --manifest-path flare-cli/Cargo.toml`;
#   - the export stack, Python 3.12: hyperflare-recipes ba577682, ignition and flare-heliopause from flare a0df39ba, flashinfer
#     2a609f33 (BUILD_NVEP=0, FLASHINFER_BUILD_NO_PIP=1, CUTE_DSL_ARCH=sm_121a), the Python packages locked in requirements.lock (our
#     resolution of the creator's recipes/flare-075/uv.lock), and the creator's two stack-075 export patches: Flare #954 (RoCE
#     load programs, patches/stack-075/flare-roce-load-programs-954.patch) on Ignition and the GLM vision A16 activations
#     (patches/stack-075/recipes-glm53-vision-a16.patch) on hyperflare-recipes. FlashInfer needs no overlay at this pin.
# Both flare trees and hyperflare-recipes are pinned by full commit and by the sha256 of their codeload archive; flashinfer
# (dynamic version from git) is fetched by its commit and checked. The build fails closed if any differs. CUDA 13.0 is the
# creator hosts' toolkit. Thin layer on top: the launcher, the committed development signing identity, the licence texts and
# the non-root user.
ARG FLARE_COMMIT=a0df39ba0943e6fa75072600f3da433b0c1167f5
ARG FLARE_ARCHIVE_SHA256=76905522df272ad0ebfcec44821c7c5f1f8723fc6c262abc82c8dc08164a5505
ARG FLARE_SERVE_COMMIT=4c89a8c92da7b4f54bf927141b76bcf8487c9c3d
ARG FLARE_SERVE_ARCHIVE_SHA256=6c5bc92ebcbdf42d8d603e0c5ee4cfa5993ba0c19d5cf1c83e3ed852c61dbf23
ARG RECIPES_COMMIT=ba5776820a0dca643d7e05670f39bd5b9db4b3a6
ARG RECIPES_ARCHIVE_SHA256=ac3ffcebbd10d7aa8bbbffe7f7382eb91123c83a0f2887dc009a535e9ccb5087
ARG FLASHINFER_COMMIT=2a609f33da9d1704204503b8eb5a30cceb9d9133

FROM nvcr.io/nvidia/cuda:13.0.2-devel-ubuntu24.04@sha256:5dc1bca23d05bd37b011be68ec470c03b403a5da07ec3a86e41af9470e9d0cc6
ARG FLARE_COMMIT
ARG FLARE_ARCHIVE_SHA256
ARG FLARE_SERVE_COMMIT
ARG FLARE_SERVE_ARCHIVE_SHA256
ARG RECIPES_COMMIT
ARG RECIPES_ARCHIVE_SHA256
ARG FLASHINFER_COMMIT

LABEL org.opencontainers.image.source="https://github.com/Reederey87/glm53-flash-fp4-b12x-2x-dgx-spark" \
      org.opencontainers.image.revision="5108022a5607c3f8035a5a1ccdb4d96ae839e541" \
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

# The flare tree (ignition and the heliopause extension) and hyperflare-recipes.
WORKDIR /opt/flare/src
RUN curl -fsSL --retry 3 -o /tmp/flare.tar.gz "https://codeload.github.com/NVIDIA/hyperflare-inference/tar.gz/${FLARE_COMMIT}" \
    && echo "${FLARE_ARCHIVE_SHA256}  /tmp/flare.tar.gz" | sha256sum -c - \
    && mkdir flare \
    && tar -xzf /tmp/flare.tar.gz -C flare --strip-components=1 \
    && curl -fsSL --retry 3 -o /tmp/recipes.tar.gz "https://codeload.github.com/local-inference-lab/hyperflare-blackwell-recipes/tar.gz/${RECIPES_COMMIT}" \
    && echo "${RECIPES_ARCHIVE_SHA256}  /tmp/recipes.tar.gz" | sha256sum -c - \
    && mkdir hyperflare-recipes \
    && tar -xzf /tmp/recipes.tar.gz -C hyperflare-recipes --strip-components=1 \
    && rm /tmp/flare.tar.gz /tmp/recipes.tar.gz
# flashinfer takes its version from git, so it is a checkout of the commit, not an archive.
RUN git init -q flashinfer \
    && git -C flashinfer fetch -q --depth 1 https://github.com/local-inference-lab/flashinfer.git "${FLASHINFER_COMMIT}" \
    && git -C flashinfer checkout -q --detach FETCH_HEAD \
    && test "$(git -C flashinfer rev-parse HEAD)" = "${FLASHINFER_COMMIT}"

# The creator's two stack-075 export patches, each checked against the digest of the patch and of the file before and after
# (the creator's patches/MANIFEST.json entries stack-075-flare-roce-load-programs-954 and stack-075-recipes-glm53-vision-a16).
# The serving binary below is built from a copy of the same tree, so the copy carries the Ignition patch too; it is Python
# and no part of the Rust build.
COPY patches/stack-075/ /opt/flare/patches/
RUN cd /opt/flare/patches \
    && echo "6a13402b12b719caeeb2582dfd76b48153f09a3d58bc4bc150ef3bb300045228  flare-roce-load-programs-954.patch" | sha256sum -c - \
    && echo "c3dc2e9e184aca9db1868d969fc82787a1ec7a4a8fe9e0ad940cd5138ddbdd9b  recipes-glm53-vision-a16.patch" | sha256sum -c - \
    && cd /opt/flare/src/flare \
    && echo "26e59b0f135350f9ebe88fbf96bd81013fafeacdfc29d38195b866aa3b229ab1  ignition/components/roce/_preparation.py" | sha256sum -c - \
    && patch -p1 --no-backup-if-mismatch < /opt/flare/patches/flare-roce-load-programs-954.patch \
    && echo "863b4c686e7b3ac2e42bcf60c258cb6a308be140bfc3268f8bc77f3ce94a9c93  ignition/components/roce/_preparation.py" | sha256sum -c - \
    && cd /opt/flare/src/hyperflare-recipes \
    && echo "127cc11373a3c3d2c5861c00be253524068304cb741702d9797f77ff439723b4  hyperflare_recipes/recipes/glm53/vision.py" | sha256sum -c - \
    && patch -p1 --no-backup-if-mismatch < /opt/flare/patches/recipes-glm53-vision-a16.patch \
    && echo "58925d0da536a23b51224688d3a3d957a547fda2172149eac910164c23d87363  hyperflare_recipes/recipes/glm53/vision.py" | sha256sum -c -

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

# The exporting binary: a separate patched copy of the same flare tree (the creator's native arm 1b719af9).
RUN test "$(sha256sum /opt/flare/patches/flare-mixed-prefill-cap.patch | cut -d' ' -f1)" = 0714e51279fad1b7e18ab31789039975ea16e540000a316a547902203ad87029 \
    && mkdir -p /opt/flare/native \
    && cp -a /opt/flare/src/flare/. /opt/flare/native/ \
    && cd /opt/flare/native \
    && patch -p1 --no-backup-if-mismatch < /opt/flare/patches/flare-mixed-prefill-cap.patch \
    && cargo build --release --locked --manifest-path flare-cli/Cargo.toml \
    && install -D -m 0755 flare-cli/target/release/flare /opt/flare/bin/flare \
    && ! ldd /opt/flare/bin/flare | grep 'not found' \
    && /opt/flare/bin/flare --version \
    && cd / && rm -rf /opt/flare/native /root/.cargo/registry /root/.cargo/git

# The serving binary (the creator's native arm 789188f6), outside the export stack's PATH so that Ignition never starts it.
COPY patches/flare-078-mixed-prefill-cap.patch /opt/flare/patches/
RUN echo "5913ba7b207a5f5c7fefcc0ad70f4712cc97c408be316b01ddffcd2b6a94fa3c  /opt/flare/patches/flare-078-mixed-prefill-cap.patch" | sha256sum -c - \
    && curl -fsSL --retry 3 -o /tmp/flare.tar.gz "https://codeload.github.com/NVIDIA/hyperflare-inference/tar.gz/${FLARE_SERVE_COMMIT}" \
    && echo "${FLARE_SERVE_ARCHIVE_SHA256}  /tmp/flare.tar.gz" | sha256sum -c - \
    && mkdir -p /opt/flare/native \
    && tar -xzf /tmp/flare.tar.gz -C /opt/flare/native --strip-components=1 \
    && rm /tmp/flare.tar.gz \
    && cd /opt/flare/native \
    && patch -p1 --no-backup-if-mismatch < /opt/flare/patches/flare-078-mixed-prefill-cap.patch \
    && cargo build --release --locked --manifest-path flare-cli/Cargo.toml \
    && install -D -m 0755 flare-cli/target/release/flare /opt/flare/serve/flare \
    && ! ldd /opt/flare/serve/flare | grep 'not found' \
    && /opt/flare/serve/flare --version \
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

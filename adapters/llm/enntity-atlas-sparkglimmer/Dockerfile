# Enntity's SparkGlimmer 0.1.0 (Enntity/sparkglimmer at commit bd28fc55, AGPL-3.0-only) serves Muse Glimmer 1.5 30B NVFP4
# text on one DGX Spark in strict mode with Atlas, Enntity's fork of the Atlas inference engine (Enntity/atlas,
# AGPL-3.0-only): one Rust binary (`spark`) with its own CUDA kernels and an OpenAI-compatible server. The creator
# publishes no image: its start.sh builds the binary on the host and runs `spark serve`. So this builds the same piece
# from the kit's pins:
#   - the engine: the Atlas commit (and git tree) of the kit's install/atlas-source.json, fetched as its codeload
#     archive and checked by sha256 (the archive is over the package's source-file limit, so it is not vendored), built
#     as start.sh's build_engine does: Rust 1.93.1 (the workspace's rust-toolchain.toml), `cargo build --locked
#     --release -p spark-server` with ATLAS_TARGET_HW=gb10, ATLAS_TARGET_MODEL=muse-glimmer-1.5,
#     ATLAS_TARGET_QUANT=nvfp4, CUDARC_CUDA_VERSION=13000 and CARGO_BUILD_JOBS=4, on CUDA 13.4 (the creator's toolkit);
#   - the runtime: the CUDA 13.4.1 runtime image (ubuntu24.04, arm64, by digest) with the binary, its NCCL and
#     ibverbs libraries (the build's default features link them), the checkout's jinja-templates directory (the
#     engine reads its Muse Glimmer chat template override from there, relative to its working directory, which
#     start.sh sets to the checkout; the wrapper runs it from /opt/sparkglimmer), the licence texts, the Controller wrapper
#     (atlas-serve) and the non-root user. The build runs the wrapper's check and the ldd check on the binary.
# Kit: https://github.com/Enntity/sparkglimmer/tree/bd28fc5587c092100ede1ddd0d631581fd73278a
ARG ATLAS_COMMIT=f7318e5725e2d78b645f5b0f34fd333bf8008593
ARG ATLAS_ARCHIVE_SHA256=686c09eaa50884328aea264d99c9aaa419e6f66779310e640d707897023f481b

FROM docker.io/nvidia/cuda:13.4.1-devel-ubuntu24.04@sha256:d44d6dc249c2c8330d0b380c595a514f0e86137fcc717fe7a4389a25720ade37 AS engine
ARG ATLAS_COMMIT
ARG ATLAS_ARCHIVE_SHA256
ENV DEBIAN_FRONTEND=noninteractive LC_ALL=C.UTF-8 PATH="/root/.cargo/bin:${PATH}"
# NCCL stays on the base's CUDA 13.4 build: unpinned, apt takes the newest libnccl-dev (another CUDA minor),
# which the held libnccl2 cannot satisfy. Not named NCCL_VERSION: the CUDA images set that ENV, which overrides an ARG.
ARG NCCL_PIN=2.31.2-1+cuda13.4
RUN apt-get update \
    && apt-get install -y --no-install-recommends --allow-change-held-packages \
       build-essential ca-certificates curl pkg-config cmake libclang-dev libibverbs-dev librdmacm-dev \
       "libnccl-dev=${NCCL_PIN}" "libnccl2=${NCCL_PIN}" \
    && rm -rf /var/lib/apt/lists/*
RUN curl --proto '=https' --tlsv1.2 -fsSL https://sh.rustup.rs -o /tmp/rustup-init.sh \
    && sh /tmp/rustup-init.sh -y --profile minimal --default-toolchain 1.93.1 \
    && rm /tmp/rustup-init.sh \
    && test "$(rustc --version | cut -d' ' -f2)" = 1.93.1
WORKDIR /opt/atlas
RUN curl -fsSL --retry 3 -o /tmp/atlas.tar.gz "https://codeload.github.com/Enntity/atlas/tar.gz/${ATLAS_COMMIT}" \
    && echo "${ATLAS_ARCHIVE_SHA256}  /tmp/atlas.tar.gz" | sha256sum -c - \
    && tar -xzf /tmp/atlas.tar.gz --strip-components=1 \
    && rm /tmp/atlas.tar.gz
# start.sh's build environment (its build_engine step).
ENV ATLAS_TARGET_HW=gb10 ATLAS_TARGET_MODEL=muse-glimmer-1.5 ATLAS_TARGET_QUANT=nvfp4 CUDARC_CUDA_VERSION=13000 \
    CARGO_BUILD_JOBS=4 CUDA_HOME=/usr/local/cuda LIBRARY_PATH=/usr/local/cuda/lib64/stubs
RUN cargo build --locked --release -p spark-server \
    && install -D -m 0755 target/release/spark /opt/sparkglimmer/bin/spark \
    && install -D -m 0644 LICENSE /opt/sparkglimmer/licenses/atlas/LICENSE \
    && cp -r jinja-templates /opt/sparkglimmer/jinja-templates

FROM docker.io/nvidia/cuda:13.4.1-runtime-ubuntu24.04@sha256:2eaf346843c93ae617a718818f4a804e2c46c0d97a85392212ec5b310ee57962
ARG ATLAS_COMMIT

LABEL org.opencontainers.image.source="https://github.com/Enntity/sparkglimmer" \
      org.opencontainers.image.revision="bd28fc5587c092100ede1ddd0d631581fd73278a" \
      org.opencontainers.image.licenses="AGPL-3.0-only" \
      io.vonk.atlas.source="https://github.com/Enntity/atlas" \
      io.vonk.atlas.revision="${ATLAS_COMMIT}" \
      ai.vonkforge.runtime-interface="v1"

ENV DEBIAN_FRONTEND=noninteractive LC_ALL=C.UTF-8
ARG NCCL_PIN=2.31.2-1+cuda13.4
RUN apt-get update \
    && apt-get install -y --no-install-recommends --allow-change-held-packages \
       ca-certificates python3 "libnccl2=${NCCL_PIN}" libibverbs1 librdmacm1 ibverbs-providers libnl-3-200 libnl-route-3-200 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=engine /opt/sparkglimmer/bin/spark /opt/sparkglimmer/bin/spark
COPY --from=engine /opt/sparkglimmer/jinja-templates /opt/sparkglimmer/jinja-templates
COPY --from=engine /opt/sparkglimmer/licenses/atlas/LICENSE /opt/vonk/licenses/atlas/LICENSE
RUN ! ldd /opt/sparkglimmer/bin/spark | grep "not found" | grep -v -e libcuda.so -e libnvidia

COPY LICENSE NOTICE /opt/vonk/licenses/sparkglimmer/
COPY --chmod=0755 atlas-serve /opt/vonk/bin/atlas-serve

ENV PYTHONDONTWRITEBYTECODE=1
RUN cd / && python3 /opt/vonk/bin/atlas-serve --check \
    && if ! getent group 10001 >/dev/null; then groupadd --gid 10001 vonk; fi \
    && if ! getent passwd 10001 >/dev/null; then \
         useradd --uid 10001 --gid 10001 --home-dir /outputs/cache/home --no-create-home --shell /usr/sbin/nologin vonk; fi

WORKDIR /opt/vonk
USER 10001:10001
ENTRYPOINT []

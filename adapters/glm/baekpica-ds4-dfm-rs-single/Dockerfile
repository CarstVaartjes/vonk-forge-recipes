# Baekpica/ds4-dfm-rs (Rust-host continuation of antirez ds4) for the GLM 5.3 Flash Uncensored Mixed GGUF on DGX Spark.
#
# The creator's record (docs/models/glm53-uncensored.md, commit b9a630f0) serves one weight owner
# (ds4_weight_server) and one worker (ds4-server). It builds with
# `make CUDA=1 CUDA_ARCH=sm_121a -j1 ds4 ds4-server ds4-bench ds4_weight_server`; that line fails in our image build
# (batch CI #4230: `ptxas error: Instruction 'cvt with .e2m1x2' not supported on .target 'sm_121'`, then
# `make: *** [Makefile:919: ds4_cuda.o] Error 255`). We therefore build with `make cuda-spark`, the GB10 target of the
# creator's own docker/Dockerfile and of our Hy4 ds4 adapter; it also builds ds4_weight_server. The commit is pinned by full sha and by the sha256 of its
# codeload archive; the build fails closed if either differs. The Rust toolchain is the one of the commit's
# rust-toolchain.toml. The kit declares nothing machine-readable, so the pins live here and in the Model.
ARG DS4_COMMIT=b9a630f0f766dfec93136f1c6ecde347135eff6c
ARG DS4_ARCHIVE_SHA256=5095013166690b354dea5cc7798317a2c039442cd337a66f27e4685051d970ec

FROM docker.io/nvidia/cuda:13.0.0-devel-ubuntu24.04@sha256:38c2598ded0fd3ed2b0b13351543fde493faba43ae580f81f0a9ab58d76fdd2d AS build
ARG DS4_COMMIT
ARG DS4_ARCHIVE_SHA256
RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential ca-certificates cmake curl \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /opt/src
RUN test "$(uname -m)" = aarch64 \
    && curl -fsSL "https://codeload.github.com/Baekpica/ds4-dfm-rs/tar.gz/${DS4_COMMIT}" -o ds4.tar.gz \
    && echo "${DS4_ARCHIVE_SHA256}  ds4.tar.gz" | sha256sum -c - \
    && mkdir ds4 \
    && tar -xzf ds4.tar.gz -C ds4 --strip-components=1 \
    && rm ds4.tar.gz
WORKDIR /opt/src/ds4
ENV PATH="/root/.cargo/bin:${PATH}"
RUN curl --proto '=https' --tlsv1.2 -fsSL https://sh.rustup.rs -o /tmp/rustup-init.sh \
    && sh /tmp/rustup-init.sh -y --default-toolchain none \
    && rm /tmp/rustup-init.sh \
    && rustup show active-toolchain
RUN make -j"$(nproc)" cuda-spark \
    && test -x ds4-server && test -x ds4_weight_server

FROM docker.io/nvidia/cuda:13.0.0-runtime-ubuntu24.04@sha256:532381a7bf759bbe4d9c783468bc2cc4766cf656da5814fb04e049dc58fe268b
ARG DS4_COMMIT
ARG DS4_ARCHIVE_SHA256

LABEL org.opencontainers.image.source="https://github.com/Baekpica/ds4-dfm-rs" \
      org.opencontainers.image.revision="${DS4_COMMIT}" \
      org.opencontainers.image.licenses="MIT" \
      io.vonk.source-archive-sha256="${DS4_ARCHIVE_SHA256}"

RUN groupadd --gid 10001 vonk \
    && useradd --uid 10001 --gid 10001 --home-dir /state --no-create-home \
        --shell /usr/sbin/nologin vonk \
    && install --directory --owner 10001 --group 10001 /opt/vonk/bin /state
COPY --from=build --chmod=0755 /opt/src/ds4/ds4-server /opt/vonk/bin/ds4-server
COPY --from=build --chmod=0755 /opt/src/ds4/ds4_weight_server /opt/vonk/bin/ds4-weight-server
COPY --from=build /opt/src/ds4/LICENSE /opt/vonk/LICENSE.ds4
COPY --chmod=0755 launch.sh /opt/vonk/bin/ds4-serve
# A shared library the runtime base lacks fails the image build, not the hardware start.
# libcuda and libnvidia-* are injected by the host driver at run time, so they are not found here.
RUN ! ldd /opt/vonk/bin/ds4-server /opt/vonk/bin/ds4-weight-server | grep "not found" | grep -v -e libcuda.so -e libnvidia

ENV HOME=/state \
    HF_HUB_OFFLINE=1
WORKDIR /state
USER 10001:10001
ENTRYPOINT []

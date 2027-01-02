# Enntity's SparkOmni v0.3.0 (Enntity/sparkomni at commit ea3be364, Apache-2.0) serves MiniCPM-o 5.5 35B-A3B
# NVFP4 on one DGX Spark (GB10, sm_121a): the public Apache-2.0 Glitter core runtime (Enntity/glitter v0.4.2 at
# commit 20130f11) plus SparkOmni's out-of-tree Sparkle plugin (libglitter_sparkle_minicpmo.so) and native C++20/CUDA
# server (sparkomni-server). Zero TensorRT, zero CUTLASS, and zero Python in inference.
#
# Both source trees are fetched from codeload.github.com by pinned commit and SHA-256 verified before compilation.
# Bases: nvcr.io/nvidia/cuda 13.5.0 devel/runtime (ubuntu24.04), each its linux/arm64 image by digest.
# A build-time sm_121 kernel scan (scan-sm121.py) verifies the CUDA device code in libglitter_runtime.so and
# libglitter_sparkle_minicpmo.so before copying them into the final stage; the final stage verifies shared libraries
# with ldd, installs the creator's LICENSE and NOTICE alongside Glitter's LICENSE, and wraps sparkomni-server with
# /opt/vonk/bin/pytorch-server (mapping --max-model-len and --served-model-name and defaulting --model /models).
ARG GLITTER_COMMIT=20130f11b643034ba276782b011e0fb5aa7759ac
ARG GLITTER_ARCHIVE_SHA256=f56cb67b46261fbca5c2a0c0a6c4706a77c7c75f3675dbf9f10e870b4ecfc7db
ARG SPARKOMNI_COMMIT=c4198b77719288ed4e0f1c9fa561799011d65641
ARG SPARKOMNI_ARCHIVE_SHA256=669e8e35704c5e944e2017137d68466ca2007b0581bc189480d36eb264bb10a3

FROM nvcr.io/nvidia/cuda:13.5.0-devel-ubuntu24.04@sha256:b3334ee11120210fb23887a797905003c170b5566101931d99c19413ed32b80d AS builder
ARG GLITTER_COMMIT
ARG GLITTER_ARCHIVE_SHA256
ARG SPARKOMNI_COMMIT
ARG SPARKOMNI_ARCHIVE_SHA256
ARG BUILD_JOBS=4
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update -qq && apt-get install -y -qq --no-install-recommends \
    ca-certificates curl build-essential cmake ninja-build \
    zlib1g-dev libjpeg-turbo8-dev python3 && \
    rm -rf /var/lib/apt/lists/*
WORKDIR /build
RUN curl -fsSL --retry 5 "https://codeload.github.com/Enntity/glitter/tar.gz/${GLITTER_COMMIT}" -o /tmp/glitter.tar.gz \
    && curl -fsSL --retry 5 "https://codeload.github.com/Enntity/sparkomni/tar.gz/${SPARKOMNI_COMMIT}" -o /tmp/sparkomni.tar.gz \
    && echo "${GLITTER_ARCHIVE_SHA256}  /tmp/glitter.tar.gz" | sha256sum -c - \
    && echo "${SPARKOMNI_ARCHIVE_SHA256}  /tmp/sparkomni.tar.gz" | sha256sum -c - \
    && mkdir -p /build/engine /build/sparkomni \
    && tar -xzf /tmp/glitter.tar.gz --strip-components=1 -C /build/engine \
    && tar -xzf /tmp/sparkomni.tar.gz --strip-components=1 -C /build/sparkomni \
    && rm -f /tmp/glitter.tar.gz /tmp/sparkomni.tar.gz
# 1. Build & install public Apache-2.0 Glitter core runtime + CMake SDK.
RUN cmake -S /build/engine -B /build/core-out -GNinja \
      -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_INSTALL_PREFIX=/usr/local \
      -DCMAKE_INSTALL_LIBDIR=lib \
      -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.5/bin/nvcc \
      -DGLITTER_CUDA=ON \
      -DGLITTER_TRT=OFF \
      -DGLITTER_CUDA_ARCH=sm_121a && \
    cmake --build /build/core-out --target glitter glitter_runtime glitter_trt -j "$BUILD_JOBS" && \
    cmake --install /build/core-out
# 2. Build & install out-of-tree SparkOmni Sparkle + sparkomni-server against Glitter::runtime.
RUN cmake -S /build/sparkomni/sparkle -B /build/sparkle-out -GNinja \
      -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.5/bin/nvcc \
      -DCMAKE_PREFIX_PATH=/usr/local \
      -DCMAKE_INSTALL_PREFIX=/usr/local \
      -DCMAKE_INSTALL_LIBDIR=lib && \
    cmake --build /build/sparkle-out -j "$BUILD_JOBS" && \
    cmake --install /build/sparkle-out
# Build-time sm_121 kernel scan (scan-sm121.py; rules in docs/recipe-authoring.md).
COPY scan-sm121.py /opt/vonk-build/scan-sm121.py
RUN python3 /opt/vonk-build/scan-sm121.py \
    --require /usr/local/lib/libglitter_runtime.so \
    --require /usr/local/lib/glitter/sparkles/libglitter_sparkle_minicpmo.so

FROM nvcr.io/nvidia/cuda:13.5.0-runtime-ubuntu24.04@sha256:d90168bb5f4daed0d3a2f73e90c28b6785e4b66fd03ba1b087e215a249487f41
ARG SPARKOMNI_COMMIT
LABEL org.opencontainers.image.source="https://github.com/Enntity/sparkomni" \
      org.opencontainers.image.revision="${SPARKOMNI_COMMIT}" \
      org.opencontainers.image.licenses="Apache-2.0" \
      ai.vonkforge.runtime-interface="v1"
ENV DEBIAN_FRONTEND=noninteractive
# libwebp7 is dlopen'd by sparkomni-server for WebP image decoding.
RUN apt-get update -qq && apt-get install -y -qq --no-install-recommends \
    ca-certificates curl zlib1g libjpeg-turbo8 libwebp7 && \
    rm -rf /var/lib/apt/lists/* && \
    if ! getent group 10001 >/dev/null; then groupadd --gid 10001 vonk; fi && \
    if ! getent passwd 10001 >/dev/null; then \
         useradd --uid 10001 --gid 10001 --home-dir /outputs/cache/home --no-create-home --shell /usr/sbin/nologin vonk; fi
COPY --from=builder /usr/local/bin/glitter /usr/local/bin/glitter
COPY --from=builder /usr/local/bin/sparkomni-server /usr/local/bin/sparkomni-server
COPY --from=builder /usr/local/lib/libglitter_runtime.so /usr/local/lib/libglitter_runtime.so
COPY --from=builder /usr/local/lib/glitter/sparkles/libglitter_sparkle_minicpmo.so /usr/local/lib/glitter/sparkles/libglitter_sparkle_minicpmo.so
COPY --from=builder /build/engine/LICENSE /opt/sparkomni/notices/GLITTER-LICENSE
COPY --from=builder /build/sparkomni/install/glitter-source.json /opt/sparkomni/glitter-source.json
COPY --from=builder /build/sparkomni/install/checkpoints.json /opt/sparkomni/checkpoints.json
COPY --from=builder /build/sparkomni/LICENSE /opt/sparkomni/LICENSE
COPY --from=builder /build/sparkomni/NOTICE /opt/sparkomni/NOTICE
COPY --chmod=0755 pytorch-server /opt/vonk/bin/pytorch-server
ENV LD_LIBRARY_PATH=/usr/local/nvidia/lib:/usr/local/nvidia/lib64:/usr/local/cuda-13.5/lib64:/usr/local/lib:/usr/local/lib/glitter/sparkles
# Verify every shared library of the compiled binaries and plugins resolves (libcuda/libnvidia come from the host).
RUN ! ldd /usr/local/bin/sparkomni-server /usr/local/bin/glitter /usr/local/lib/libglitter_runtime.so /usr/local/lib/glitter/sparkles/libglitter_sparkle_minicpmo.so \
        | grep "not found" | grep -v -e libcuda.so -e libnvidia
WORKDIR /opt/vonk
USER 10001:10001
# As the runtime user, so an unreadable file of the image fails here.
RUN test -x /usr/local/bin/sparkomni-server && /opt/vonk/bin/pytorch-server --check
ENTRYPOINT []

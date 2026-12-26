# amarjeet's Qwen4-35B-A3B-Aldrise tier (amarjeet/dgx-spark-recipes, MIT), native profile (text and images): the ALDRISE engine
# (Aldrise/aldrise-qwen4-spark, Apache-2.0), its C++ OpenAI server q4_http and its drafter library, built from the engine
# commit the kit's profiles.sh pins (FORK_COMMIT, locked in kit-lock.json) and checked against the sha256 of its codeload
# archive. The kit builds on the host (build.sh: `make -j4 CUDA_HOME=... BUILD_DIR=...`, then cuobjdump must list sm_121a
# code in q4_engine); this is that build in the CUDA 13.0 devel image of the engine's own Dockerfile (SM_ARCH sm_121a, the
# Makefile's default, and the driver link stub on LIBRARY_PATH). The final stage is the CUDA 13.0 runtime (cuBLAS and
# cuBLASLt, which q4_engine links) with util-linux's taskset, curl (q4_http runs it for an image given as a web link),
# libwebp7 (q4_http opens it with dlopen for a WebP image, so ldd cannot show it), the engine's settings file and the
# Controller's wrapper. patches/no-local-media-files.diff is ours (security edge): q4_http
# would open any file of the container an image part of a request names; data: URIs, base64 and web links still load.
ARG ALDRISE_COMMIT=4fb6cde15ec3935744b2760e00cbd273bfcbf9da
ARG ALDRISE_ARCHIVE_SHA256=0faa9640a877609dd632d0e9c04712402d9cbf04136c6334d3974a075a349879

FROM docker.io/nvidia/cuda:13.0.0-devel-ubuntu24.04@sha256:38c2598ded0fd3ed2b0b13351543fde493faba43ae580f81f0a9ab58d76fdd2d AS build
ARG ALDRISE_COMMIT
ARG ALDRISE_ARCHIVE_SHA256
RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential ca-certificates curl patch \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /opt/src
RUN test "$(uname -m)" = aarch64 \
    && curl -fsSL "https://codeload.github.com/Aldrise/aldrise-qwen4-spark/tar.gz/${ALDRISE_COMMIT}" -o aldrise.tar.gz \
    && echo "${ALDRISE_ARCHIVE_SHA256}  aldrise.tar.gz" | sha256sum -c - \
    && mkdir aldrise \
    && tar -xzf aldrise.tar.gz -C aldrise --strip-components=1 \
    && rm aldrise.tar.gz
COPY patches/no-local-media-files.diff /opt/src/
RUN patch -p1 --fuzz=0 -d aldrise < no-local-media-files.diff
WORKDIR /opt/src/aldrise
# The driver is supplied by the host at run time; the build links against its stub (the engine's Dockerfile does the same).
ENV LIBRARY_PATH=/usr/local/cuda/lib64/stubs
RUN make -j4 SM_ARCH=sm_121a CUDA_HOME=/usr/local/cuda BUILD_DIR=build \
    && test -x build/q4_engine && test -x build/q4_http && test -f build/libdual_sam_v2.so \
    && elfs="$(/usr/local/cuda/bin/cuobjdump --list-elf build/q4_engine)" \
    && case "${elfs}" in *sm_121a*) ;; *) echo "q4_engine has no sm_121a code" >&2; exit 1 ;; esac

FROM docker.io/nvidia/cuda:13.0.0-runtime-ubuntu24.04@sha256:532381a7bf759bbe4d9c783468bc2cc4766cf656da5814fb04e049dc58fe268b
ARG ALDRISE_COMMIT
ARG ALDRISE_ARCHIVE_SHA256
LABEL org.opencontainers.image.source="https://github.com/amarjeet/dgx-spark-recipes" \
      org.opencontainers.image.revision="182c2d7acb9a447a2fed2601d23a407e87e52948" \
      org.opencontainers.image.licenses="MIT AND Apache-2.0" \
      io.vonk.aldrise.revision="${ALDRISE_COMMIT}" \
      io.vonk.source-archive-sha256="${ALDRISE_ARCHIVE_SHA256}" \
      ai.vonkforge.runtime-interface="v1"
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates curl libwebp7 \
    && rm -rf /var/lib/apt/lists/*
RUN groupadd --gid 10001 vonk \
    && useradd --uid 10001 --gid 10001 --home-dir /outputs/cache/home --no-create-home --shell /usr/sbin/nologin vonk
COPY --from=build --chmod=0755 /opt/src/aldrise/build/q4_engine /opt/aldrise/bin/q4_engine
COPY --from=build --chmod=0755 /opt/src/aldrise/build/q4_http /opt/aldrise/bin/q4_http
COPY --from=build /opt/src/aldrise/build/libdual_sam_v2.so /opt/aldrise/bin/libdual_sam_v2.so
COPY --from=build /opt/src/aldrise/unified_decode.env /opt/aldrise/unified_decode.env
COPY --from=build /opt/src/aldrise/LICENSE /opt/src/aldrise/NOTICE /opt/vonk/licenses/aldrise/
COPY --chmod=0755 aldrise-serve /opt/vonk/bin/aldrise-serve
# A shared library the runtime base lacks fails the image build, not the hardware start.
# libcuda and libnvidia-* are injected by the host driver at run time, so they are not found here.
RUN ! ldd /opt/aldrise/bin/q4_engine /opt/aldrise/bin/q4_http /opt/aldrise/bin/libdual_sam_v2.so | grep "not found" | grep -v -e libcuda.so -e libnvidia
RUN test -x "$(command -v taskset)"

ENV HF_HUB_OFFLINE=1 \
    HOME=/outputs/cache/home \
    XDG_CACHE_HOME=/outputs/cache \
    CUDA_CACHE_PATH=/outputs/cache/cuda
WORKDIR /opt/vonk
USER 10001:10001
ENTRYPOINT []

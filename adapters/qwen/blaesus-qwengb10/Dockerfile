# blaesus/qwengb10 (MIT): a from-scratch C++/CUDA engine (qwengb10) and Rust OpenAI front end (qwenfront) for Qwen4-35B-A3B
# in native BF16 or block-[128,128] FP8, on one DGX Spark (TP=1) or two (TP=2 over ConnectX-7 RDMA).
#
# The creator publishes no image and no binaries (source only, no Dockerfile), so this builds the pinned commit the way
# the README does: the engine with CMake and CUDA 13.0 nvcc (`-gencode arch=compute_121a,code=sm_121a`, from
# engine/CMakeLists.txt), the targets qwengb10 and q4w_convert, and the front end with cargo from its Cargo.lock
# (`cargo fetch --locked`, then an offline `--locked` release build). The commit is pinned by full sha and by the sha256
# of its codeload archive; the build fails closed if either differs. The kit declares nothing machine-readable (its
# checkpoint pins are prose in docs/), so the pins live here and in the Models.
# Bases: rust:1.99.1-bookworm and nvcr.io/nvidia/cuda 13.0.2 devel/runtime (ubuntu24.04), each its linux/arm64 image by
# digest. A build-time sm_121 kernel scan follows (scan-sm121.py). Thin layer on top: the Vonk placement wrapper
# (qwengb10-serve, qwengb10-launch), the peer watchdog, the licence texts and the non-root user.
ARG QWENGB10_COMMIT=c36763a05e2b9f71cd26b7f1c4b53925f07289e3
ARG QWENGB10_ARCHIVE_SHA256=0ae6865ba93a1832e4fe72900a3d43d0930fe92096b4e16d96d34efac0699320

FROM docker.io/library/rust@sha256:e566673f94ee3013baae79d08125b5ca1e66e9be2db8d4e07f2e4f81b5b99807 AS sources
ARG QWENGB10_COMMIT
ARG QWENGB10_ARCHIVE_SHA256
RUN test "$(uname -m)" = aarch64 \
    && curl -fsSL "https://codeload.github.com/blaesus/qwengb10/tar.gz/${QWENGB10_COMMIT}" -o /tmp/qwengb10.tar.gz \
    && echo "${QWENGB10_ARCHIVE_SHA256}  /tmp/qwengb10.tar.gz" | sha256sum -c - \
    && mkdir -p /opt/src/qwengb10 \
    && tar -xzf /tmp/qwengb10.tar.gz -C /opt/src/qwengb10 --strip-components=1 \
    && rm /tmp/qwengb10.tar.gz \
    && test -f /opt/src/qwengb10/frontend/Cargo.lock \
    && test -f /opt/src/qwengb10/engine/CMakeLists.txt

FROM docker.io/library/rust@sha256:e566673f94ee3013baae79d08125b5ca1e66e9be2db8d4e07f2e4f81b5b99807 AS frontend
COPY --from=sources /opt/src/qwengb10 /opt/src/qwengb10
WORKDIR /opt/src/qwengb10/frontend
# patch-image-sources.py removes the front end's local-file image sources (a security edge, see the script).
COPY patch-image-sources.py /opt/vonk-build/patch-image-sources.py
RUN python3 /opt/vonk-build/patch-image-sources.py src/vision.rs
RUN test "$(rustc --version | cut -d' ' -f2)" = 1.99.1 \
    && cargo fetch --locked \
    && cargo build --release --locked --offline \
    && test -x target/release/qwenfront
# The licence and notice files of every crate the lock fetched (the front end links them statically).
RUN mkdir -p /opt/crate-licenses \
    && for crate in "$CARGO_HOME"/registry/src/*/*/; do \
         name=$(basename "$crate"); \
         for f in "$crate"LICENSE* "$crate"COPYING* "$crate"NOTICE* "$crate"COPYRIGHT*; do \
           if [ -f "$f" ]; then mkdir -p "/opt/crate-licenses/$name" && cp "$f" "/opt/crate-licenses/$name/" || exit 1; fi; \
         done; \
       done \
    && test -n "$(ls /opt/crate-licenses)"

FROM nvcr.io/nvidia/cuda:13.0.2-devel-ubuntu24.04@sha256:5dc1bca23d05bd37b011be68ec470c03b403a5da07ec3a86e41af9470e9d0cc6 AS engine
# cmake 3.28 (engine/CMakeLists.txt minimum), libibverbs-dev (q4_comm links ibverbs, also at TP=1), python3 for the scan.
RUN apt-get update \
    && apt-get install --no-install-recommends --yes cmake ninja-build libibverbs-dev python3 \
    && rm -rf /var/lib/apt/lists/*
COPY --from=sources /opt/src/qwengb10 /opt/src/qwengb10
WORKDIR /opt/src/qwengb10
RUN cmake -S engine -B engine/build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc \
    && cmake --build engine/build --target qwengb10 q4w_convert -j"$(nproc)" \
    && test -x engine/build/server/qwengb10 \
    && test -x engine/build/weights/q4w_convert
# Build-time sm_121 kernel scan (scan-sm121.py; rules in docs/recipe-authoring.md): the engine's device code must carry an
# image a GB10 loads (the creator builds sm_121a cubins).
COPY scan-sm121.py /opt/vonk-build/scan-sm121.py
RUN python3 /opt/vonk-build/scan-sm121.py --require engine/build/server/qwengb10

FROM nvcr.io/nvidia/cuda:13.0.2-runtime-ubuntu24.04@sha256:bbfc230dfd4c3bb2eadacdc22cb7e2ea3453e93bb3ee40e241357eb0bcd5c6a6
ARG QWENGB10_COMMIT
ARG QWENGB10_ARCHIVE_SHA256
LABEL org.opencontainers.image.source="https://github.com/blaesus/qwengb10" \
      org.opencontainers.image.revision="${QWENGB10_COMMIT}" \
      org.opencontainers.image.licenses="MIT" \
      io.vonk.source-archive-sha256="${QWENGB10_ARCHIVE_SHA256}" \
      ai.vonkforge.runtime-interface="v1"
# libibverbs1 + ibverbs-providers: the engine links libibverbs (mlx5 provider for the ConnectX-7 RDMA link at TP=2);
# python3 runs the peer watchdog.
RUN apt-get update \
    && apt-get install --no-install-recommends --yes libibverbs1 ibverbs-providers python3 \
    && rm -rf /var/lib/apt/lists/* \
    && if ! getent group 10001 >/dev/null; then groupadd --gid 10001 vonk; fi \
    && if ! getent passwd 10001 >/dev/null; then useradd --uid 10001 --gid 10001 --home-dir /outputs/cache/home --no-create-home --shell /usr/sbin/nologin vonk; fi
COPY --from=engine --chmod=0755 /opt/src/qwengb10/engine/build/server/qwengb10 /opt/qwengb10/bin/qwengb10
COPY --from=engine --chmod=0755 /opt/src/qwengb10/engine/build/weights/q4w_convert /opt/qwengb10/bin/q4w_convert
COPY --from=frontend --chmod=0755 /opt/src/qwengb10/frontend/target/release/qwenfront /opt/qwengb10/bin/qwenfront
COPY --from=sources /opt/src/qwengb10/LICENSE /opt/qwengb10/LICENSE
COPY --from=frontend /opt/crate-licenses /opt/qwengb10/licenses/crates
# libcuda (CUDA::cuda_driver) comes from the host driver at run time.
RUN ! ldd /opt/qwengb10/bin/qwengb10 /opt/qwengb10/bin/q4w_convert /opt/qwengb10/bin/qwenfront | grep "not found" | grep -v -e libcuda.so -e libnvidia
COPY --chmod=0755 qwengb10-serve /opt/vonk/bin/qwengb10-serve
COPY --chmod=0755 qwengb10-launch /opt/vonk/bin/qwengb10-launch
COPY peer_watch.py /opt/vonk/bin/peer_watch.py

ENV PATH=/opt/qwengb10/bin:/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
    HF_HUB_OFFLINE=1
WORKDIR /opt/vonk
USER 10001:10001
ENTRYPOINT []

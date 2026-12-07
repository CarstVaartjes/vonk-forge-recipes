# bonellisystems/DeepSeek-V4.1-Flash-Pico-4x-DGX-Spark (MIT): the Pico v2 `spark-max` (Wave 12) fork of blaesus's dsgb10,
# a from-scratch C++/CUDA engine (dsgb10_rank, with its weight converter dsw_convert and Engram packer engram_pack) and
# Rust OpenAI front end (dsfront) for DeepSeek-V4.1-Flash-1017 at TP=4 on four DGX Sparks.
#
# The creator publishes no image and no binaries (source and scripts only), so this builds the pinned commit the way its
# build.sh does: the engine with CMake and CUDA 13.0 nvcc (`-gencode arch=compute_121a,code=sm_121a`, from
# ds41f-4xgx10-switchless/engine/CMakeLists.txt; only the three targets the recipe runs), and the front end with cargo
# from its Cargo.lock (`cargo fetch --locked`, then an offline `--locked` release build). build.sh's third step, the
# ConnectX-7 TX tagger for the hardware hairpin, is not built: the hairpin is host NIC configuration (sudo tc rules on
# every Spark), which a workload cannot set up, so the recipe runs the creator's CPU-relay ring (USE_HAIRPIN=0).
# The commit is pinned by full sha and by the sha256 of its codeload archive; the build fails closed if either differs.
# The kit declares nothing machine-readable (prepare-weights.sh downloads the checkpoint's head), so the pins live here
# and in the Model.
# The archive's tree is the image's /opt/pico, so the creator's start.sh runs from it byte for byte (the context carries
# the same file, which the tests run and the build compares with the archive's). Its last step,
# engine/server/service.sh (an SSH supervisor on rank 0 that starts ranks 1-3), is replaced by dsgb10-rank, which
# starts this container's one rank (and, on rank 0, dsfront) with the arguments start.sh composed.
# Bases: rust:1.99.1-bookworm and nvcr.io/nvidia/cuda 13.0.2 devel/runtime (ubuntu24.04), each its linux/arm64 image by
# digest. A build-time sm_121 kernel scan follows (scan-sm121.py). Thin layer on top: the Vonk placement wrapper
# (dsgb10-serve, dsgb10-launch, dsgb10-rank), the start gate, the peer watchdog, the licence texts and the non-root user.
ARG PICO_COMMIT=3448989b4fb78aaf6139077846be719c1f7491a7
ARG PICO_ARCHIVE_SHA256=c3c6c848f7025f3de9765b959e79e028585448fcbb5aa542e3d84322e4517d72

FROM docker.io/library/rust@sha256:e566673f94ee3013baae79d08125b5ca1e66e9be2db8d4e07f2e4f81b5b99807 AS sources
ARG PICO_COMMIT
ARG PICO_ARCHIVE_SHA256
RUN test "$(uname -m)" = aarch64 \
    && curl -fsSL "https://codeload.github.com/bonellisystems/DeepSeek-V4.1-Flash-Pico-4x-DGX-Spark/tar.gz/${PICO_COMMIT}" -o /tmp/pico.tar.gz \
    && echo "${PICO_ARCHIVE_SHA256}  /tmp/pico.tar.gz" | sha256sum -c - \
    && mkdir -p /opt/pico \
    && tar -xzf /tmp/pico.tar.gz -C /opt/pico --strip-components=1 \
    && rm /tmp/pico.tar.gz \
    && test -f /opt/pico/start.sh \
    && test -f /opt/pico/cfmlp_wave12.bin \
    && test -f /opt/pico/ds41f-4xgx10-switchless/tools/stack4/cfmlp_cml.bin \
    && test -f /opt/pico/ds41f-4xgx10-switchless/engine/server/tools/evict_cache.py \
    && test -f /opt/pico/ds41f-4xgx10-switchless/engine/engram/py/make_hashmap_stdlib.py \
    && test -f /opt/pico/ds41f-4xgx10-switchless/frontend/Cargo.lock \
    && test -f /opt/pico/ds41f-4xgx10-switchless/engine/CMakeLists.txt

FROM docker.io/library/rust@sha256:e566673f94ee3013baae79d08125b5ca1e66e9be2db8d4e07f2e4f81b5b99807 AS frontend
COPY --from=sources /opt/pico /opt/pico
WORKDIR /opt/pico/ds41f-4xgx10-switchless/frontend
RUN test "$(rustc --version | cut -d' ' -f2)" = 1.99.1 \
    && cargo fetch --locked \
    && cargo build --release --locked --offline \
    && test -x target/release/dsfront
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
# cmake 3.28 (engine/CMakeLists.txt minimum), libibverbs-dev (the ring links ibverbs), python3 for the scan. The
# CMakeLists defaults the compiler to /usr/local/cuda-13.0/bin/nvcc, as build.sh relies on.
RUN apt-get update \
    && apt-get install --no-install-recommends --yes cmake libibverbs-dev python3 \
    && rm -rf /var/lib/apt/lists/*
COPY --from=sources /opt/pico /opt/pico
WORKDIR /opt/pico/ds41f-4xgx10-switchless
RUN test -x /usr/local/cuda-13.0/bin/nvcc \
    && cmake -S engine -B engine/build \
    && cmake --build engine/build --target dsgb10_rank dsw_convert engram_pack -j"$(nproc)" \
    && test -x engine/build/server/dsgb10_rank \
    && test -x engine/build/weights/dsw_convert \
    && test -x engine/build/engram/engram_pack
# Build-time sm_121 kernel scan (scan-sm121.py; rules in docs/recipe-authoring.md): the engine's and the converter's
# device code must carry an image a GB10 loads (the creator builds sm_121a cubins).
COPY scan-sm121.py /opt/vonk-build/scan-sm121.py
RUN python3 /opt/vonk-build/scan-sm121.py --require engine/build/server/dsgb10_rank --require engine/build/weights/dsw_convert

FROM nvcr.io/nvidia/cuda:13.0.2-runtime-ubuntu24.04@sha256:bbfc230dfd4c3bb2eadacdc22cb7e2ea3453e93bb3ee40e241357eb0bcd5c6a6
ARG PICO_COMMIT
ARG PICO_ARCHIVE_SHA256
LABEL org.opencontainers.image.source="https://github.com/bonellisystems/DeepSeek-V4.1-Flash-Pico-4x-DGX-Spark" \
      org.opencontainers.image.revision="${PICO_COMMIT}" \
      org.opencontainers.image.licenses="MIT" \
      io.vonk.source-archive-sha256="${PICO_ARCHIVE_SHA256}" \
      ai.vonkforge.runtime-interface="v1"
# libibverbs1 + ibverbs-providers: the engine links libibverbs (mlx5 provider for the ConnectX-7 ring); python3 (3.12,
# the version make_hashmap_stdlib.py names) writes the Engram hash map and runs the page-cache eviction, the start gate
# and the peer watchdog; hostname -I lists the addresses dsfront listens on.
RUN apt-get update \
    && apt-get install --no-install-recommends --yes libibverbs1 ibverbs-providers python3 \
    && rm -rf /var/lib/apt/lists/* \
    && command -v hostname > /dev/null \
    && if ! getent group 10001 >/dev/null; then groupadd --gid 10001 vonk; fi \
    && if ! getent passwd 10001 >/dev/null; then useradd --uid 10001 --gid 10001 --home-dir /outputs/cache/home --no-create-home --shell /usr/sbin/nologin vonk; fi
COPY --from=sources /opt/pico /opt/pico
COPY start.sh /opt/vonk-build/start.sh
RUN cmp /opt/vonk-build/start.sh /opt/pico/start.sh
COPY --from=engine --chmod=0755 /opt/pico/ds41f-4xgx10-switchless/engine/build/server/dsgb10_rank /opt/pico/ds41f-4xgx10-switchless/engine/build/server/dsgb10_rank
COPY --from=engine --chmod=0755 /opt/pico/ds41f-4xgx10-switchless/engine/build/weights/dsw_convert /opt/pico/ds41f-4xgx10-switchless/engine/build/weights/dsw_convert
COPY --from=engine --chmod=0755 /opt/pico/ds41f-4xgx10-switchless/engine/build/engram/engram_pack /opt/pico/ds41f-4xgx10-switchless/engine/build/engram/engram_pack
COPY --from=frontend --chmod=0755 /opt/pico/ds41f-4xgx10-switchless/frontend/target/release/dsfront /opt/pico/ds41f-4xgx10-switchless/frontend/target/release/dsfront
COPY --from=frontend /opt/crate-licenses /opt/pico/licenses/crates
# libcuda (CUDA::cuda_driver) comes from the host driver at run time.
RUN ! ldd /opt/pico/ds41f-4xgx10-switchless/engine/build/server/dsgb10_rank \
          /opt/pico/ds41f-4xgx10-switchless/engine/build/weights/dsw_convert \
          /opt/pico/ds41f-4xgx10-switchless/engine/build/engram/engram_pack \
          /opt/pico/ds41f-4xgx10-switchless/frontend/target/release/dsfront | grep "not found" | grep -v -e libcuda.so -e libnvidia
COPY --chmod=0755 dsgb10-rank /opt/pico/ds41f-4xgx10-switchless/engine/server/service.sh
COPY --chmod=0755 dsgb10-serve /opt/vonk/bin/dsgb10-serve
COPY --chmod=0755 dsgb10-launch /opt/vonk/bin/dsgb10-launch
COPY start_gate.py /opt/vonk/bin/start_gate.py
COPY peer_watch.py /opt/vonk/bin/peer_watch.py

ENV PATH=/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
    HF_HUB_OFFLINE=1
WORKDIR /opt/vonk
USER 10001:10001
ENTRYPOINT []

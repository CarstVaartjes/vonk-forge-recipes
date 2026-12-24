# MiaAI-Lab/DeepSeek-V4.1-Flash-1214-4x-DGX-Sparks (MIT): Mia's recipe harness around the dsgb10 engine (blaesus/dsgx10 through
# Picom-code/pico-dgx-ds4), a from-scratch C++/CUDA engine (dsgb10_rank, with its weight converter dsw_convert and Engram
# packer engram_pack) and Rust OpenAI/Anthropic front end (dsfront) for DeepSeek-V4.1-Flash-1214 at TP=4 on four DGX
# Sparks, plus the checkpoint's own ViT/aligner side-encoder (tools/vision/vision_encoder.py) for image input.
#
# The creator publishes no image and no binaries (source and scripts only), so this builds the pinned commit the way the
# creator's start.sh does (ensure_built): the engine with CMake and CUDA 13.0 nvcc (`-gencode arch=compute_121a,code=sm_121a`,
# from ds41f-4xgx10-switchless/engine/CMakeLists.txt; only the three targets the recipe runs), and the front end with cargo from
# its Cargo.lock (`cargo fetch --locked`, then an offline `--locked` release build). The creator's weight-verifying tools
# (dsw_verify, dsw_load) are not built: the recipe leaves out their verify steps (each rank converts its own file locally from the digest-verified checkpoint, so there is no transfer to check).
# The commit is pinned by full sha and by the sha256 of its codeload archive; the build fails closed if either differs.
# The kit declares its checkpoint (scripts/config.sh); the vendored-upstream manifest and the Model follow it.
# The archive's tree is the image's /opt/mia. The creator's start.sh is an SSH fleet supervisor and does not run; the launcher
# (dsgb10-launch) sources the creator's own scripts/common.sh and scripts/config.sh (vendored here, compared with the archive's
# below) and calls load_config and build_service_env, so the engine's and the front end's arguments are the creator's. Its last
# step, engine/server/service.sh (an SSH supervisor on rank 0 that starts ranks 1-3), is replaced by dsgb10-rank, which starts
# this container's one rank (and, on rank 0, the vision encoder and dsfront).
# Bases: rust:1.99.1-bookworm and nvcr.io/nvidia/cuda 13.0.2 devel/runtime (ubuntu24.04), each its linux/arm64 image by
# digest. A build-time sm_121 kernel scan follows (scan-sm121.py). The vision encoder runs on a hash-locked torch stack
# (requirements.lock; the creator pins no versions, so these are the catalog's common ones). Thin layer on top: the Vonk
# placement wrapper (dsgb10-serve, dsgb10-launch, dsgb10-rank), the start gate, the peer watchdog, the licence texts and the
# non-root user.
# Two files of drowzeys/keys-DeepSeekv4.1-1214-unleashed-diablo (MIT, vendored byte for byte, see vendored-upstream.json) serve the one
# recipe that overlays the Keys wo_b tensors on Mia's weights: patch_dsw_wob.py (the creator's patch of a rank's .dsw) and
# crc32c_stdin.cpp, built here with g++ -O2 and without the creator's -march=native (the image is built on a host
# that is not the Spark that runs it, and the source carries its own `target("+crc")`). dsgb10-launch runs them only when
# KEYS_WO_B_SIDECAR is set; every other recipe on this adapter never reaches them.
ARG MIA_COMMIT=42bba0ee57a47bd974f962eb9af20098bd58645b
ARG MIA_ARCHIVE_SHA256=8e4449cb2029823d87cb59338671a77bd5e8c4b3f6cd5cc5c0efebec4cb6580d

FROM docker.io/library/rust@sha256:e566673f94ee3013baae79d08125b5ca1e66e9be2db8d4e07f2e4f81b5b99807 AS sources
ARG MIA_COMMIT
ARG MIA_ARCHIVE_SHA256
RUN test "$(uname -m)" = aarch64 \
    && curl -fsSL "https://codeload.github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-4x-DGX-Sparks/tar.gz/${MIA_COMMIT}" -o /tmp/mia.tar.gz \
    && echo "${MIA_ARCHIVE_SHA256}  /tmp/mia.tar.gz" | sha256sum -c - \
    && mkdir -p /opt/mia \
    && tar -xzf /tmp/mia.tar.gz -C /opt/mia --strip-components=1 \
    && rm /tmp/mia.tar.gz \
    && test -f /opt/mia/scripts/common.sh \
    && test -f /opt/mia/scripts/config.sh \
    && test -f /opt/mia/ds41f-4xgx10-switchless/tools/stack4/cfmlp_cml.bin \
    && test -f /opt/mia/ds41f-4xgx10-switchless/tools/vision/vision_encoder.py \
    && test -f /opt/mia/ds41f-4xgx10-switchless/tools/vision/video_frames.py \
    && test -f /opt/mia/ds41f-4xgx10-switchless/engine/server/tools/evict_cache.py \
    && test -f /opt/mia/ds41f-4xgx10-switchless/engine/engram/py/make_hashmap_stdlib.py \
    && test -f /opt/mia/ds41f-4xgx10-switchless/frontend/Cargo.lock \
    && test -f /opt/mia/ds41f-4xgx10-switchless/engine/CMakeLists.txt

FROM docker.io/library/rust@sha256:e566673f94ee3013baae79d08125b5ca1e66e9be2db8d4e07f2e4f81b5b99807 AS frontend
COPY --from=sources /opt/mia /opt/mia
WORKDIR /opt/mia/ds41f-4xgx10-switchless/frontend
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
# CMakeLists defaults the compiler to /usr/local/cuda-13.0/bin/nvcc, as the creator's build relies on.
RUN apt-get update \
    && apt-get install --no-install-recommends --yes cmake libibverbs-dev python3 \
    && rm -rf /var/lib/apt/lists/*
COPY --from=sources /opt/mia /opt/mia
WORKDIR /opt/mia/ds41f-4xgx10-switchless
RUN test -x /usr/local/cuda-13.0/bin/nvcc \
    && cmake -S engine -B engine/build -DDSGB10_RANKS=4 \
    && cmake --build engine/build --target dsgb10_rank dsw_convert engram_pack -j"$(nproc)" \
    && test -x engine/build/server/dsgb10_rank \
    && test -x engine/build/weights/dsw_convert \
    && test -x engine/build/engram/engram_pack
# Build-time sm_121 kernel scan (scan-sm121.py; rules in docs/recipe-authoring.md): the engine's and the converter's
# device code must carry an image a GB10 loads (the creator builds sm_121a cubins).
COPY scan-sm121.py /opt/vonk-build/scan-sm121.py
RUN python3 /opt/vonk-build/scan-sm121.py --require engine/build/server/dsgb10_rank --require engine/build/weights/dsw_convert
COPY crc32c_stdin.cpp /opt/vonk-build/crc32c_stdin.cpp
RUN test "$(uname -m)" = aarch64 \
    && g++ -O2 -o /opt/vonk-build/crc32c_stdin /opt/vonk-build/crc32c_stdin.cpp \
    && test -x /opt/vonk-build/crc32c_stdin

FROM nvcr.io/nvidia/cuda:13.0.2-runtime-ubuntu24.04@sha256:bbfc230dfd4c3bb2eadacdc22cb7e2ea3453e93bb3ee40e241357eb0bcd5c6a6
ARG MIA_COMMIT
ARG MIA_ARCHIVE_SHA256
LABEL org.opencontainers.image.source="https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-4x-DGX-Sparks" \
      org.opencontainers.image.revision="${MIA_COMMIT}" \
      org.opencontainers.image.licenses="MIT" \
      io.vonk.source-archive-sha256="${MIA_ARCHIVE_SHA256}" \
      ai.vonkforge.runtime-interface="v1"
ENV DEBIAN_FRONTEND=noninteractive \
    PIP_DISABLE_PIP_VERSION_CHECK=1
# libibverbs1 + ibverbs-providers: the engine links libibverbs (mlx5 provider for the ConnectX-7 ring); python3 (3.12,
# the version make_hashmap_stdlib.py names) writes the Engram hash map, runs the page-cache eviction, the start gate, the
# peer watchdog and the vision encoder (python3-pip installs its locked stack; torch's Triton needs build-essential and python3-dev); iproute2 (`ip`) lists the addresses the
# creator's LISTEN_ADDRS=auto binds (common.sh also needs awk and sed, which the base image has).
RUN apt-get update \
    && apt-get install --no-install-recommends --yes libibverbs1 ibverbs-providers python3 python3-pip python3-dev build-essential iproute2 \
    && rm -rf /var/lib/apt/lists/* \
    && command -v ip > /dev/null && command -v awk > /dev/null && command -v sed > /dev/null \
    && if ! getent group 10001 >/dev/null; then groupadd --gid 10001 vonk; fi \
    && if ! getent passwd 10001 >/dev/null; then useradd --uid 10001 --gid 10001 --home-dir /outputs/cache/home --no-create-home --shell /usr/sbin/nologin vonk; fi
# The vision encoder's stack (torch with CUDA 13, Pillow, safetensors, numpy and PyAV for video frames), installed from the hash lock.
COPY requirements.lock /tmp/requirements.lock
RUN python3 -m pip install --break-system-packages --no-cache-dir --require-hashes \
        --extra-index-url https://download.pytorch.org/whl/cu130 --requirement /tmp/requirements.lock \
    && rm /tmp/requirements.lock \
    && python3 -c 'import av, numpy, PIL, safetensors, torch'
COPY --from=sources /opt/mia /opt/mia
COPY scripts/common.sh /opt/vonk-build/scripts/common.sh
COPY scripts/config.sh /opt/vonk-build/scripts/config.sh
RUN cmp /opt/vonk-build/scripts/common.sh /opt/mia/scripts/common.sh \
    && cmp /opt/vonk-build/scripts/config.sh /opt/mia/scripts/config.sh
COPY --from=engine --chmod=0755 /opt/mia/ds41f-4xgx10-switchless/engine/build/server/dsgb10_rank /opt/mia/ds41f-4xgx10-switchless/engine/build/server/dsgb10_rank
COPY --from=engine --chmod=0755 /opt/mia/ds41f-4xgx10-switchless/engine/build/weights/dsw_convert /opt/mia/ds41f-4xgx10-switchless/engine/build/weights/dsw_convert
COPY --from=engine --chmod=0755 /opt/mia/ds41f-4xgx10-switchless/engine/build/engram/engram_pack /opt/mia/ds41f-4xgx10-switchless/engine/build/engram/engram_pack
COPY --from=frontend --chmod=0755 /opt/mia/ds41f-4xgx10-switchless/frontend/target/release/dsfront /opt/mia/ds41f-4xgx10-switchless/frontend/target/release/dsfront
COPY --from=engine --chmod=0755 /opt/vonk-build/crc32c_stdin /opt/vonk/bin/crc32c_stdin
COPY --from=frontend /opt/crate-licenses /opt/mia/licenses/crates
# libcuda (CUDA::cuda_driver) comes from the host driver at run time.
RUN ! ldd /opt/mia/ds41f-4xgx10-switchless/engine/build/server/dsgb10_rank \
          /opt/mia/ds41f-4xgx10-switchless/engine/build/weights/dsw_convert \
          /opt/mia/ds41f-4xgx10-switchless/engine/build/engram/engram_pack \
          /opt/mia/ds41f-4xgx10-switchless/frontend/target/release/dsfront \
          /opt/vonk/bin/crc32c_stdin | grep "not found" | grep -v -e libcuda.so -e libnvidia
COPY --chmod=0755 dsgb10-rank /opt/mia/ds41f-4xgx10-switchless/engine/server/service.sh
COPY --chmod=0755 dsgb10-serve /opt/vonk/bin/dsgb10-serve
COPY --chmod=0755 dsgb10-launch /opt/vonk/bin/dsgb10-launch
COPY --chmod=0755 patch_dsw_wob.py /opt/vonk/bin/patch_dsw_wob.py
COPY start_gate.py /opt/vonk/bin/start_gate.py
COPY peer_watch.py /opt/vonk/bin/peer_watch.py

ENV PATH=/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
    HF_HUB_OFFLINE=1
WORKDIR /opt/vonk
USER 10001:10001
ENTRYPOINT []

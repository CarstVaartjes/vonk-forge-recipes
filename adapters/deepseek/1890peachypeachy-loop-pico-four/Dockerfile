# 1890peachypeachy/DeepSeek-V4.1-Flash-Loop-Pico-4x-DGX-Spark (MIT): bonellisystems' Pico v2 `spark-max` (Wave 5) engine for
# DeepSeek-V4.1-Flash-1017 at TP=4 on four DGX Sparks, with a native port of Jason Titus's R5-A@300 recurrent-depth loop, a
# sampler fix and a RoCE traffic class for a switched fabric.
#
# Built as our bonellisystems recipe's image is (adapters/deepseek/bonellisystems-pico-four/Dockerfile, which explains the
# engine and front-end stages): the repository publishes source only, its supervisor (engine/server/service.sh), weight
# converter, Engram packer and launcher arguments are the ones that adapter's Vonk scripts serve, so both share them. The
# ConnectX-7 TX tagger is not built: the creator runs this setup on a switched fabric without the hairpin (USE_HAIRPIN=0).
# The `loop` stage does what tools/download_loop_adapter.sh does: it fetches the R5-A@300 adapter release of
# jasontitus/dsv41-loop-eval (MIT; the script takes the latest release, here pinned by tag and sha256) and packs it with the
# repository's tools/pack_loop_adapter.py. The packed file must have the size and MD5 the creator's README states.
ARG PICO_COMMIT=08879d87259c447246901b6b705161faae08bafe
ARG PICO_ARCHIVE_SHA256=b05095206d952831dc1d57f704d9450df2aeeda2687ae8e4b800268ad00c3403
ARG LOOP_ADAPTER_SHA256=fee1fed0988a1420580e1843502cda97c3aafb900ecdf8b112c63f6b73c0c40c

FROM docker.io/library/rust@sha256:e566673f94ee3013baae79d08125b5ca1e66e9be2db8d4e07f2e4f81b5b99807 AS sources
ARG PICO_COMMIT
ARG PICO_ARCHIVE_SHA256
RUN test "$(uname -m)" = aarch64 \
    && curl -fsSL "https://codeload.github.com/1890peachypeachy/DeepSeek-V4.1-Flash-Loop-Pico-4x-DGX-Spark/tar.gz/${PICO_COMMIT}" -o /tmp/pico.tar.gz \
    && echo "${PICO_ARCHIVE_SHA256}  /tmp/pico.tar.gz" | sha256sum -c - \
    && mkdir -p /opt/pico \
    && tar -xzf /tmp/pico.tar.gz -C /opt/pico --strip-components=1 \
    && rm /tmp/pico.tar.gz \
    && test -f /opt/pico/start.sh \
    && test -f /opt/pico/tools/pack_loop_adapter.py \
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

FROM nvcr.io/nvidia/cuda:13.0.2-runtime-ubuntu24.04@sha256:bbfc230dfd4c3bb2eadacdc22cb7e2ea3453e93bb3ee40e241357eb0bcd5c6a6 AS loop
ARG LOOP_ADAPTER_SHA256
RUN apt-get update \
    && apt-get install --no-install-recommends --yes ca-certificates curl python3 python3-pip \
    && rm -rf /var/lib/apt/lists/*
COPY requirements.lock /tmp/requirements.lock
RUN python3 -m pip install --break-system-packages --no-cache-dir --require-hashes \
        --extra-index-url https://download.pytorch.org/whl/cpu --requirement /tmp/requirements.lock
COPY --from=sources /opt/pico/tools/pack_loop_adapter.py /opt/loop/pack_loop_adapter.py
RUN curl -fsSL --retry 5 https://github.com/jasontitus/dsv41-loop-eval/releases/download/v0.2.0-r5a300/dsv41-loop-adapter-r5a-000300.tar.gz -o /tmp/loop.tar.gz \
    && echo "${LOOP_ADAPTER_SHA256}  /tmp/loop.tar.gz" | sha256sum -c - \
    && tar -xzf /tmp/loop.tar.gz -C /opt/loop --no-same-owner \
    && rm /tmp/loop.tar.gz \
    && python3 /opt/loop/pack_loop_adapter.py --adapter /opt/loop/adapters/r5a-000300 --out /opt/loop/r5a_loop.bin \
    && test "$(stat -c %s /opt/loop/r5a_loop.bin)" = 141623344 \
    && echo "e3a457e6132d3494288a55d7bda827a3  /opt/loop/r5a_loop.bin" | md5sum -c -

FROM nvcr.io/nvidia/cuda:13.0.2-runtime-ubuntu24.04@sha256:bbfc230dfd4c3bb2eadacdc22cb7e2ea3453e93bb3ee40e241357eb0bcd5c6a6
ARG PICO_COMMIT
ARG PICO_ARCHIVE_SHA256
LABEL org.opencontainers.image.source="https://github.com/1890peachypeachy/DeepSeek-V4.1-Flash-Loop-Pico-4x-DGX-Spark" \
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
COPY --from=loop --chmod=0644 /opt/loop/r5a_loop.bin /opt/pico/r5a_loop.bin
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

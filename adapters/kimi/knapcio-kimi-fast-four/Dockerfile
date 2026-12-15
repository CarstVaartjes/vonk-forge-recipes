# knapcio/kimi-fast-tp4 (MIT): the four-node port of knapcio's kimi-fast, a from-scratch C++17 / CUDA (sm_121a) /
# libibverbs engine (libkimi_fast.so, with its pack_v6 shard packer kimi_pack_v6) and Rust OpenAI front end
# (kimi-serve) for Kimi-K3.1-Pro with firecrab-io's k1p5-tuned DSpark drafter at TP4 on four DGX Sparks over dual-rail
# ConnectX-7 RoCE. It keeps hot experts in RAM and streams the cold ones from the local NVMe pack.
#
# The creator publishes no image and no binaries (source only), so this builds the pinned commit the way docs/running.md
# section 3 does: `make` for build/libkimi_fast.so with its TP4 flag set (KIMI_PREFILL_V7=0 and the EXTRA_CXXFLAGS list,
# copied from the file; -gencode arch=compute_121a,code=sm_121a), `make build/kimi_pack_v6` for the packer, and
# `cargo build --release --locked` in front/ (it builds image input by default: libpng-dev from the rust base, libcublas
# from the devel image; here `cargo fetch --locked`, then an offline `--locked` release build). The toolkit is CUDA
# 13.0.2, whose nvcc is 13.0.88 (NVIDIA's redistrib_13.0.2.json): the creator's reference environment is CUDA 13.0.88
# and its CHANGELOG (v1.0.0) names the CUDA 13.0.88 ptxas sm_121a bug it works around; the build checks that nvcc
# version. Rust is 1.100.0, the toolchain the creator built with (its floor is 1.88), and the build checks that rustc
# version. The driver library is linked against the toolkit's stub (the devel image's LIBRARY_PATH) and comes from the
# host at run time. The commit (tag v1.0.0) is pinned by full sha and by the sha256 of its codeload archive; the build
# fails closed if either differs. The repository names no weights revision beyond docs/running.md section 2, whose two
# pins are the catalogued Models; the pins live here and in the recipe.
# Bases: rust:1.100.0-bookworm and nvcr.io/nvidia/cuda 13.0.2 devel/runtime (ubuntu24.04), each its linux/arm64 image by
# digest. A build-time sm_121 kernel scan follows (scan-sm121.py). Thin layer on top: the Vonk placement wrapper
# (kimi-fast-serve, kimi-fast-launch), the start gate, the peer watchdog, the creator's universal hot-set and its
# boot-meta script, the licence texts and the non-root user.
ARG KIMI_FAST_COMMIT=5f1e6246c0a3b55a843ed1f4e1a1d9af0358480e
ARG KIMI_FAST_ARCHIVE_SHA256=6912491ee937d8b0af9ca05d63436d9041ebfe3c700c52d2750e4d6cf86808ce

FROM docker.io/library/rust@sha256:b820ae3ce24753f523e6f50391196a3ef2474b4bc067f1ff80080a4b000c6961 AS sources
ARG KIMI_FAST_COMMIT
ARG KIMI_FAST_ARCHIVE_SHA256
RUN test "$(uname -m)" = aarch64 \
    && curl -fsSL "https://codeload.github.com/knapcio/kimi-fast-tp4/tar.gz/${KIMI_FAST_COMMIT}" -o /tmp/kimi-fast.tar.gz \
    && echo "${KIMI_FAST_ARCHIVE_SHA256}  /tmp/kimi-fast.tar.gz" | sha256sum -c - \
    && mkdir -p /opt/kimi-fast-src \
    && tar -xzf /tmp/kimi-fast.tar.gz -C /opt/kimi-fast-src --strip-components=1 \
    && rm /tmp/kimi-fast.tar.gz \
    && test -f /opt/kimi-fast-src/Makefile \
    && test -f /opt/kimi-fast-src/pack_v6/Makefile \
    && test -f /opt/kimi-fast-src/front/Cargo.lock \
    && test -f /opt/kimi-fast-src/hotsets/tp4_hotset_universal.bin \
    && test -f /opt/kimi-fast-src/scripts/build_tp4_boot_meta.py

FROM docker.io/library/rust@sha256:b820ae3ce24753f523e6f50391196a3ef2474b4bc067f1ff80080a4b000c6961 AS frontend
COPY --from=sources /opt/kimi-fast-src /opt/kimi-fast-src
WORKDIR /opt/kimi-fast-src/front
RUN test "$(rustc --version | cut -d' ' -f2)" = 1.100.0 \
    && libpng-config --version \
    && cargo fetch --locked \
    && cargo build --release --locked --offline \
    && test -x target/release/kimi-serve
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
# make and g++ (the Makefiles), libibverbs-dev (comm_v5 links ibverbs), python3 for the scan.
RUN apt-get update \
    && apt-get install --no-install-recommends --yes make g++ libibverbs-dev python3 \
    && rm -rf /var/lib/apt/lists/*
COPY --from=sources /opt/kimi-fast-src /opt/kimi-fast-src
WORKDIR /opt/kimi-fast-src
# docs/running.md section 3, "Engine, HF packer and server": the engine with exactly the creator's TP4 flag set, then the
# packer.
RUN /usr/local/cuda/bin/nvcc --version | grep -q 'V13\.0\.88' \
    && make -j"$(nproc)" KIMI_PREFILL_V7=0 \
  EXTRA_CXXFLAGS="-DKIMI_TP4=1 -DKIMI_VISION=0 -DKIMI_WEIGHTLESS=0 \
  -DKIMI_MOE_DOWN_PIPELINED=0 -DKIMI_MOE_DOWN_Q1417=0 \
  -DKIMI_TURBO_MLA_TC=1 -DKIMI_TURBO_FC1_BTAB=0 \
  -DKIMI_TURBO_PREFILL_DYNK=0 -DKIMI_TURBO_PREFILL_FP8=0 \
  -DKIMI_TURBO_KDA_FP16=0 -DKIMI_AST_GLINT=0 -DKIMI_AST_DEC_SLAB=0 \
  -DKIMI_B18_SLAB=0 -DKIMI_B18_PREFILL=0 -DKIMI_PREFILL_SUPERCHUNK=0 \
  -DKIMI_L2_PF_WIDE=1 -DKIMI_MLA_RANK_PARTIAL_LSE=1 \
  -DKIMI_AST_TIDE=1 -DKIMI_AST_JET=1 -DKIMI_AST_WEFT=1 \
  -DKIMI_TURBO_PROFILE=2 -DKIMI_TURBO_CMS_WIDE=1 \
  -DKIMI_TURBO_DSA_TC=1 -DKIMI_TURBO_BATCH_EDV=1 \
  -DKIMI_TURBO_DECODE_DYNK=1 -DKIMI_TURBO_EDV_SPECIAL_GUARD=1 \
  -DKIMI_MLA_SMEM_PITCH17=1 -DKIMI_MLA_KEY_TILES=1 \
  -DKIMI_DSA_KEY_REGS=1 -DKIMI_DSA_SCORE_TREE=1 \
  -DKIMI_KDA_DECODE_OPT=1 -DKIMI_C1_RESIDUAL_FUSED=1 \
  -DKIMI_C1_SHORT_UNFUSED=1 -DKIMI_STATIC_ROW_FUSE=1 \
  -DKIMI_WIDE_DECODE_FAST=1 -DKIMI_ROOT_MARKOV=1 \
  -DKIMI_AST_SIFT=1 -DKIMI_AST_ALIAS_CAP=2048 \
  -DKIMI_B18_POLICY=3 -DKIMI_B18_C4=1 \
  -DKIMI_DSPARK_CTX_WITH_TIP=1 -DKIMI_HORIZON_CONF_FLOOR=1 \
  -DKIMI_BATCH_DRAFT_TRIM=1 -DKIMI_LONE_DECODER_FAST_PATH=1 \
  -DKIMI_BATCH_SAM_SKELETON_FLOOR=1" \
  build/libkimi_fast.so \
    && make -j"$(nproc)" build/kimi_pack_v6 \
    && test -f build/libkimi_fast.so \
    && test -x build/kimi_pack_v6
# Build-time sm_121 kernel scan (scan-sm121.py; rules in docs/recipe-authoring.md): the engine's device code must carry
# an image a GB10 loads (the creator builds sm_121a cubins).
COPY scan-sm121.py /opt/vonk-build/scan-sm121.py
RUN python3 /opt/vonk-build/scan-sm121.py --require build/libkimi_fast.so

FROM nvcr.io/nvidia/cuda:13.0.2-runtime-ubuntu24.04@sha256:bbfc230dfd4c3bb2eadacdc22cb7e2ea3453e93bb3ee40e241357eb0bcd5c6a6
ARG KIMI_FAST_COMMIT
ARG KIMI_FAST_ARCHIVE_SHA256
LABEL org.opencontainers.image.source="https://github.com/knapcio/kimi-fast-tp4" \
      org.opencontainers.image.revision="${KIMI_FAST_COMMIT}" \
      org.opencontainers.image.licenses="MIT" \
      io.vonk.source-archive-sha256="${KIMI_FAST_ARCHIVE_SHA256}" \
      ai.vonkforge.runtime-interface="v1"
# libibverbs1 + ibverbs-providers: the engine links libibverbs (mlx5 provider for the ConnectX-7 rails); libgomp1: the
# engine links libgomp; libpng16-16t64: kimi-serve links libpng for image input (on by default in its build);
# python3 runs the start gate and the peer watchdog.
RUN apt-get update \
    && apt-get install --no-install-recommends --yes libibverbs1 ibverbs-providers libgomp1 libpng16-16t64 python3 \
    && rm -rf /var/lib/apt/lists/* \
    && if ! getent group 10001 >/dev/null; then groupadd --gid 10001 vonk; fi \
    && if ! getent passwd 10001 >/dev/null; then useradd --uid 10001 --gid 10001 --home-dir /outputs/cache/home --no-create-home --shell /usr/sbin/nologin vonk; fi
COPY --from=engine --chmod=0755 /opt/kimi-fast-src/build/libkimi_fast.so /opt/kimi-fast/libkimi_fast.so
COPY --from=engine --chmod=0755 /opt/kimi-fast-src/build/kimi_pack_v6 /opt/kimi-fast/kimi_pack_v6
COPY --from=frontend --chmod=0755 /opt/kimi-fast-src/front/target/release/kimi-serve /opt/kimi-fast/kimi-serve
COPY --from=sources --chmod=0644 /opt/kimi-fast-src/hotsets/tp4_hotset_universal.bin /opt/kimi-fast/tp4_hotset_universal.bin
COPY --from=sources --chmod=0644 /opt/kimi-fast-src/scripts/build_tp4_boot_meta.py /opt/kimi-fast/build_tp4_boot_meta.py
COPY --from=sources /opt/kimi-fast-src/LICENSE /opt/kimi-fast-src/NOTICE /opt/kimi-fast-src/CREDITS.md /opt/kimi-fast/
COPY --from=frontend /opt/crate-licenses /opt/kimi-fast/licenses/crates
# libcuda (the driver) comes from the host at run time.
RUN ! ldd /opt/kimi-fast/libkimi_fast.so /opt/kimi-fast/kimi_pack_v6 /opt/kimi-fast/kimi-serve \
      | grep "not found" | grep -v -e libcuda.so -e libnvidia
COPY --chmod=0755 kimi-fast-serve /opt/vonk/bin/kimi-fast-serve
COPY --chmod=0755 kimi-fast-launch /opt/vonk/bin/kimi-fast-launch
COPY start_gate.py /opt/vonk/bin/start_gate.py
COPY peer_watch.py /opt/vonk/bin/peer_watch.py

ENV PATH=/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
WORKDIR /opt/vonk
USER 10001:10001
ENTRYPOINT []

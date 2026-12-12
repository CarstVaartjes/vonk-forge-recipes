# knapcio/kimi-fast (MIT): a from-scratch C++17 / CUDA (sm_121a) / libibverbs engine (libkimi_fast.so, with its pack_v6
# shard packer kimi_pack_v6) and Rust OpenAI front end (kimi-serve) for Kimi-K3.1-Pro with firecrab-io's k1p5-tuned DSpark drafter at
# TP6 on six DGX Sparks over dual-rail ConnectX-7 RoCE.
#
# The creator publishes no image and no binaries (source only), so this builds the pinned commit the way docs/running.md
# does: `make` for build/libkimi_fast.so (the root Makefile, -gencode arch=compute_121a,code=sm_121a; only that target,
# not the other binaries of `all`), `make -C pack_v6 kimi_pack_v6` for the packer, and `cargo build --release
# --locked` in front/ (v1.6.0 builds image input by default: libpng-dev from the rust base, libcublas from the devel
# image; here `cargo fetch --locked`, then an offline `--locked` release build). The toolkit is CUDA 13.0.2,
# whose nvcc is 13.0.88 (NVIDIA's redistrib_13.0.2.json): the CHANGELOG (v1.0.0) names the CUDA 13.0.88 ptxas sm_121a bug
# the creator works around, and the build checks that nvcc version. Rust is 1.100.0, the toolchain docs/running.md
# installs and lists in its reference environment, and the build checks that rustc version. The driver library is linked
# against the toolkit's stub (the devel image's LIBRARY_PATH) and comes from the host at run time.
# The commit is pinned by full sha and by the sha256 of its codeload archive; the build fails closed if either differs.
# The repository names no weights revision (its README downloads each repository's head), so the Models are the
# catalogued ones; the pins live here and in the recipe.
# Bases: rust:1.100.0-bookworm and nvcr.io/nvidia/cuda 13.0.2 devel/runtime (ubuntu24.04), each its linux/arm64 image by
# digest. A build-time sm_121 kernel scan follows (scan-sm121.py). Thin layer on top: the Vonk placement wrapper
# (kimi-fast-serve, kimi-fast-launch), the start gate, the peer watchdog, the licence texts and the non-root user.
ARG KIMI_FAST_COMMIT=8f5cb8cf8b26e98b0df4ee234604d93faed43cf5
ARG KIMI_FAST_ARCHIVE_SHA256=b0bea704b621e368100e68e8a082e1c18a247a305a3cf26029a50e23be6eb8b6

FROM docker.io/library/rust@sha256:b820ae3ce24753f523e6f50391196a3ef2474b4bc067f1ff80080a4b000c6961 AS sources
ARG KIMI_FAST_COMMIT
ARG KIMI_FAST_ARCHIVE_SHA256
RUN test "$(uname -m)" = aarch64 \
    && curl -fsSL "https://codeload.github.com/knapcio/kimi-fast/tar.gz/${KIMI_FAST_COMMIT}" -o /tmp/kimi-fast.tar.gz \
    && echo "${KIMI_FAST_ARCHIVE_SHA256}  /tmp/kimi-fast.tar.gz" | sha256sum -c - \
    && mkdir -p /opt/kimi-fast-src \
    && tar -xzf /tmp/kimi-fast.tar.gz -C /opt/kimi-fast-src --strip-components=1 \
    && rm /tmp/kimi-fast.tar.gz \
    && test -f /opt/kimi-fast-src/Makefile \
    && test -f /opt/kimi-fast-src/pack_v6/Makefile \
    && test -f /opt/kimi-fast-src/front/Cargo.lock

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
RUN /usr/local/cuda/bin/nvcc --version | grep -q 'V13\.0\.88' \
    && make -j"$(nproc)" build/libkimi_fast.so \
    && make -C pack_v6 -j"$(nproc)" kimi_pack_v6 \
    && test -f build/libkimi_fast.so \
    && test -x pack_v6/kimi_pack_v6
# Build-time sm_121 kernel scan (scan-sm121.py; rules in docs/recipe-authoring.md): the engine's device code must carry
# an image a GB10 loads (the creator builds sm_121a cubins).
COPY scan-sm121.py /opt/vonk-build/scan-sm121.py
RUN python3 /opt/vonk-build/scan-sm121.py --require build/libkimi_fast.so

FROM nvcr.io/nvidia/cuda:13.0.2-runtime-ubuntu24.04@sha256:bbfc230dfd4c3bb2eadacdc22cb7e2ea3453e93bb3ee40e241357eb0bcd5c6a6
ARG KIMI_FAST_COMMIT
ARG KIMI_FAST_ARCHIVE_SHA256
LABEL org.opencontainers.image.source="https://github.com/knapcio/kimi-fast" \
      org.opencontainers.image.revision="${KIMI_FAST_COMMIT}" \
      org.opencontainers.image.licenses="MIT" \
      io.vonk.source-archive-sha256="${KIMI_FAST_ARCHIVE_SHA256}" \
      ai.vonkforge.runtime-interface="v1"
# libibverbs1 + ibverbs-providers: the engine links libibverbs (mlx5 provider for the ConnectX-7 rails); libgomp1: the
# engine links libgomp; libpng16-16t64: kimi-serve decodes PNG image input
# (v1.6.0, default on); python3 runs the start gate and the peer watchdog.
RUN apt-get update \
    && apt-get install --no-install-recommends --yes libibverbs1 ibverbs-providers libgomp1 libpng16-16t64 python3 \
    && rm -rf /var/lib/apt/lists/* \
    && if ! getent group 10001 >/dev/null; then groupadd --gid 10001 vonk; fi \
    && if ! getent passwd 10001 >/dev/null; then useradd --uid 10001 --gid 10001 --home-dir /outputs/cache/home --no-create-home --shell /usr/sbin/nologin vonk; fi
COPY --from=engine --chmod=0755 /opt/kimi-fast-src/build/libkimi_fast.so /opt/kimi-fast/libkimi_fast.so
COPY --from=engine --chmod=0755 /opt/kimi-fast-src/pack_v6/kimi_pack_v6 /opt/kimi-fast/kimi_pack_v6
COPY --from=frontend --chmod=0755 /opt/kimi-fast-src/front/target/release/kimi-serve /opt/kimi-fast/kimi-serve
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

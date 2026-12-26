# knapcio/ds41-fast (MIT): knapcio's own engine for DeepSeek-V4.1-Flash-1214 on one, two or four DGX Sparks (one image,
# the launcher reads the Spark count): a from-scratch C++17 / CUDA (sm_121a) / libibverbs library (libds41_fast.so) behind a zero-crate Rust front end (ds41-serve) that
# speaks the OpenAI and Anthropic APIs, with the engine's own RoCE verbs mesh between the Sparks. On one and two Sparks the
# engine keeps the most used experts in RAM and reads the others from the SSD with io_uring.
# It is not a fork of christopherowen's spark-ds41f.
#
# The creator publishes no image and no binaries (source only), so this builds the pinned commit the way docs/running.md
# section 1 does: `make -B lib-cuda` for build/libds41_fast.so (the Makefile's own nvcc flags, -gencode
# arch=compute_121a,code=sm_121a) and `cargo build --locked --release --manifest-path front/Cargo.toml` (the front end has no
# crates, so it needs no network). The toolkit is CUDA 13.0.2, whose nvcc is 13.0.88 (NVIDIA's redistrib_13.0.2.json): the
# creator's verified stack is CUDA 13.0.88 and rustc 1.100.0, and the build checks both versions. The driver library comes
# from the host at run time (the engine dlopens libcuda.so.1). The commit (tag v0.19.0) is pinned by full sha and by the
# sha256 of its codeload archive; the build fails closed if either differs. The creator's packers (pack/ and
# tools/golden_teacher_1214.py, which the Engram hash exporter imports) run at the first start of each rank, in a venv from a
# hash lock (requirements.lock: numpy, torch (CPU), safetensors and tokenizers, the packages docs/running.md installs).
# Bases: rust:1.100.0-bookworm and nvcr.io/nvidia/cuda 13.0.2 devel/runtime (ubuntu24.04), each its linux/arm64 image by
# digest. A build-time sm_121 kernel scan follows (scan-sm121.py). Thin layer on top: the Vonk placement wrapper
# (ds41-fast-serve, ds41-fast-launch), the start gate, the peer watchdog, the licence text and the non-root user.
ARG DS41_FAST_COMMIT=471610fe77aff7ff2f3ef688c1e1d73629370e08
ARG DS41_FAST_ARCHIVE_SHA256=926482a6317d71d212e501cc6090b71434f5f4662ab3130287595ae68bef565f

FROM docker.io/library/rust@sha256:b820ae3ce24753f523e6f50391196a3ef2474b4bc067f1ff80080a4b000c6961 AS sources
ARG DS41_FAST_COMMIT
ARG DS41_FAST_ARCHIVE_SHA256
RUN test "$(uname -m)" = aarch64 \
    && curl -fsSL "https://codeload.github.com/knapcio/ds41-fast/tar.gz/${DS41_FAST_COMMIT}" -o /tmp/ds41-fast.tar.gz \
    && echo "${DS41_FAST_ARCHIVE_SHA256}  /tmp/ds41-fast.tar.gz" | sha256sum -c - \
    && mkdir -p /opt/ds41-fast-src \
    && tar -xzf /tmp/ds41-fast.tar.gz -C /opt/ds41-fast-src --strip-components=1 \
    && rm /tmp/ds41-fast.tar.gz \
    && test -f /opt/ds41-fast-src/Makefile \
    && test -f /opt/ds41-fast-src/front/Cargo.lock \
    && test -f /opt/ds41-fast-src/pack/pack_model_1214.py \
    && test -f /opt/ds41-fast-src/pack/export_aux_tables_1214.py \
    && test -f /opt/ds41-fast-src/pack/export_engram_hash_1214.py \
    && test -f /opt/ds41-fast-src/pack/ds41_pack.py \
    && test -f /opt/ds41-fast-src/tools/golden_teacher_1214.py

# The front end's build.rs compiles its image decoder (front/img/decode.c) with the image's gcc (`cc`) and `ar`.
FROM docker.io/library/rust@sha256:b820ae3ce24753f523e6f50391196a3ef2474b4bc067f1ff80080a4b000c6961 AS frontend
COPY --from=sources /opt/ds41-fast-src /opt/ds41-fast-src
WORKDIR /opt/ds41-fast-src
RUN test "$(rustc --version | cut -d' ' -f2)" = 1.100.0 \
    && cargo build --locked --release --manifest-path front/Cargo.toml \
    && test -x front/target/release/ds41-serve

FROM nvcr.io/nvidia/cuda:13.0.2-devel-ubuntu24.04@sha256:5dc1bca23d05bd37b011be68ec470c03b403a5da07ec3a86e41af9470e9d0cc6 AS engine
# make and g++ (nvcc's host compiler), libibverbs-dev (the engine links ibverbs), python3 for the scan.
RUN apt-get update \
    && apt-get install --no-install-recommends --yes make g++ libibverbs-dev python3 \
    && rm -rf /var/lib/apt/lists/*
COPY --from=sources /opt/ds41-fast-src /opt/ds41-fast-src
WORKDIR /opt/ds41-fast-src
# docs/running.md section 1: `make -B lib-cuda`.
RUN /usr/local/cuda/bin/nvcc --version | grep -q 'V13\.0\.88' \
    && make -B -j"$(nproc)" lib-cuda \
    && test -f build/libds41_fast.so
# Build-time sm_121 kernel scan (scan-sm121.py; rules in docs/recipe-authoring.md): the engine's device code must carry
# an image a GB10 loads (the creator builds sm_121a cubins).
COPY scan-sm121.py /opt/vonk-build/scan-sm121.py
RUN python3 /opt/vonk-build/scan-sm121.py --require build/libds41_fast.so

FROM nvcr.io/nvidia/cuda:13.0.2-runtime-ubuntu24.04@sha256:bbfc230dfd4c3bb2eadacdc22cb7e2ea3453e93bb3ee40e241357eb0bcd5c6a6
ARG DS41_FAST_COMMIT
ARG DS41_FAST_ARCHIVE_SHA256
LABEL org.opencontainers.image.source="https://github.com/knapcio/ds41-fast" \
      org.opencontainers.image.revision="${DS41_FAST_COMMIT}" \
      org.opencontainers.image.licenses="MIT" \
      io.vonk.source-archive-sha256="${DS41_FAST_ARCHIVE_SHA256}" \
      ai.vonkforge.runtime-interface="v1"
# libibverbs1 + ibverbs-providers: the engine links libibverbs (mlx5 provider for the ConnectX-7 rails); python3 and
# python3-venv: the packers' venv, the start gate and the peer watchdog; build-essential and python3-dev: the host
# toolchain every Python CUDA runtime image that installs torch keeps (tests/recipes/test_job_runtime_toolchain.py).
RUN apt-get update \
    && apt-get install --no-install-recommends --yes libibverbs1 ibverbs-providers python3 python3-venv build-essential python3-dev \
    && rm -rf /var/lib/apt/lists/* \
    && if ! getent group 10001 >/dev/null; then groupadd --gid 10001 vonk; fi \
    && if ! getent passwd 10001 >/dev/null; then useradd --uid 10001 --gid 10001 --home-dir /outputs/cache/home --no-create-home --shell /usr/sbin/nologin vonk; fi
# The packers' venv, from the hash lock.
COPY requirements.lock /tmp/requirements.lock
RUN python3 -m venv /opt/ds41-fast/venv \
    && /opt/ds41-fast/venv/bin/pip install --no-cache-dir --require-hashes \
        --extra-index-url https://download.pytorch.org/whl/cpu --requirement /tmp/requirements.lock \
    && rm /tmp/requirements.lock \
    && /opt/ds41-fast/venv/bin/python -c 'import numpy, safetensors, tokenizers, torch'
COPY --from=engine --chmod=0755 /opt/ds41-fast-src/build/libds41_fast.so /opt/ds41-fast/libds41_fast.so
COPY --from=frontend --chmod=0755 /opt/ds41-fast-src/front/target/release/ds41-serve /opt/ds41-fast/ds41-serve
# The packers keep the creator's layout (export_engram_hash_1214.py finds tools/ next to pack/).
COPY --from=sources --chmod=0644 /opt/ds41-fast-src/pack/ds41_pack.py /opt/ds41-fast-src/pack/pack_model_1214.py \
    /opt/ds41-fast-src/pack/export_aux_tables_1214.py /opt/ds41-fast-src/pack/export_engram_hash_1214.py /opt/ds41-fast/pack/
COPY --from=sources --chmod=0644 /opt/ds41-fast-src/tools/golden_teacher_1214.py /opt/ds41-fast/tools/golden_teacher_1214.py
COPY --from=sources /opt/ds41-fast-src/LICENSE /opt/ds41-fast-src/CREDITS.md /opt/ds41-fast/
# libcuda (the driver) comes from the host at run time.
RUN ! ldd /opt/ds41-fast/libds41_fast.so /opt/ds41-fast/ds41-serve \
      | grep "not found" | grep -v -e libcuda.so -e libnvidia
COPY --chmod=0755 ds41-fast-serve /opt/vonk/bin/ds41-fast-serve
COPY --chmod=0755 ds41-fast-launch /opt/vonk/bin/ds41-fast-launch
COPY start_gate.py /opt/vonk/bin/start_gate.py
COPY peer_watch.py /opt/vonk/bin/peer_watch.py

ENV PATH=/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
    PYTHONDONTWRITEBYTECODE=1
WORKDIR /opt/vonk
USER 10001:10001
ENTRYPOINT []

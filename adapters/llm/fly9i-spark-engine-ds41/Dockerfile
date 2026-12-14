# fly9i/spark-engine (MIT): a from-scratch Rust inference engine for DGX Spark (GB10) with its own CUDA kernels, RDMA
# collectives and Python OpenAI front ends, serving DeepSeek-V4.1-Flash-1214 (TP2/TP3) in this adapter; the
# sibling adapter serves GLM-5.3-Flash, Qwen3.8-Flash-Next and Qwen4-35B-A3B from the same binary.
#
# The creator publishes a prebuilt release archive (bin/spark-engine, lib/libexllamav3_ext.so, the serve scripts, the
# profiles, the assets and the deployment scripts; scripts/package.sh), built by its GitHub workflow for aarch64,
# CUDA 13.0 and sm_121. This installs that archive of v0.3.29 at /opt/spark-engine, pinned by the
# SHA-256 the release's .sha256 asset states; the build fails closed if it differs. The runtime is what the creator's
# README installs: a Python 3.12 venv in /opt/spark-engine/.venv with torch 2.13.0 from the cu130 index (the engine links
# libtorch from it through scripts/env.sh) and the front ends' packages, from the hash lock (requirements.in), plus
# libibverbs for the RDMA collectives. The DeepSeek TP2 S2 expert-store converter (scripts/ds41_experts_s2.cpp) is
# compiled with the creator's command (g++ -O3 -pthread) into bin/. Bases: nvcr.io/nvidia/cuda 13.0.2 devel/runtime
# (ubuntu24.04), each its linux/arm64 image by digest. Thin layer on top: the Vonk placement wrapper (spark-engine-serve,
# spark-engine-launch), the start gate, the peer watchdog, the licence texts and the non-root user.
ARG SPARK_ENGINE_VERSION=v0.3.29
ARG SPARK_ENGINE_ARCHIVE_SHA256=fc3b865ad865c7e626193b3a1f235cbaf5788160cb4c0f1659ed4cdc90f22388

FROM nvcr.io/nvidia/cuda:13.0.2-devel-ubuntu24.04@sha256:5dc1bca23d05bd37b011be68ec470c03b403a5da07ec3a86e41af9470e9d0cc6 AS release
ARG SPARK_ENGINE_VERSION
ARG SPARK_ENGINE_ARCHIVE_SHA256
RUN apt-get update \
    && apt-get install --no-install-recommends --yes ca-certificates curl g++ python3 \
    && rm -rf /var/lib/apt/lists/*
RUN test "$(uname -m)" = aarch64 \
    && curl -fsSL -o /tmp/spark-engine.tar.gz \
        "https://github.com/fly9i/spark-engine/releases/download/${SPARK_ENGINE_VERSION}/spark-engine-${SPARK_ENGINE_VERSION}-linux-aarch64-cu130-sm121.tar.gz" \
    && echo "${SPARK_ENGINE_ARCHIVE_SHA256}  /tmp/spark-engine.tar.gz" | sha256sum -c - \
    && mkdir -p /opt/spark-engine \
    && tar -xzf /tmp/spark-engine.tar.gz -C /opt/spark-engine --strip-components=1 \
    && rm /tmp/spark-engine.tar.gz \
    && test -x /opt/spark-engine/bin/spark-engine \
    && test -f /opt/spark-engine/lib/libexllamav3_ext.so \
    && test -f /opt/spark-engine/engine-rs/serve/start-qwen.sh \
    && test -f /opt/spark-engine/scripts/env.sh \
    && g++ -O3 -pthread /opt/spark-engine/scripts/ds41_experts_s2.cpp -o /opt/spark-engine/bin/ds41_experts_s2
# The creator's script-only DeepSeek-V4.1-Flash-1214 update (docs/ds41-1214.md, section 1: the updater at 1561eb91, pinned
# by its SHA-256, which fetches and verifies the five scripts it replaces): the front end's 256K default output budget at
# max reasoning effort over the v0.3.29 archive's 128K. It changes no binary.
RUN curl -fsSL -o /tmp/update-ds41-1214.sh \
        https://raw.githubusercontent.com/fly9i/spark-engine/1561eb91cee53f87afd6afa5b3edcbea8946adb5/scripts/update-ds41-1214.sh \
    && echo "9a578ef433b83e38c31a0de10f832836a206a5c0f8ed69fa13bc4de6aa37eb0b  /tmp/update-ds41-1214.sh" | sha256sum -c - \
    && bash /tmp/update-ds41-1214.sh /opt/spark-engine \
    && rm -rf /tmp/update-ds41-1214.sh /opt/spark-engine/backup-ds41.*

FROM nvcr.io/nvidia/cuda:13.0.2-runtime-ubuntu24.04@sha256:bbfc230dfd4c3bb2eadacdc22cb7e2ea3453e93bb3ee40e241357eb0bcd5c6a6
ARG SPARK_ENGINE_VERSION
ARG SPARK_ENGINE_ARCHIVE_SHA256
LABEL org.opencontainers.image.source="https://github.com/fly9i/spark-engine" \
      org.opencontainers.image.version="${SPARK_ENGINE_VERSION}" \
      org.opencontainers.image.licenses="MIT" \
      io.vonk.source-archive-sha256="${SPARK_ENGINE_ARCHIVE_SHA256}" \
      ai.vonkforge.runtime-interface="v1"
ENV DEBIAN_FRONTEND=noninteractive \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONUNBUFFERED=1
# python3.12 + venv (the creator's runtime venv; system python3 also runs the creator's stop scripts, the start gate and
# the peer watchdog), libibverbs1 + ibverbs-providers (the engine's RDMA collectives, mlx5 provider for ConnectX-7),
# curl, procps and hostname (the creator's serve scripts call curl, pgrep/pkill and hostname).
# build-essential and python3-dev: torch's Triton JIT compiles its launcher at run time.
COPY requirements.lock /tmp/requirements.lock
RUN apt-get update \
    && apt-get install --no-install-recommends --yes \
        build-essential ca-certificates curl hostname ibverbs-providers libibverbs1 procps python3 python3-dev \
        python3-venv \
    && rm -rf /var/lib/apt/lists/* \
    && python3 -m venv /opt/spark-engine/.venv \
    && /opt/spark-engine/.venv/bin/python -m pip install --no-cache-dir \
        --require-hashes \
        --extra-index-url https://download.pytorch.org/whl/cu130 \
        --requirement /tmp/requirements.lock \
    && rm /tmp/requirements.lock \
    && if ! getent group 10001 >/dev/null; then groupadd --gid 10001 vonk; fi \
    && if ! getent passwd 10001 >/dev/null; then useradd --uid 10001 --gid 10001 --home-dir /outputs/cache/home --no-create-home --shell /usr/sbin/nologin vonk; fi
COPY --from=release /opt/spark-engine /opt/spark-engine
# The libraries scripts/env.sh puts on the path (the archive's lib/, torch's and its NVIDIA wheels', the CUDA runtime);
# libcuda (the driver) comes from the host at run time.
RUN bash -c 'SPARK_PYTHON=/opt/spark-engine/.venv/bin/python; source /opt/spark-engine/scripts/env.sh; unset LD_PRELOAD; \
      ! ldd /opt/spark-engine/bin/spark-engine /opt/spark-engine/lib/libexllamav3_ext.so /opt/spark-engine/bin/ds41_experts_s2 \
        | grep "not found" | grep -v -e libcuda.so -e libnvidia'
COPY --chmod=0755 spark-engine-serve /opt/vonk/bin/spark-engine-serve
COPY --chmod=0755 spark-engine-launch /opt/vonk/bin/spark-engine-launch
COPY start_gate.py /opt/vonk/bin/start_gate.py
COPY peer_watch.py /opt/vonk/bin/peer_watch.py

ENV PATH=/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
WORKDIR /opt/vonk
USER 10001:10001
ENTRYPOINT []

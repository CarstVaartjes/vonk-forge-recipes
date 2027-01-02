# fly9i/spark-engine (MIT + NO CLAUDE License, MITNC-1.0, LicenseRef-MITNC-1.0): a pure-Rust + CUDA 13.5 inference
# engine for DGX Spark (GB10, sm_121 / sm_121a) with its own CUDA kernels, RDMA collectives and pure-Rust OpenAI front
# end (ds41-http), serving DeepSeek-V4.1-Flash-1214 (TP2/TP3) in this adapter.
#
# The creator publishes a prebuilt release archive (bin/spark-engine, serve scripts, profiles, assets, reference/ds41,
# deployment scripts, LICENSE and THIRD_PARTY.md; scripts/package.sh), built by its GitHub workflow for aarch64,
# CUDA 13.5 and sm_121 / sm_121a, with zero PyTorch, LibTorch, ExLlamaV3 or Python runtime dependencies in the serving
# path. This installs that archive of v0.5.0 at /opt/spark-engine, pinned by the SHA-256 the release's .sha256 asset
# states; the build fails closed if it differs. The DeepSeek TP2 S2 expert-store converter (scripts/ds41_experts_s2.cpp)
# is compiled with the creator's command (g++ -O3 -pthread) into bin/. A build-time sm_121 kernel scan (scan-sm121.py)
# checks bin/spark-engine before copying into the final stage. Although the serving path uses no Python, first-start
# preparation runs the creator's reference/ds41/export_engram.py (which imports torch, numpy, sympy, tokenizers and,
# via the checkpoint's inference/model.py -> image_processor.py, pillow/PIL on the CPU), so stage 1 builds a small
# hash-locked Python 3.12 venv (/opt/spark-engine/.venv) with CPU-only PyTorch
# (https://download.pytorch.org/whl/cpu; no CUDA PyTorch wheels or Triton) for that one-time step only. Bases:
# nvcr.io/nvidia/cuda 13.5.0 devel/runtime (ubuntu24.04), each its linux/arm64 image by digest. Thin layer on top: the
# Vonk placement wrapper (spark-engine-serve, spark-engine-launch), the start gate, the peer watchdog and the non-root
# user; the creator's LICENSE (MITNC-1.0) and THIRD_PARTY.md stay at /opt/spark-engine/.
ARG SPARK_ENGINE_VERSION=v0.5.0
ARG SPARK_ENGINE_ARCHIVE_SHA256=e973005150382de8418282fb1d92f78af04fde6a1b3d2e58d5f6050e5bb5f7c4

FROM nvcr.io/nvidia/cuda:13.5.0-devel-ubuntu24.04@sha256:b3334ee11120210fb23887a797905003c170b5566101931d99c19413ed32b80d AS release
ARG SPARK_ENGINE_VERSION
ARG SPARK_ENGINE_ARCHIVE_SHA256
ENV DEBIAN_FRONTEND=noninteractive \
    PIP_DISABLE_PIP_VERSION_CHECK=1
RUN apt-get update \
    && apt-get install --no-install-recommends --yes ca-certificates curl g++ python3 python3-venv \
    && rm -rf /var/lib/apt/lists/*
RUN test "$(uname -m)" = aarch64 \
    && curl -fsSL -o /tmp/spark-engine.tar.gz \
        "https://github.com/fly9i/spark-engine/releases/download/${SPARK_ENGINE_VERSION}/spark-engine-${SPARK_ENGINE_VERSION}-linux-aarch64-cu135-sm121.tar.gz" \
    && echo "${SPARK_ENGINE_ARCHIVE_SHA256}  /tmp/spark-engine.tar.gz" | sha256sum -c - \
    && mkdir -p /opt/spark-engine \
    && tar -xzf /tmp/spark-engine.tar.gz -C /opt/spark-engine --strip-components=1 \
    && rm /tmp/spark-engine.tar.gz \
    && test -x /opt/spark-engine/bin/spark-engine \
    && test -f /opt/spark-engine/engine-rs/serve/start-ds41.sh \
    && test -f /opt/spark-engine/engine-rs/serve/ds41-rank.sh \
    && test -f /opt/spark-engine/engine-rs/serve/stop-ds41.sh \
    && test -f /opt/spark-engine/reference/ds41/export_engram.py \
    && test -f /opt/spark-engine/scripts/env.sh \
    && test -f /opt/spark-engine/LICENSE \
    && test -f /opt/spark-engine/THIRD_PARTY.md \
    && g++ -O3 -pthread /opt/spark-engine/scripts/ds41_experts_s2.cpp -o /opt/spark-engine/bin/ds41_experts_s2
# Build-time sm_121 kernel scan (scan-sm121.py; rules in docs/recipe-authoring.md): the prebuilt engine binary must
# carry device code a GB10 loads.
COPY scan-sm121.py /opt/vonk-build/scan-sm121.py
RUN python3 /opt/vonk-build/scan-sm121.py --require /opt/spark-engine/bin/spark-engine
# Hash-locked CPU-only PyTorch venv strictly for the one-time first-start Engram hash export
# (reference/ds41/export_engram.py); the serving path uses zero Python.
COPY requirements.lock /tmp/requirements.lock
RUN python3 -m venv /opt/spark-engine/.venv \
    && /opt/spark-engine/.venv/bin/python -m pip install --no-cache-dir \
        --require-hashes \
        --extra-index-url https://download.pytorch.org/whl/cpu \
        --requirement /tmp/requirements.lock \
    && rm /tmp/requirements.lock

FROM nvcr.io/nvidia/cuda:13.5.0-runtime-ubuntu24.04@sha256:d90168bb5f4daed0d3a2f73e90c28b6785e4b66fd03ba1b087e215a249487f41
ARG SPARK_ENGINE_VERSION
ARG SPARK_ENGINE_ARCHIVE_SHA256
LABEL org.opencontainers.image.source="https://github.com/fly9i/spark-engine" \
      org.opencontainers.image.version="${SPARK_ENGINE_VERSION}" \
      org.opencontainers.image.licenses="LicenseRef-MITNC-1.0" \
      io.vonk.source-archive-sha256="${SPARK_ENGINE_ARCHIVE_SHA256}" \
      ai.vonkforge.runtime-interface="v1"
ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1
# python3 (3.12, the venv's interpreter for export_engram.py plus start_gate.py and peer_watch.py), libibverbs1 +
# ibverbs-providers (the engine's RDMA collectives, mlx5 provider for ConnectX-7), curl, procps and hostname (the
# creator's serve scripts call curl, pgrep/pkill and hostname).
RUN apt-get update \
    && apt-get install --no-install-recommends --yes \
        ca-certificates curl hostname ibverbs-providers libibverbs1 procps python3 \
    && rm -rf /var/lib/apt/lists/* \
    && if ! getent group 10001 >/dev/null; then groupadd --gid 10001 vonk; fi \
    && if ! getent passwd 10001 >/dev/null; then useradd --uid 10001 --gid 10001 --home-dir /outputs/cache/home --no-create-home --shell /usr/sbin/nologin vonk; fi
COPY --from=release /opt/spark-engine /opt/spark-engine
# Verify the copied CPU-only export venv and shared libraries; the engine embeds RUNPATH /usr/local/cuda-13.5/lib64
# (cudart, cublas, cublasLt come from the CUDA 13.5 runtime base and libibverbs from libibverbs1), while libcuda (the
# driver) comes from the host at run time.
RUN /opt/spark-engine/.venv/bin/python -c 'import numpy, PIL, sympy, tokenizers, torch; from PIL import Image, ImageOps; assert "+cpu" in torch.__version__; p = "/opt/spark-engine/reference/ds41/export_engram.py"; compile(open(p, "rb").read(), p, "exec")' \
    && ! ldd /opt/spark-engine/bin/spark-engine /opt/spark-engine/bin/ds41_experts_s2 \
        | grep "not found" | grep -v -e libcuda.so -e libnvidia
COPY --chmod=0755 spark-engine-serve /opt/vonk/bin/spark-engine-serve
COPY --chmod=0755 spark-engine-launch /opt/vonk/bin/spark-engine-launch
COPY start_gate.py /opt/vonk/bin/start_gate.py
COPY peer_watch.py /opt/vonk/bin/peer_watch.py

ENV PATH=/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
WORKDIR /opt/vonk
USER 10001:10001
ENTRYPOINT []

# Hibana (sharar-project/hibana, Apache-2.0) with prestonlogan's patches for Qwen3.8 Flash Next with image input on one DGX Spark (GB10,
# sm_121), as the creator's kit (prestonlogan/Qwen3.8-Flash-Next-Single-DGX-Spark-Ultrafast, MIT, Dockerfile) builds it: the engine at
# HIBANA_COMMIT, `uv sync --frozen` from its uv.lock (a uv-managed Python 3.12, torch 2.13 cu130, FlashInfer, Triton), then the kit's
# patches in order, on the kit's CUDA 13.0 devel base. The kit publishes no image.
# The kit declares the base image and the engine commit in its Dockerfile (kit-lock.json); the ARGs below and the archive digest are moved by
# hand with the lock.
# Differences from the kit's image: the engine is the commit's codeload archive and uv its release archive, both checked by sha256 (no git, no
# second image); the patches go on with patch(1), without fuzz; the extensions Flash Next loads from kernels/csrc are compiled here for
# sm_121a (HIBANA_CUDA_ARCH 12.1a, the engine's default) without a GPU and scanned (scan-sm121.py), where the kit compiles them on its first
# start. The platform's root is read-only, so hibana-serve copies that build into the writable TORCH_EXTENSIONS_DIR once; the Triton and
# FlashInfer kernels still compile at first use (nvcc, a host compiler and ninja stay in the image for that).
# /opt/vonk/hibana is the directory layout the kit's download step makes, as links to the platform's read-only model mounts.
ARG UV_VERSION=0.13.6
ARG UV_SHA256=229e194255c7958d86d56e8790d969a6f74736592133f0dfd0076f754c642c1d
ARG HIBANA_COMMIT=d474b74d5a892b2cd1cc8fc50cb17946e2a539bb
ARG HIBANA_ARCHIVE_SHA256=d5f1823df4e45cf59075932dc1424c7bcc4f5a2f0ef87d9ec315dcecac525583
ARG HIBANA_CUDA_ARCH=12.1a

FROM docker.io/nvidia/cuda@sha256:38c2598ded0fd3ed2b0b13351543fde493faba43ae580f81f0a9ab58d76fdd2d
ARG UV_VERSION
ARG UV_SHA256
ARG HIBANA_COMMIT
ARG HIBANA_ARCHIVE_SHA256
ARG HIBANA_CUDA_ARCH
LABEL org.opencontainers.image.title="Hibana for Qwen3.8 Flash Next on one DGX Spark" \
      org.opencontainers.image.source="https://github.com/prestonlogan/Qwen3.8-Flash-Next-Single-DGX-Spark-Ultrafast" \
      org.opencontainers.image.revision="7cd9de07b158dd636cfb99ef8306e9ff66ba56d8" \
      org.opencontainers.image.licenses="MIT AND Apache-2.0" \
      io.vonk.hibana.source="https://github.com/sharar-project/hibana" \
      io.vonk.hibana.revision="d474b74d5a892b2cd1cc8fc50cb17946e2a539bb" \
      ai.vonkforge.runtime-interface="v1"
RUN test "$(uname -m)" = aarch64
# A host compiler and the C headers for the first-use builds, patch for the kit's patches, curl for the archives.
RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential ca-certificates curl patch \
    && rm -rf /var/lib/apt/lists/*
RUN curl -fsSL --retry 3 -o /tmp/uv.tgz \
      "https://github.com/astral-sh/uv/releases/download/${UV_VERSION}/uv-aarch64-unknown-linux-gnu.tar.gz" \
    && echo "${UV_SHA256}  /tmp/uv.tgz" | sha256sum -c - \
    && tar -xzf /tmp/uv.tgz -C /usr/local/bin --strip-components=1 \
    && rm /tmp/uv.tgz

# The engine and its locked environment (the archive has no .git). uv installs the managed Python 3.12 under /opt/uv-python, where the
# runtime user can read it, and the venv at /opt/hibana/.venv with hibana editable, so the patches after it take effect.
RUN mkdir /opt/hibana \
    && curl -fsSL --retry 3 -o /tmp/hibana.tar.gz "https://codeload.github.com/sharar-project/hibana/tar.gz/${HIBANA_COMMIT}" \
    && echo "${HIBANA_ARCHIVE_SHA256}  /tmp/hibana.tar.gz" | sha256sum -c - \
    && tar -xzf /tmp/hibana.tar.gz -C /opt/hibana --strip-components=1 \
    && rm /tmp/hibana.tar.gz \
    && export UV_PYTHON_INSTALL_DIR=/opt/uv-python UV_CACHE_DIR=/tmp/uv-cache UV_LINK_MODE=copy UV_COMPILE_BYTECODE=1 \
    && cd /opt/hibana \
    && uv sync --frozen \
    && rm -rf /tmp/uv-cache

ENV PATH=/opt/hibana/.venv/bin:/usr/local/cuda/bin:$PATH CUDA_HOME=/usr/local/cuda

# The kit's patches in their numbered order, then the kit's two build-time tests.
COPY patches/ /opt/patches/
RUN set -eu; \
    cd /opt/hibana; \
    for change in /opt/patches/*.patch; do patch -p1 --fuzz=0 --no-backup-if-mismatch < "$change"; done; \
    python -m compileall -q hibana; \
    hibana --help > /dev/null; \
    python /opt/patches/test_0001_tool_args_anyof.py; \
    python /opt/patches/test_0010_request_logging.py

# The extensions Flash Next loads with the kit's settings: the 3-bit and FP8 products, the two HyperConnection mixes, the SSD tier's row
# copies, and the host's n-gram table reader (C++, so not scanned). The count is the loaders': one that stops building fails the image.
COPY scan-sm121.py /opt/vonk-build/scan-sm121.py
RUN set -eux; \
    export TORCH_EXTENSIONS_DIR=/opt/hibana-prebuilt/torch_extensions HIBANA_CUDA_ARCH="${HIBANA_CUDA_ARCH}"; \
    mkdir -p "$TORCH_EXTENSIONS_DIR"; \
    cd /opt/hibana; \
    python -c "import importlib; [getattr(importlib.import_module(m), f)() for m, f in (('hibana.kernels.w3', '_module'), ('hibana.kernels.fp8_gemv_cuda', '_module'), ('hibana.kernels.hyper_mix_cuda', '_mod_v2'), ('hibana.kernels.hyper_mix_cuda', '_mod_tc'), ('hibana.kernels.kv_copy', 'module'), ('hibana.model.flashnext.ple', '_native'))]"; \
    test "$(find "$TORCH_EXTENSIONS_DIR" -name '*.so' | wc -l)" -eq 6; \
    for so in $(find "$TORCH_EXTENSIONS_DIR" -name '*.so' ! -name '*ple_gather*' | sort); do set -- "$@" --require "$so"; done; \
    python /opt/vonk-build/scan-sm121.py "$@"; \
    chmod -R a+rX /opt/hibana-prebuilt; \
    rm -rf /opt/vonk-build

# What the kit's download step leaves on disk: the checkpoint in a Hugging Face cache, the 3-bit copies as `flashnext-current` and the
# distilled draft head's two files beside them.
RUN snapshots=/opt/vonk/hibana/hf/hub/models--RadixArk--Qwen3.8-Flash-Next-NVFP4/snapshots; \
    copies=/opt/vonk/hibana/results/w3-checkpoints; \
    mkdir -p "$snapshots" "$copies" \
    && ln -s /models/target "$snapshots/7b719225242aacd3dbd3f9407468c2ee9a9d2594" \
    && ln -s /models/w3 "$copies/flashnext-current" \
    && ln -s /models/draft-head/mtp-t35-overlap-body.pt /models/draft-head/mtp-t35-overlap-w3exp.pt "$copies/"

RUN mkdir -p /usr/share/doc/hibana \
    && cp /opt/hibana/LICENSE /opt/hibana/THIRD_PARTY_NOTICES.md /usr/share/doc/hibana/
COPY --chmod=0755 tools/serve.sh /opt/vonk/tools/serve.sh
COPY --chmod=0755 hibana-serve /opt/vonk/bin/hibana-serve
RUN if ! getent group 10001 >/dev/null; then groupadd --gid 10001 vonk; fi \
    && if ! getent passwd 10001 >/dev/null; then \
         useradd --uid 10001 --gid 10001 --home-dir /outputs/cache/home --no-create-home --shell /usr/sbin/nologin vonk; fi
ENV HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    HOME=/outputs/cache/home \
    XDG_CACHE_HOME=/outputs/cache/xdg \
    CUDA_CACHE_PATH=/outputs/cache/cuda \
    FLASHINFER_WORKSPACE_BASE=/outputs/cache/flashinfer \
    TORCH_EXTENSIONS_DIR=/outputs/cache/torch_extensions \
    TRITON_CACHE_DIR=/outputs/cache/triton
WORKDIR /opt/vonk
USER 10001:10001
ENTRYPOINT []

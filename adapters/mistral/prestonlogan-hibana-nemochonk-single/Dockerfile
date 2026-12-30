# Hibana (prestonlogan's fork, Apache-2.0, kit v1.3.1) for Mistral's NemoChonk-Nano-95B-A7B-Preview on one DGX Spark (GB10,
# sm_121), as the creator's kit (prestonlogan/Mistral5-NemoChonk-Nano-Single-DGX-Spark, MIT, start.sh) installs it: the engine fork at
# HIBANA_REV, `uv sync --frozen` from its uv.lock (a uv-managed Python 3.12, the torch 2.13 cu130 stack), and the b12x kernel library of
# local-inference-lab/flashinfer at B12X_REV with the kit's patches/b12x-plan-query.patch, reached through a PYTHONPATH shim
# (b12x, _flashinfer_device_constants.py and _flashinfer_filelock.py as symbolic links, as start.sh makes them).
# The kit declares both commits in start.sh (git-refs `engine` and `kernels` in kit-lock.json); the ARGs below and their archive digests are moved
# by hand with the lock.
# Differences from the kit's install: the sources are the commits' codeload archives checked by sha256 (no git); only the b12x folder and the
# two shim files of the flashinfer archive are kept; the CUDA extensions of kernels/csrc that NemoChonk loads are compiled here for sm_121a
# (HIBANA_CUDA_ARCH 12.1a, the engine's default) without a GPU and scanned (scan-sm121.py), where the kit compiles them on its first start.
# The platform's root is read-only, so the image keeps that build under /opt/hibana-prebuilt and hibana-serve copies it into the writable
# TORCH_EXTENSIONS_DIR once; a kernel the build did not make, or one whose build did not carry over, compiles at first use there as in the kit
# (nvcc, a host compiler and ninja stay in the image for that, and for Triton).
# Source: https://github.com/prestonlogan/hibana/tree/bd398ac01ff5006167122089d242933e29f87bf4
ARG UV_VERSION=0.13.12
ARG UV_SHA256=33566e9a9736a658745e843cae59e9d749c46b370ec1a96394a1bbae4cfc64bc
ARG HIBANA_COMMIT=bd398ac01ff5006167122089d242933e29f87bf4
ARG HIBANA_ARCHIVE_SHA256=046f4d84474822a1dd64ca0b48688a149d75afc905acd78325cf1c051a1e7643
ARG FLASHINFER_COMMIT=5c93d1018ecea3faacf9feacf222daf058a4e535
ARG FLASHINFER_ARCHIVE_SHA256=377760b7a57a7f917718aff834544cd89caff2dc68bd3afc3b4255c51e7ad678
ARG HIBANA_CUDA_ARCH=12.1a

FROM docker.io/nvidia/cuda:13.0.2-devel-ubuntu24.04@sha256:5dc1bca23d05bd37b011be68ec470c03b403a5da07ec3a86e41af9470e9d0cc6
ARG UV_VERSION
ARG UV_SHA256
ARG HIBANA_COMMIT
ARG HIBANA_ARCHIVE_SHA256
ARG FLASHINFER_COMMIT
ARG FLASHINFER_ARCHIVE_SHA256
ARG HIBANA_CUDA_ARCH
LABEL org.opencontainers.image.title="Hibana for NemoChonk Nano on one DGX Spark" \
      org.opencontainers.image.source="https://github.com/prestonlogan/Mistral5-NemoChonk-Nano-Single-DGX-Spark" \
      org.opencontainers.image.revision="c76693effa564fbfa7f06a107a555c9f65f62a1a" \
      org.opencontainers.image.licenses="MIT AND Apache-2.0" \
      io.vonk.hibana.source="https://github.com/prestonlogan/hibana" \
      io.vonk.hibana.revision="bd398ac01ff5006167122089d242933e29f87bf4" \
      io.vonk.b12x.source="https://github.com/local-inference-lab/flashinfer" \
      io.vonk.b12x.revision="5c93d1018ecea3faacf9feacf222daf058a4e535" \
      ai.vonkforge.runtime-interface="v1"
RUN test "$(uname -m)" = aarch64
# A host compiler and the C headers for the first-use builds (torch's cpp_extension, Triton), patch for the kit's patch, curl for the archives.
RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential ca-certificates curl patch \
    && rm -rf /var/lib/apt/lists/*
RUN curl -fsSL --retry 3 -o /tmp/uv.tgz \
      "https://github.com/astral-sh/uv/releases/download/${UV_VERSION}/uv-aarch64-unknown-linux-gnu.tar.gz" \
    && echo "${UV_SHA256}  /tmp/uv.tgz" | sha256sum -c - \
    && tar -xzf /tmp/uv.tgz -C /usr/local/bin --strip-components=1 \
    && rm /tmp/uv.tgz

# The engine fork (the archive has no .git).
RUN mkdir /opt/hibana \
    && curl -fsSL --retry 3 -o /tmp/hibana.tar.gz "https://codeload.github.com/prestonlogan/hibana/tar.gz/${HIBANA_COMMIT}" \
    && echo "${HIBANA_ARCHIVE_SHA256}  /tmp/hibana.tar.gz" | sha256sum -c - \
    && tar -xzf /tmp/hibana.tar.gz -C /opt/hibana --strip-components=1 \
    && rm /tmp/hibana.tar.gz

# The b12x kernel library: only flashinfer/experimental/b12x and the two files the shim links, with the kit's patch (start.sh's `git apply`).
COPY patches/b12x-plan-query.patch /opt/vonk-build/b12x-plan-query.patch
RUN mkdir /opt/flashinfer \
    && curl -fsSL --retry 3 -o /tmp/flashinfer.tar.gz "https://codeload.github.com/local-inference-lab/flashinfer/tar.gz/${FLASHINFER_COMMIT}" \
    && echo "${FLASHINFER_ARCHIVE_SHA256}  /tmp/flashinfer.tar.gz" | sha256sum -c - \
    && tar -xzf /tmp/flashinfer.tar.gz -C /opt/flashinfer --strip-components=1 \
         "flashinfer-${FLASHINFER_COMMIT}/flashinfer/experimental/b12x" \
         "flashinfer-${FLASHINFER_COMMIT}/_flashinfer_device_constants.py" \
         "flashinfer-${FLASHINFER_COMMIT}/_flashinfer_filelock.py" \
         "flashinfer-${FLASHINFER_COMMIT}/LICENSE" \
         "flashinfer-${FLASHINFER_COMMIT}/NOTICE" \
    && rm /tmp/flashinfer.tar.gz \
    && patch -p1 --fuzz=0 --no-backup-if-mismatch -d /opt/flashinfer < /opt/vonk-build/b12x-plan-query.patch \
    && mkdir /opt/hibana-b12x \
    && ln -s ../flashinfer/flashinfer/experimental/b12x /opt/hibana-b12x/b12x \
    && ln -s ../flashinfer/_flashinfer_device_constants.py /opt/hibana-b12x/_flashinfer_device_constants.py \
    && ln -s ../flashinfer/_flashinfer_filelock.py /opt/hibana-b12x/_flashinfer_filelock.py \
    && test -f /opt/hibana-b12x/b12x/__init__.py

# The locked environment: uv installs the managed Python 3.12 (python-preference only-managed in the project) under /opt/uv-python, where the
# runtime user can read it, and the venv at /opt/hibana/.venv, with hibana editable as the kit's `uv sync --frozen` does.
RUN export UV_PYTHON_INSTALL_DIR=/opt/uv-python UV_CACHE_DIR=/tmp/uv-cache UV_LINK_MODE=copy \
    && cd /opt/hibana \
    && uv sync --frozen \
    && rm -rf /tmp/uv-cache

ENV PATH=/opt/hibana/.venv/bin:/usr/local/cuda/bin:$PATH CUDA_HOME=/usr/local/cuda PYTHONPATH=/opt/hibana-b12x

# The extensions NemoChonk loads (the engine's start-up build list for the target plus the ones its model code loads at first use), built
# without a GPU for HIBANA_CUDA_ARCH, each loader once; the scan refuses a .so with no image a GB10 loads. The count is the loaders': a
# loader that stops building here fails the image.
COPY scan-sm121.py /opt/vonk-build/scan-sm121.py
RUN set -eux; \
    export TORCH_EXTENSIONS_DIR=/opt/hibana-prebuilt/torch_extensions HIBANA_CUDA_ARCH="${HIBANA_CUDA_ARCH}"; \
    mkdir -p "$TORCH_EXTENSIONS_DIR"; \
    cd /opt/hibana; \
    python -c "import importlib; [getattr(importlib.import_module(m), f)() for m, f in (('hibana.kernels.gdp_verify', 'module'), ('hibana.kernels.mxfp4_moe', 'module'), ('hibana.kernels.mxfp4_moe', 'prefill_module'), ('hibana.kernels.w3', '_module'), ('hibana.kernels.nemochonk_ops', 'module'), ('hibana.kernels.q8g32_asym', 'module'), ('hibana.kernels.nf11', 'module'), ('hibana.kernels.mxfp8_gemv', 'module'), ('hibana.kernels.dsa_topk', 'module'))]"; \
    test "$(find "$TORCH_EXTENSIONS_DIR" -name '*.so' | wc -l)" -eq 9; \
    for so in $(find "$TORCH_EXTENSIONS_DIR" -name '*.so' | sort); do set -- "$@" --require "$so"; done; \
    python /opt/vonk-build/scan-sm121.py "$@"; \
    chmod -R a+rX /opt/hibana-prebuilt; \
    rm -rf /opt/vonk-build

RUN mkdir -p /usr/share/doc/hibana \
    && cp /opt/hibana/LICENSE /opt/hibana/THIRD_PARTY_NOTICES.md /usr/share/doc/hibana/ \
    && cp /opt/flashinfer/LICENSE /usr/share/doc/hibana/FLASHINFER-LICENSE \
    && cp /opt/flashinfer/NOTICE /usr/share/doc/hibana/FLASHINFER-NOTICE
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

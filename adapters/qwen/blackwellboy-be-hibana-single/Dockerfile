# Hibana (sharar-project, Apache-2.0) serving Blackwellboy's Qwen4 35B-A3B BE NVFP4 weights on one DGX Spark (GB10, sm_121), as the kit
# Blackwellboy/qwen4-be-spark-multi installs it: the engine at setup.sh's HIBANA_COMMIT (git-ref `engine` in kit-lock.json; the ARG and its
# archive digest below are moved by hand with the lock) with the locked environment of its uv.lock. The kit patches nothing in Hibana.
# Differences from the kit's install: the engine is the commit's codeload archive checked by sha256 (no git), uv is a pinned release (the
# kit takes whatever uv it finds), and `uv sync` is --frozen.
# The engine compiles its CUDA extensions at first use. The four this launch loads are compiled here without a GPU for sm_121a
# (HIBANA_CUDA_ARCH 12.1a, the engine's default) and scanned; the platform's root is read-only, so hibana-serve copies them into the
# writable TORCH_EXTENSIONS_DIR once. A kernel without a copy still compiles at first use there (nvcc, a host compiler and ninja stay).
# setup.sh links the kit's downloads into the Hugging Face cache slots Hibana's Qwen4 target reads (RadixArk's checkpoint and drafter at two
# fixed revisions, hibana's own pins); the same two slots are links here, to the recipe's model mounts.
# Source: https://github.com/sharar-project/hibana/tree/5cbdb0b6b433553b48ac8d35e8568e29c6dfb8d5
FROM docker.io/nvidia/cuda:13.0.2-devel-ubuntu24.04@sha256:5dc1bca23d05bd37b011be68ec470c03b403a5da07ec3a86e41af9470e9d0cc6
ARG UV_VERSION=0.13.12
ARG UV_SHA256=33566e9a9736a658745e843cae59e9d749c46b370ec1a96394a1bbae4cfc64bc
ARG HIBANA_COMMIT=5cbdb0b6b433553b48ac8d35e8568e29c6dfb8d5
ARG HIBANA_ARCHIVE_SHA256=be9eebc844f6dfd2304203ee6662943b4fd948819eeaa077b69969ef02e8cc68
ARG HIBANA_CUDA_ARCH=12.1a
LABEL org.opencontainers.image.title="Hibana for Qwen4 35B-A3B BE on one DGX Spark" \
      org.opencontainers.image.source="https://github.com/Blackwellboy/qwen4-be-spark-multi" \
      org.opencontainers.image.revision="511f9e9480257bf415023a91f34d9a173950ef14" \
      org.opencontainers.image.licenses="Apache-2.0" \
      io.vonk.hibana.source="https://github.com/sharar-project/hibana" \
      io.vonk.hibana.revision="5cbdb0b6b433553b48ac8d35e8568e29c6dfb8d5" \
      ai.vonkforge.runtime-interface="v1"
RUN test "$(uname -m)" = aarch64
# A host compiler and the C headers for the extension builds (torch's cpp_extension, Triton), curl for the archives.
RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential ca-certificates curl \
    && rm -rf /var/lib/apt/lists/*
RUN curl -fsSL --retry 3 -o /tmp/uv.tgz \
      "https://github.com/astral-sh/uv/releases/download/${UV_VERSION}/uv-aarch64-unknown-linux-gnu.tar.gz" \
    && echo "${UV_SHA256}  /tmp/uv.tgz" | sha256sum -c - \
    && tar -xzf /tmp/uv.tgz -C /usr/local/bin --strip-components=1 \
    && rm /tmp/uv.tgz
RUN mkdir /opt/hibana \
    && curl -fsSL --retry 3 -o /tmp/hibana.tar.gz "https://codeload.github.com/sharar-project/hibana/tar.gz/${HIBANA_COMMIT}" \
    && echo "${HIBANA_ARCHIVE_SHA256}  /tmp/hibana.tar.gz" | sha256sum -c - \
    && tar -xzf /tmp/hibana.tar.gz -C /opt/hibana --strip-components=1 \
    && rm /tmp/hibana.tar.gz

# uv installs the managed Python 3.12 the project asks for under /opt/uv-python, where the runtime user can read it, and the venv at
# /opt/hibana/.venv.
RUN export UV_PYTHON_INSTALL_DIR=/opt/uv-python UV_CACHE_DIR=/tmp/uv-cache UV_LINK_MODE=copy \
    && cd /opt/hibana \
    && uv sync --frozen \
    && rm -rf /tmp/uv-cache
ENV PATH=/opt/hibana/.venv/bin:/usr/local/cuda/bin:$PATH CUDA_HOME=/usr/local/cuda

# The FP8 kernel, the n-gram table's reader (C++ only, so not scanned), the SSD tier's copy kernel and the drafter's low-bit kernel. The count
# is the loaders': one that stops building fails the image.
COPY scan-sm121.py /opt/vonk-build/scan-sm121.py
RUN set -eux; \
    export TORCH_EXTENSIONS_DIR=/opt/hibana-prebuilt/torch_extensions HIBANA_CUDA_ARCH="${HIBANA_CUDA_ARCH}"; \
    mkdir -p "$TORCH_EXTENSIONS_DIR"; \
    cd /opt/hibana; \
    python -c "import importlib; [getattr(importlib.import_module(m), f)() for m, f in (('hibana.kernels.fp8_gemv_cuda', '_module'), ('hibana.model.flashnext.ple', '_native'), ('hibana.kernels.kv_copy', 'module'), ('hibana.kernels.w3', '_module'))]"; \
    test "$(find "$TORCH_EXTENSIONS_DIR" -name '*.so' | wc -l)" -eq 4; \
    for so in $(find "$TORCH_EXTENSIONS_DIR" -name '*.so' ! -name '*ple_gather*' | sort); do set -- "$@" --require "$so"; done; \
    python /opt/vonk-build/scan-sm121.py "$@"; \
    chmod -R a+rX /opt/hibana-prebuilt; \
    rm -rf /opt/vonk-build

RUN mkdir -p /usr/share/doc/hibana \
    && cp /opt/hibana/LICENSE /opt/hibana/THIRD_PARTY_NOTICES.md /usr/share/doc/hibana/
RUN hub=/opt/vonk/hibana/hf/hub \
    && target="$hub/models--RadixArk--Qwen4-35B-A3B-NVFP4/snapshots" \
    && drafter="$hub/models--RadixArk--Qwen4-35B-A3B-Dflash2/snapshots" \
    && mkdir -p "$target" "$drafter" \
    && ln -s /models/target "$target/7d83fac3c8f038eebf69d6373e332853fb5001a7" \
    && ln -s /models/drafter "$drafter/cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7" \
    && grep -rqF 7d83fac3c8f038eebf69d6373e332853fb5001a7 /opt/hibana/hibana \
    && grep -rqF cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7 /opt/hibana/hibana
COPY --chmod=0755 hibana-serve /opt/vonk/bin/hibana-serve
RUN if ! getent group 10001 >/dev/null; then groupadd --gid 10001 vonk; fi \
    && if ! getent passwd 10001 >/dev/null; then \
         useradd --uid 10001 --gid 10001 --home-dir /outputs/cache/home --no-create-home --shell /usr/sbin/nologin vonk; fi
ENV HF_HUB_OFFLINE=1 \
    HOME=/outputs/cache/home \
    XDG_CACHE_HOME=/outputs/cache/xdg \
    CUDA_CACHE_PATH=/outputs/cache/cuda \
    FLASHINFER_WORKSPACE_BASE=/outputs/cache/flashinfer \
    TORCH_EXTENSIONS_DIR=/outputs/cache/torch_extensions \
    TRITON_CACHE_DIR=/outputs/cache/triton
WORKDIR /opt/vonk
USER 10001:10001
ENTRYPOINT []

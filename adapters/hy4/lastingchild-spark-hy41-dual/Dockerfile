# Vonk Forge adapter image for lastingchild/spark-hy41 (Tencent Hy4.1 flash on two DGX Sparks).
#
# Built independently from the pinned upstream codeload archives (each SHA-256-verified in
# scripts/fetch-archives.py) and hash-locked PEP 517 build backends (build-requirements.lock,
# installed with --require-hashes --no-deps; all wheel builds run with --no-build-isolation):
#   - Base image: docker.io/vllm/vllm-openai hy41-flash arm64 manifest (kit-lock.json), keeping
#     its installed nvidia-cutlass-dsl 4.8.0 and z3-solver;
#   - CUDA 13.5.37 SBSA toolchain and cuBLAS 13.10.0.20 packages verified against the fetched
#     kit's requirements/cuda-13-5-sbsa.txt;
#   - Patched TileLang 0.1.16 (with its pinned TVM, CUTLASS, TVM-FFI, dlpack and libbacktrace
#     submodules), TileKernels 2.0.0 and dgx-spark-networking 0.9.4 wheels;
#   - FlashInfer SM120 sparse MLA module patched if needed and rebuilt offline for SM121 (12.1a);
#   - AOT SM121 native CUDA ops (hy41_sm121_ops.so) and the kit's vLLM overlay/hooks (first-party
#     code under the MIT + NO CLAUDE License, LicenseRef-MITNC-1.0; upstream overlays and patches
#     remain under their upstream licences);
#   - Vonk Forge additions: build-time sm_121 kernel scan, media download cap, two-Spark
#     rendezvous launcher with peer watchdog, read permissions and non-root user 10001:10001.

ARG KIT_COMMIT=eebf9683b70d4590af64c2ae78bf6f4f76f86a3c
ARG TILELANG_VERSION=0.1.16+snapshot.1e7d47837dc5bf181377bfacafa17f873293ffd0
ARG TILE_KERNELS_VERSION=2.0.0
ARG SPARKNET_VERSION=0.9.4
ARG BUILD_JOBS=2

# ── Stage 1: fetch verified source archives, CUDA 13.5 debs and build wheels ──────────────────
FROM docker.io/vllm/vllm-openai@sha256:bb5faa640fc35eaa108c1bf49c93d78a22e5274ff71e926c8e10bf93a9fac0a1 AS builder

USER root
ENV PYTHONDONTWRITEBYTECODE=1 \
    CUDA_HOME=/usr/local/cuda \
    CUDA_VERSION=13.5.0 \
    NV_CUDA_CUDART_VERSION=13.5.37-1 \
    NV_CUDA_LIB_VERSION=13.5.0-1 \
    NV_LIBCUBLAS_VERSION=13.10.0.20-1 \
    PATH=/usr/local/cuda-13.5/bin:/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
    LD_LIBRARY_PATH=/usr/local/cuda-13.5/targets/sbsa-linux/lib:/usr/local/cuda/targets/sbsa-linux/lib:/usr/local/cuda/lib64

RUN apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
      ca-certificates cmake git ninja-build \
    && rm -rf /var/lib/apt/lists/*

COPY scripts/fetch-archives.py /tmp/fetch-archives.py
RUN python3 /tmp/fetch-archives.py && rm /tmp/fetch-archives.py

COPY scripts/cuda-13-5.py /tmp/cuda-13-5.py
RUN python3 /tmp/cuda-13-5.py fetch /work/kit/requirements/cuda-13-5-sbsa.txt /work/cuda-debs \
    && python3 /tmp/cuda-13-5.py install /work/cuda-debs \
    && rm /tmp/cuda-13-5.py

COPY build-requirements.lock /tmp/build-requirements.lock
RUN python3 -m pip install --no-cache-dir --no-deps --require-hashes -r /tmp/build-requirements.lock \
    && rm /tmp/build-requirements.lock \
    && python3 -c "import z3"

ARG TILE_KERNELS_VERSION
ARG BUILD_JOBS
RUN set -eux; \
    mkdir -p /work/wheels; \
    CMAKE_BUILD_PARALLEL_LEVEL="${BUILD_JOBS}" \
    CMAKE_ARGS="-DUSE_CUDA=ON -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc" \
    NO_VERSION_LABEL=1 \
      python3 -m pip wheel --no-cache-dir --no-deps --no-build-isolation \
        --wheel-dir /work/wheels /work/tilelang; \
    SETUPTOOLS_SCM_PRETEND_VERSION_FOR_TILE_KERNELS="${TILE_KERNELS_VERSION}" \
      python3 -m pip wheel --no-cache-dir --no-deps --no-build-isolation \
        --wheel-dir /work/wheels /work/tile_kernels; \
    python3 -m pip wheel --no-cache-dir --no-deps --no-build-isolation \
      --wheel-dir /work/wheels /work/sparknet; \
    ls /work/wheels/tilelang-*.whl /work/wheels/tile_kernels-*.whl /work/wheels/dgx_spark_networking-*.whl

# ── Stage 2: runtime image ────────────────────────────────────────────────────────────────────
FROM docker.io/vllm/vllm-openai@sha256:bb5faa640fc35eaa108c1bf49c93d78a22e5274ff71e926c8e10bf93a9fac0a1 AS runtime

ARG KIT_COMMIT
ARG TILELANG_VERSION
ARG TILE_KERNELS_VERSION
ARG SPARKNET_VERSION

USER root

ENV CUDA_HOME=/usr/local/cuda \
    CUDA_VERSION=13.5.0 \
    NV_CUDA_CUDART_VERSION=13.5.37-1 \
    NV_CUDA_LIB_VERSION=13.5.0-1 \
    NV_LIBCUBLAS_VERSION=13.10.0.20-1 \
    PATH=/usr/local/cuda-13.5/bin:/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
    LD_LIBRARY_PATH=/usr/local/cuda-13.5/targets/sbsa-linux/lib:/usr/local/cuda/targets/sbsa-linux/lib:/usr/local/cuda/lib64 \
    VLLM_NO_USAGE_STATS=1 \
    DO_NOT_TRACK=1

LABEL org.opencontainers.image.source="https://github.com/lastingchild/spark-hy41" \
      org.opencontainers.image.revision="${KIT_COMMIT}" \
      io.vonk.cuda.version="13.5.37" \
      io.vonk.tilelang.version="${TILELANG_VERSION}" \
      io.vonk.tile_kernels.version="${TILE_KERNELS_VERSION}" \
      io.vonk.sparknet.version="${SPARKNET_VERSION}"

COPY scripts/cuda-13-5.py /tmp/cuda-13-5.py
RUN --mount=type=bind,from=builder,source=/work/cuda-debs,target=/tmp/cuda-debs \
    python3 /tmp/cuda-13-5.py install /tmp/cuda-debs && rm /tmp/cuda-13-5.py

RUN apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
      git liburing-dev liburing2 ninja-build pkg-config \
    && rm -rf /var/lib/apt/lists/*

RUN --mount=type=bind,from=builder,source=/work/wheels,target=/tmp/wheels \
    set -eux; \
    rm -rf /opt/sparknet/roce/*; \
    python3 -m pip install --no-cache-dir --no-deps --force-reinstall \
      /tmp/wheels/tilelang-*.whl \
      /tmp/wheels/tile_kernels-*.whl \
      /tmp/wheels/dgx_spark_networking-*.whl

COPY --from=builder /work/kit/patches/flashinfer/ /tmp/patches/flashinfer/
COPY scripts/build-flashinfer.py /tmp/build-flashinfer.py
RUN set -eux; \
    mkdir -p /tmp/fi-build /opt/spark-hy41/flashinfer; \
    CUDA_VISIBLE_DEVICES="" \
    FLASHINFER_WORKSPACE_BASE=/tmp/fi-build \
    FLASHINFER_CUDA_ARCH_LIST="12.1a" \
    TORCH_CUDA_ARCH_LIST="12.1a" \
    LIBRARY_PATH=/usr/local/cuda/lib64/stubs \
      python3 /tmp/build-flashinfer.py /tmp/patches/flashinfer /opt/spark-hy41/flashinfer/sparse_mla_sm120.path; \
    rm -rf /tmp/fi-build /tmp/patches/flashinfer /tmp/build-flashinfer.py

COPY --from=builder /work/kit/csrc/ /opt/spark-hy41/csrc/
RUN mkdir -p /opt/spark-hy41/native \
    && LIBRARY_PATH=/usr/local/cuda/lib64/stubs \
      python3 /opt/spark-hy41/csrc/build_ops.py \
        /opt/spark-hy41/csrc/hy41_sm121_ops.cu \
        /opt/spark-hy41/native/hy41_sm121_ops.so

COPY --from=builder /work/kit/overlay/vllm/ /tmp/kit-overlay/vllm/
COPY --from=builder /work/kit/patches/apply_hy41_hooks.py /tmp/apply_hy41_hooks.py
RUN set -eux; \
    vllm_root=$(python3 -c 'from pathlib import Path; import vllm; print(Path(vllm.__file__).parent)'); \
    cp -a /tmp/kit-overlay/vllm/. "$vllm_root"/; \
    python3 /tmp/apply_hy41_hooks.py "$vllm_root"; \
    rm -rf /tmp/kit-overlay /tmp/apply_hy41_hooks.py

# Prebuild sparknet's RoCE proxy into /opt/sparknet/roce and verify runtime components.
# VLLM_NATIVE_CACHE_DIR and SPARKNET_ROCE_CACHE_DIR are passed only here and in recipe
# runtime.environment (not as final-stage ENV) so read-only-root state checks stay accurate.
COPY scripts/verify-build.py /tmp/verify-build.py
RUN LIBRARY_PATH=/usr/local/cuda/lib64/stubs \
    LD_LIBRARY_PATH=/usr/local/cuda/lib64/stubs:${LD_LIBRARY_PATH:-} \
    TILELANG_VERSION="${TILELANG_VERSION}" \
    TILE_KERNELS_VERSION="${TILE_KERNELS_VERSION}" \
    SPARKNET_VERSION="${SPARKNET_VERSION}" \
    VLLM_NATIVE_CACHE_DIR=/opt/spark-hy41/native \
    SPARKNET_ROCE_CACHE_DIR=/opt/sparknet/roce \
      python3 /tmp/verify-build.py \
    && rm /tmp/verify-build.py

# Build-time sm_121 kernel scan on both CUDA device libraries compiled in this image.
# Uncovered: prebuilt base-image kernels (FlashInfer, DeepGEMM, Triton, Humming) and runtime-JIT TileLang kernels.
COPY scan-sm121.py /opt/scan-sm121.py
RUN python3 /opt/scan-sm121.py \
      --require "$(cat /opt/spark-hy41/flashinfer/sparse_mla_sm120.path)" \
      --require /opt/spark-hy41/native/hy41_sm121_ops.so \
    && rm /opt/scan-sm121.py

COPY cap-vllm-media.py /tmp/cap-vllm-media.py
RUN python3 /tmp/cap-vllm-media.py && rm /tmp/cap-vllm-media.py

COPY --chmod=0755 vllm-wrapper.py /opt/vonk/bin/vllm
COPY peer_watch.py /opt/vonk/bin/peer_watch.py

RUN chmod -R a+rX /opt/vonk /opt/spark-hy41 /opt/sparknet/roce \
    && if ! getent group 10001 >/dev/null; then groupadd --gid 10001 vonk; fi \
    && if ! getent passwd 10001 >/dev/null; then useradd --uid 10001 --gid 10001 --home-dir /outputs/cache/home --no-create-home --shell /usr/sbin/nologin vonk; fi \
    && install --directory --owner=10001 --group=10001 /outputs /outputs/cache

ENV TILELANG_CACHE_DIR=/outputs/cache/tilelang

WORKDIR /tmp
USER 10001:10001
ENTRYPOINT []

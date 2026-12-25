# lastingchild/spark-m5nano at 867ba4e2405722dc53b44ea8089f72c203007e8b (v1.0.2 plus the post-load CPU barrier fix): Mistral 5 Nano (NemoChonk-Nano-95B-A7B-Preview) at TP2 on two DGX Sparks.
# https://github.com/lastingchild/spark-m5nano/blob/867ba4e2405722dc53b44ea8089f72c203007e8b/Dockerfile
# The creator publishes no image: scripts/build.sh builds the repository's Dockerfile on a Spark (tag spark-m5nano:8f3312602-m5nano) FROM
# its own local tag spark-ernie55:8f3312602, which is lastingchild's spark-ernie55 build at dafbe1a6518eda54c8789d0cb53a884a6fe7a403 (its
# overlay/VLLM_REV is 8f3312602, TileLang 0.1.15). This file is that build, from source, and otherwise the kit's Dockerfile, stage for stage
# and instruction for instruction:
#   * the spark-ernie55 stages (fetch, vllm-native-builder, nccl-builder, tilelang-builder, sparknet-builder and the first half of runtime)
#     build spark-ernie55 at dafbe1a6518eda54c8789d0cb53a884a6fe7a403 under the platform's static build policy (literal base-image digest on
#     every FROM, compile job counts lowered to 2 for the hosted builder, build/fetch-cuda-13-5.py, build/install-cuda-13-5 and
#     build/build-flashinfer-sparse-mla placed from adapters/_shared, and this adapter's own build/check-runtime.py for that older ERNIE base);
#     the runtime stage sets label default VLLM_REV=8f3312602, and fetch-m5nano checks both kits' overlay/VLLM_REV files against it;
#   * the creator's two stages follow: the runtime stage continues where the creator's `FROM spark-ernie55:8f3312602` begins (a stage may not
#     start from another stage here), and sparknet 0.9.4 (christopherowen/dgx-spark-networking at the pinned commit, patched with
#     patches/sparknet-v0.9.4-multicta.patch from fetch-m5nano) is built as a wheel in a stage of its own, as the creator's first stage does;
#     the runtime then clears the old RoCE proxy cache and installs 0.9.4 over 0.5.0, installs mistral-common 2.0.0rc1 from the hash lock in
#     requirements.lock, compiles m5nano_sm121_ops.so for sm_121a with csrc/build_ops.py, copies the overlay/vllm/ tree and overlay/VLLM_REV,
#     and runs the creator's build verification (build/verify-m5nano.py, its heredoc byte for byte). The creator's build context (csrc/,
#     overlay/, patches/) is COPY --from the fetch-m5nano stage, which clones the kit at the pinned commit;
#   * the build-time sm_121 kernel scan (the four files of the ERNIE build and the m5nano ops library), cap-vllm-media.py, the
#     /opt/vonk/bin/vllm wrapper and peer_watch.py, the upstream LICENSE, LICENSE-APACHE-2.0 and NOTICE copies under /opt/vonk/, read access
#     for the non-root user to /opt/vonk and the prebuilt native helper caches, the non-root user and ENTRYPOINT [] are ours.
# Resource use: a source build of vLLM's two stable native extensions, NCCL 2.30.7, TileLang 0.1.15 (TVM), one FlashInfer module and one
# CUDA translation unit.

ARG BASE_IMAGE=docker.io/vllm/vllm-openai@sha256:3cf14c52765a0f0c2f09035e05fa79e1e4b2f9788b64afa90fa41c1ff12d29cf

ARG VLLM_UPSTREAM=https://github.com/local-inference-lab/vllm.git
ARG VLLM_BASE_REV=19f2c20ed4d64ae22bd009ceacadd85e2a81e354
ARG CUTLASS_UPSTREAM=https://github.com/NVIDIA/cutlass.git
ARG CUTLASS_REV=cb4247394dd82148787aed73e5dc7cef33cbf862
ARG NCCL_UPSTREAM=https://github.com/NVIDIA/nccl.git
ARG NCCL_REV=73cf112295c33aee2b895f329f592f2a9b4b0f97
ARG NCCL_VERSION_CODE=23007
ARG TILELANG_UPSTREAM=https://github.com/tile-ai/tilelang.git
ARG TILELANG_REV=2123e412ce2217b324c50c4ec967213906456ac5
ARG TILELANG_VERSION=0.1.15+snapshot.35f15411cf3af0fc06a1cb0097215b1372a40464
ARG TILE_KERNELS_UPSTREAM=https://github.com/deepseek-ai/TileKernels.git
ARG TILE_KERNELS_REV=66258df6175d2f630ffecb04c5ab66bff8a2ae6a
ARG TILE_KERNELS_VERSION=2.0.0
ARG SPARKNET_UPSTREAM=https://github.com/christopherowen/dgx-spark-networking.git
ARG SPARKNET_REV=1fd6a1fbd8dc4884057046d1ebd93d585c9e4bcf
ARG SPARKNET_VERSION=0.5.0

ARG SPARK_ERNIE55_UPSTREAM=https://github.com/lastingchild/spark-ernie55
ARG SPARK_ERNIE55_REVISION=dafbe1a6518eda54c8789d0cb53a884a6fe7a403

ARG SPARK_M5NANO_UPSTREAM=https://github.com/lastingchild/spark-m5nano
ARG SPARK_M5NANO_REVISION=867ba4e2405722dc53b44ea8089f72c203007e8b
ARG M5NANO_VLLM_REV=8f3312602-m5nano
# The creator's sparknet, mistral-common and label ARGs, renamed: the ERNIE stages above keep sparknet 0.5.0 under the release's own names.
ARG M5NANO_SPARKNET_UPSTREAM=https://github.com/christopherowen/dgx-spark-networking.git
ARG M5NANO_SPARKNET_REV=6838c9b796f3ad38044fdf71eb7baf6b8021b04f
ARG M5NANO_SPARKNET_VERSION=0.9.4
ARG M5NANO_MISTRAL_COMMON_VERSION=2.0.0rc1

# ── fetch: the release's build context and its CUDA 13.5 packages ─────────────────────────────────────────────────────
FROM docker.io/vllm/vllm-openai@sha256:3cf14c52765a0f0c2f09035e05fa79e1e4b2f9788b64afa90fa41c1ff12d29cf AS fetch

USER root
ENV PYTHONDONTWRITEBYTECODE=1
RUN apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends ca-certificates git \
    && rm -rf /var/lib/apt/lists/*

ARG SPARK_ERNIE55_UPSTREAM
ARG SPARK_ERNIE55_REVISION
RUN set -eux; \
    git init --quiet /work/spark-ernie55; \
    cd /work/spark-ernie55; \
    git remote add origin "$SPARK_ERNIE55_UPSTREAM"; \
    git fetch --quiet --depth 1 --no-tags origin "$SPARK_ERNIE55_REVISION"; \
    git checkout --quiet --detach FETCH_HEAD; \
    test "$(git rev-parse HEAD)" = "$SPARK_ERNIE55_REVISION"; \
    test -z "$(git status --porcelain --untracked-files=all)"

COPY build/fetch-cuda-13-5.py /tmp/fetch-cuda-13-5.py
RUN set -eux; \
    cp /work/spark-ernie55/requirements/cuda-13-5-sbsa.txt /tmp/cuda-13-5-sbsa.txt; \
    mkdir -p /tmp/cuda-debs; \
    python3 /tmp/fetch-cuda-13-5.py; \
    mkdir -p /work/cuda-debs; \
    mv /tmp/cuda-debs/*.deb /work/cuda-debs/; \
    rm -rf /tmp/cuda-debs /tmp/cuda-13-5-sbsa.txt /tmp/fetch-cuda-13-5.py


# -----------------------------------------------------------------------------
# Stage 2a: Rebuild vLLM stable CUDA extensions for SM121 (GB10)
# -----------------------------------------------------------------------------
FROM docker.io/vllm/vllm-openai@sha256:3cf14c52765a0f0c2f09035e05fa79e1e4b2f9788b64afa90fa41c1ff12d29cf AS vllm-native-builder

USER root

ENV CUDA_HOME=/usr/local/cuda \
    CUDA_VERSION=13.5.0 \
    NV_CUDA_CUDART_VERSION=13.5.37-1 \
    NV_CUDA_LIB_VERSION=13.5.0-1 \
    NV_LIBCUBLAS_VERSION=13.10.0.20-1 \
    PATH=/usr/local/cuda-13.5/bin:/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
    LD_LIBRARY_PATH=/usr/local/cuda-13.5/targets/sbsa-linux/lib:/usr/local/cuda/targets/sbsa-linux/lib:/usr/local/cuda/lib64

COPY build/install-cuda-13-5 /tmp/install-cuda-13-5
RUN --mount=type=bind,from=fetch,source=/work/cuda-debs,target=/tmp/cuda-debs \
    sh /tmp/install-cuda-13-5 && rm /tmp/install-cuda-13-5

ARG VLLM_UPSTREAM
ARG VLLM_BASE_REV
ARG CUTLASS_UPSTREAM
ARG CUTLASS_REV
ARG VLLM_COMPILE_JOBS=2
ARG VLLM_NVCC_THREADS=2

ENV TORCH_CUDA_ARCH_LIST=12.1a \
    VLLM_CUTLASS_SRC_DIR=/workspace/cutlass

RUN apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
      cmake git \
    && rm -rf /var/lib/apt/lists/*

RUN set -eux; \
    mkdir -p /workspace/vllm /workspace/cutlass; \
    git -C /workspace/vllm init; \
    git -C /workspace/vllm remote add origin "${VLLM_UPSTREAM}"; \
    git -C /workspace/vllm fetch --depth 1 origin "${VLLM_BASE_REV}"; \
    git -C /workspace/vllm checkout FETCH_HEAD; \
    git -C /workspace/cutlass init; \
    git -C /workspace/cutlass remote add origin "${CUTLASS_UPSTREAM}"; \
    git -C /workspace/cutlass fetch --depth 1 origin "${CUTLASS_REV}"; \
    git -C /workspace/cutlass checkout FETCH_HEAD; \
    grep -q '#define CUTLASS_MAJOR 4' /workspace/cutlass/include/cutlass/version.h

RUN set -eu; \
    python_path=$(python3 -c 'import sys; print(":".join(sys.path))'); \
    sed -i -E 's#^([[:space:]]*)include\(cmake/external_projects/[a-z0-9_]+\.cmake\)#\1message(STATUS "spark-ernie55: external project skipped")#' \
      /workspace/vllm/CMakeLists.txt; \
    if grep -n 'include(cmake/external_projects/' /workspace/vllm/CMakeLists.txt; then exit 1; fi; \
    attempt=1; \
    until cmake -S /workspace/vllm -B /tmp/vllm-native -G Ninja \
      -DCMAKE_BUILD_TYPE=Release \
      -DVLLM_TARGET_DEVICE=cuda \
      -DVLLM_PYTHON_EXECUTABLE=/usr/bin/python3 \
      "-DVLLM_PYTHON_PATH=$python_path" \
      -DFETCHCONTENT_BASE_DIR=/workspace/vllm/.deps \
      -DCMAKE_JOB_POOL_COMPILE:STRING=compile \
      -DCMAKE_JOB_POOLS:STRING=compile=${VLLM_COMPILE_JOBS} \
      -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc \
      -DNVCC_THREADS=${VLLM_NVCC_THREADS}; do \
      if [ "$attempt" -ge 5 ]; then exit 1; fi; \
      echo "cmake configure attempt $attempt failed; retrying in 30s"; \
      attempt=$((attempt + 1)); sleep 30; \
    done; \
    cmake --build /tmp/vllm-native -j=${VLLM_COMPILE_JOBS} \
      --target _C_stable_libtorch _moe_C_stable_libtorch; \
    cmake --install /tmp/vllm-native --prefix /opt/vllm-native --component _C_stable_libtorch; \
    cmake --install /tmp/vllm-native --prefix /opt/vllm-native --component _moe_C_stable_libtorch; \
    test -f /opt/vllm-native/vllm/_C_stable_libtorch.abi3.so; \
    test -f /opt/vllm-native/vllm/_moe_C_stable_libtorch.abi3.so

# -----------------------------------------------------------------------------
# Stage 2b: Build patched NCCL 2.30.7 for SM121
# -----------------------------------------------------------------------------
FROM docker.io/vllm/vllm-openai@sha256:3cf14c52765a0f0c2f09035e05fa79e1e4b2f9788b64afa90fa41c1ff12d29cf AS nccl-builder

USER root

ENV CUDA_HOME=/usr/local/cuda \
    CUDA_VERSION=13.5.0 \
    NV_CUDA_CUDART_VERSION=13.5.37-1 \
    NV_CUDA_LIB_VERSION=13.5.0-1 \
    NV_LIBCUBLAS_VERSION=13.10.0.20-1 \
    PATH=/usr/local/cuda-13.5/bin:/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
    LD_LIBRARY_PATH=/usr/local/cuda-13.5/targets/sbsa-linux/lib:/usr/local/cuda/targets/sbsa-linux/lib:/usr/local/cuda/lib64

COPY build/install-cuda-13-5 /tmp/install-cuda-13-5
RUN --mount=type=bind,from=fetch,source=/work/cuda-debs,target=/tmp/cuda-debs \
    sh /tmp/install-cuda-13-5 && rm /tmp/install-cuda-13-5

ARG NCCL_UPSTREAM
ARG NCCL_REV
ARG NCCL_COMPILE_JOBS=2

COPY --from=fetch /work/spark-ernie55/patches/nccl/ /tmp/patches/nccl/

RUN apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/*

RUN set -eux; \
    mkdir -p /workspace/nccl; \
    git -C /workspace/nccl init; \
    git -C /workspace/nccl remote add origin "${NCCL_UPSTREAM}"; \
    git -C /workspace/nccl fetch --depth 1 origin "${NCCL_REV}"; \
    git -C /workspace/nccl checkout FETCH_HEAD; \
    for p in /tmp/patches/nccl/*.patch; do git -C /workspace/nccl apply "$p"; done; \
    make -C /workspace/nccl -j${NCCL_COMPILE_JOBS} src.build \
      CUDA_HOME=/usr/local/cuda \
      NVCC_GENCODE="-gencode=arch=compute_121,code=sm_121"; \
    mkdir -p /opt/nccl; \
    cp -L /workspace/nccl/build/lib/libnccl.so.2 /opt/nccl/libnccl.so.2; \
    sha256sum /opt/nccl/libnccl.so.2 | cut -d" " -f1 > /opt/nccl/libnccl.so.2.sha256

# -----------------------------------------------------------------------------
# Stage 2c: Build patched TileLang 0.1.15 and DeepSeek TileKernels 2.0.0 wheels
# -----------------------------------------------------------------------------
FROM docker.io/vllm/vllm-openai@sha256:3cf14c52765a0f0c2f09035e05fa79e1e4b2f9788b64afa90fa41c1ff12d29cf AS tilelang-builder

USER root

ENV CUDA_HOME=/usr/local/cuda \
    CUDA_VERSION=13.5.0 \
    NV_CUDA_CUDART_VERSION=13.5.37-1 \
    NV_CUDA_LIB_VERSION=13.5.0-1 \
    NV_LIBCUBLAS_VERSION=13.10.0.20-1 \
    PATH=/usr/local/cuda-13.5/bin:/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
    LD_LIBRARY_PATH=/usr/local/cuda-13.5/targets/sbsa-linux/lib:/usr/local/cuda/targets/sbsa-linux/lib:/usr/local/cuda/lib64

COPY build/install-cuda-13-5 /tmp/install-cuda-13-5
RUN --mount=type=bind,from=fetch,source=/work/cuda-debs,target=/tmp/cuda-debs \
    sh /tmp/install-cuda-13-5 && rm /tmp/install-cuda-13-5

ARG TILELANG_UPSTREAM
ARG TILELANG_REV
ARG TILE_KERNELS_UPSTREAM
ARG TILE_KERNELS_REV
ARG TILE_KERNELS_VERSION
ARG TILELANG_COMPILE_JOBS=2

COPY --from=fetch /work/spark-ernie55/patches/tilelang/ /tmp/patches/tilelang/
COPY --from=fetch /work/spark-ernie55/patches/tile_kernels/ /tmp/patches/tile_kernels/

RUN apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
      cmake git \
    && rm -rf /var/lib/apt/lists/*

RUN set -eux; \
    mkdir -p /workspace/tilelang /workspace/tile_kernels; \
    git -C /workspace/tilelang init; \
    git -C /workspace/tilelang remote add origin "${TILELANG_UPSTREAM}"; \
    git -C /workspace/tilelang fetch --depth 1 origin "${TILELANG_REV}"; \
    git -C /workspace/tilelang checkout FETCH_HEAD; \
    git -C /workspace/tilelang submodule update --init --recursive --depth 1 \
      || git -C /workspace/tilelang submodule update --init --recursive; \
    for p in /tmp/patches/tilelang/*.patch; do git -C /workspace/tilelang apply "$p"; done; \
    git -C /workspace/tile_kernels init; \
    git -C /workspace/tile_kernels remote add origin "${TILE_KERNELS_UPSTREAM}"; \
    git -C /workspace/tile_kernels fetch --depth 1 origin "${TILE_KERNELS_REV}"; \
    git -C /workspace/tile_kernels checkout FETCH_HEAD; \
    for p in /tmp/patches/tile_kernels/*.patch; do git -C /workspace/tile_kernels apply "$p"; done

RUN set -eux; \
    z3=$(python3 -c 'import importlib.metadata as m; print(m.version("z3-solver"))'); \
    printf 'z3-solver==%s\n' "$z3" > /tmp/tilelang-build-constraints.txt; \
    export PIP_CONSTRAINT=/tmp/tilelang-build-constraints.txt; \
    export PIP_BUILD_CONSTRAINT=/tmp/tilelang-build-constraints.txt; \
    CMAKE_BUILD_PARALLEL_LEVEL=${TILELANG_COMPILE_JOBS} \
    CMAKE_ARGS="-DUSE_CUDA=ON -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc" \
    NO_VERSION_LABEL=1 \
      python3 -m pip wheel --no-cache-dir --no-deps --wheel-dir /opt/tilelang \
        /workspace/tilelang; \
    SETUPTOOLS_SCM_PRETEND_VERSION_FOR_TILE_KERNELS=${TILE_KERNELS_VERSION} \
      python3 -m pip wheel --no-cache-dir --no-deps --wheel-dir /opt/tilelang \
        /workspace/tile_kernels; \
    ls /opt/tilelang/tilelang-*.whl /opt/tilelang/tile_kernels-*.whl

# -----------------------------------------------------------------------------
# Stage 2d: Build patched sparknet (dgx-spark-networking 0.5.0) wheel
# -----------------------------------------------------------------------------
FROM docker.io/vllm/vllm-openai@sha256:3cf14c52765a0f0c2f09035e05fa79e1e4b2f9788b64afa90fa41c1ff12d29cf AS sparknet-builder

USER root

ENV CUDA_HOME=/usr/local/cuda \
    CUDA_VERSION=13.5.0 \
    NV_CUDA_CUDART_VERSION=13.5.37-1 \
    NV_CUDA_LIB_VERSION=13.5.0-1 \
    NV_LIBCUBLAS_VERSION=13.10.0.20-1 \
    PATH=/usr/local/cuda-13.5/bin:/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
    LD_LIBRARY_PATH=/usr/local/cuda-13.5/targets/sbsa-linux/lib:/usr/local/cuda/targets/sbsa-linux/lib:/usr/local/cuda/lib64

COPY build/install-cuda-13-5 /tmp/install-cuda-13-5
RUN --mount=type=bind,from=fetch,source=/work/cuda-debs,target=/tmp/cuda-debs \
    sh /tmp/install-cuda-13-5 && rm /tmp/install-cuda-13-5

ARG SPARKNET_UPSTREAM
ARG SPARKNET_REV

COPY --from=fetch /work/spark-ernie55/patches/sparknet/ /tmp/patches/sparknet/

RUN apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/*

RUN set -eux; \
    mkdir -p /workspace/sparknet; \
    git -C /workspace/sparknet init; \
    git -C /workspace/sparknet remote add origin "${SPARKNET_UPSTREAM}"; \
    git -C /workspace/sparknet fetch --depth 1 origin "${SPARKNET_REV}"; \
    git -C /workspace/sparknet checkout FETCH_HEAD; \
    for p in /tmp/patches/sparknet/*.patch; do git -C /workspace/sparknet apply "$p"; done; \
    python3 -m pip wheel --no-cache-dir --no-deps --wheel-dir /opt/sparknet /workspace/sparknet; \
    ls /opt/sparknet/dgx_spark_networking-*.whl

# ── fetch-m5nano: the creator's build context (csrc/, overlay/, patches/) ──────────────────────────────────────────────────
FROM docker.io/vllm/vllm-openai@sha256:3cf14c52765a0f0c2f09035e05fa79e1e4b2f9788b64afa90fa41c1ff12d29cf AS fetch-m5nano

USER root
ENV PYTHONDONTWRITEBYTECODE=1
RUN apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends ca-certificates git \
    && rm -rf /var/lib/apt/lists/*

ARG SPARK_M5NANO_UPSTREAM
ARG SPARK_M5NANO_REVISION
ARG M5NANO_VLLM_REV
COPY --from=fetch /work/spark-ernie55/overlay/VLLM_REV /tmp/ernie-vllm-rev
RUN set -eux; \
    git init --quiet /work/spark-m5nano; \
    cd /work/spark-m5nano; \
    git remote add origin "$SPARK_M5NANO_UPSTREAM"; \
    git fetch --quiet --depth 1 --no-tags origin "$SPARK_M5NANO_REVISION"; \
    git checkout --quiet --detach FETCH_HEAD; \
    test "$(git rev-parse HEAD)" = "$SPARK_M5NANO_REVISION"; \
    test -z "$(git status --porcelain --untracked-files=all)"; \
    test "$(tr -d '[:space:]' < overlay/VLLM_REV)" = "$M5NANO_VLLM_REV"; \
    test "$(tr -d '[:space:]' < /tmp/ernie-vllm-rev)" = "$(printf '%s' "$M5NANO_VLLM_REV" | cut -d- -f1)"; \
    rm -f /tmp/ernie-vllm-rev

# -----------------------------------------------------------------------------
# spark-m5nano stage 1: sparknet v0.9.4 wheel (the creator builds it FROM its ERNIE image; the wheel is pure Python, so it builds on the base)
# -----------------------------------------------------------------------------
FROM docker.io/vllm/vllm-openai@sha256:3cf14c52765a0f0c2f09035e05fa79e1e4b2f9788b64afa90fa41c1ff12d29cf AS m5nano-sparknet-builder

ARG M5NANO_SPARKNET_UPSTREAM
ARG M5NANO_SPARKNET_REV

USER root

COPY --from=fetch-m5nano /work/spark-m5nano/patches/sparknet-v0.9.4-multicta.patch /tmp/sparknet-v0.9.4-multicta.patch

RUN apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/*

RUN set -eux; \
    mkdir -p /workspace/sparknet; \
    git -C /workspace/sparknet init; \
    git -C /workspace/sparknet remote add origin "${M5NANO_SPARKNET_UPSTREAM}"; \
    git -C /workspace/sparknet fetch --depth 1 origin "${M5NANO_SPARKNET_REV}"; \
    git -C /workspace/sparknet checkout FETCH_HEAD; \
    git -C /workspace/sparknet apply --check /tmp/sparknet-v0.9.4-multicta.patch; \
    git -C /workspace/sparknet apply /tmp/sparknet-v0.9.4-multicta.patch; \
    python3 -m pip wheel --no-cache-dir --no-deps --wheel-dir /opt/sparknet-wheel /workspace/sparknet; \
    ls /opt/sparknet-wheel/dgx_spark_networking-*.whl

# -----------------------------------------------------------------------------
# Stage 3: Final ERNIE 5.5 Runtime
# -----------------------------------------------------------------------------
FROM docker.io/vllm/vllm-openai@sha256:3cf14c52765a0f0c2f09035e05fa79e1e4b2f9788b64afa90fa41c1ff12d29cf AS runtime

USER root

ENV CUDA_HOME=/usr/local/cuda \
    CUDA_VERSION=13.5.0 \
    NV_CUDA_CUDART_VERSION=13.5.37-1 \
    NV_CUDA_LIB_VERSION=13.5.0-1 \
    NV_LIBCUBLAS_VERSION=13.10.0.20-1 \
    PATH=/usr/local/cuda-13.5/bin:/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
    LD_LIBRARY_PATH=/usr/local/cuda-13.5/targets/sbsa-linux/lib:/usr/local/cuda/targets/sbsa-linux/lib:/usr/local/cuda/lib64

COPY build/install-cuda-13-5 /tmp/install-cuda-13-5
RUN --mount=type=bind,from=fetch,source=/work/cuda-debs,target=/tmp/cuda-debs \
    sh /tmp/install-cuda-13-5 && rm /tmp/install-cuda-13-5

ARG VLLM_UPSTREAM
ARG VLLM_BASE_REV
ARG VLLM_REV=8f3312602
ARG NCCL_VERSION_CODE
ARG TILELANG_VERSION
ARG TILE_KERNELS_VERSION
ARG SPARKNET_VERSION
ARG B12X_VERSION

ENV VLLM_NO_USAGE_STATS=1 \
    DO_NOT_TRACK=1 \
    PYTHONPATH=/opt/spark-ernie55/vllm
# VLLM_NATIVE_CACHE_DIR=/opt/spark-ernie55/native and SPARKNET_ROCE_CACHE_DIR=/opt/sparknet/roce, the release's other two ENV
# values, are set where they are read: on the prebuild RUN below and in the recipe's environment (an ENV line here would trip the
# writable-state check, which cannot tell a prebuilt helper directory from state).

LABEL org.opencontainers.image.source="https://github.com/lastingchild/spark-ernie55" \
      local.ernie.vllm.base="${VLLM_BASE_REV}" \
      local.ernie.vllm.revision="${VLLM_REV}" \
      local.ernie.cuda.version="13.5.37" \
      local.ernie.tilelang.version="${TILELANG_VERSION}" \
      local.ernie.tile_kernels.version="${TILE_KERNELS_VERSION}" \
      local.ernie.sparknet.version="${SPARKNET_VERSION}"

USER root

RUN apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
      git liburing-dev liburing2 pkg-config \
    && rm -rf /var/lib/apt/lists/*

# Populate base vLLM source tree + prebuilt base extensions + rebuilt SM121 extensions
RUN set -eux; \
    mkdir -p /opt/spark-ernie55/vllm; \
    git -C /opt/spark-ernie55/vllm init; \
    git -C /opt/spark-ernie55/vllm remote add origin "${VLLM_UPSTREAM}"; \
    git -C /opt/spark-ernie55/vllm fetch --depth 1 origin "${VLLM_BASE_REV}"; \
    git -C /opt/spark-ernie55/vllm checkout FETCH_HEAD; \
    rm -rf /opt/spark-ernie55/vllm/.git; \
    installed=$(python3 -c 'from pathlib import Path; import sys; sys.path = [p for p in sys.path if "/opt/spark-ernie55" not in p]; import vllm; print(Path(vllm.__file__).parent)'); \
    cp -a --no-clobber "$installed"/. /opt/spark-ernie55/vllm/vllm/

COPY --from=vllm-native-builder \
  /opt/vllm-native/vllm/_C_stable_libtorch.abi3.so \
  /opt/spark-ernie55/vllm/vllm/_C_stable_libtorch.abi3.so
COPY --from=vllm-native-builder \
  /opt/vllm-native/vllm/_moe_C_stable_libtorch.abi3.so \
  /opt/spark-ernie55/vllm/vllm/_moe_C_stable_libtorch.abi3.so

# Install patched SM121 NCCL 2.30.7
COPY --from=nccl-builder /opt/nccl/ /opt/spark-ernie55/nccl/
RUN set -eux; \
    target=/usr/local/lib/python3.12/dist-packages/nvidia/nccl/lib/libnccl.so.2; \
    test -f "$target"; \
    install -m 0755 /opt/spark-ernie55/nccl/libnccl.so.2 "$target"; \
    rm /opt/spark-ernie55/nccl/libnccl.so.2

# Install hash-locked CuTe DSL 4.7.1 wheels and re-wire CUDA 13.5 symlinks
COPY --from=fetch /work/spark-ernie55/requirements/cutlass-dsl-aarch64.txt /tmp/cutlass-dsl-aarch64.txt
RUN set -eux; \
    python3 -m pip install --no-cache-dir --no-deps --force-reinstall --require-hashes \
      -r /tmp/cutlass-dsl-aarch64.txt; \
    rm -f /tmp/cutlass-dsl-aarch64.txt; \
    /usr/local/sbin/spark-wire-cuda-13-5

# Install patched TileLang, TileKernels, and sparknet wheels
RUN --mount=type=bind,from=tilelang-builder,source=/opt/tilelang,target=/tmp/tilelang-wheels \
    python3 -m pip install --no-cache-dir --no-deps --force-reinstall \
      /tmp/tilelang-wheels/tilelang-*.whl /tmp/tilelang-wheels/tile_kernels-*.whl

RUN --mount=type=bind,from=sparknet-builder,source=/opt/sparknet,target=/tmp/sparknet-wheels \
    python3 -m pip install --no-cache-dir --no-deps \
      /tmp/sparknet-wheels/dgx_spark_networking-*.whl

# Patch FlashInfer SM120 sparse MLA decode launchers (launch num_splits_eff instead of full num_splits,
# and pin online-softmax global_sum FMA order for bit-exact parity with stock CUDA 13.0 cubins)
# and rebuild the prebuilt SM121 JIT-cache .so offline.
COPY --from=fetch /work/spark-ernie55/patches/flashinfer/ /tmp/patches/flashinfer/
COPY build/build-flashinfer-sparse-mla /tmp/build-flashinfer-sparse-mla
RUN sh /tmp/build-flashinfer-sparse-mla && rm /tmp/build-flashinfer-sparse-mla

# Apply ERNIE 5.5 vLLM Python overlay (placed last for fast incremental rebuilds)
COPY --from=fetch /work/spark-ernie55/overlay/vllm/ /opt/spark-ernie55/vllm/vllm/
COPY --from=fetch /work/spark-ernie55/overlay/requirements/cuda.txt /opt/spark-ernie55/vllm/requirements/cuda.txt
COPY --from=fetch /work/spark-ernie55/overlay/deleted.txt /tmp/vllm-deleted.txt
RUN set -eux; \
    while read -r rel; do \
      [ -n "$rel" ] || continue; \
      rm -f "/opt/spark-ernie55/vllm/vllm/$rel"; \
    done < /tmp/vllm-deleted.txt; \
    rm -f /tmp/vllm-deleted.txt

# Prebuild native helpers (io_uring direct_io + sparknet RoCE proxy) and verify runtime
COPY build/check-runtime.py /tmp/check-runtime.py
RUN LIBRARY_PATH=/usr/local/cuda/lib64/stubs \
    NCCL_VERSION_CODE=${NCCL_VERSION_CODE} \
    TILELANG_VERSION=${TILELANG_VERSION} \
    TILE_KERNELS_VERSION=${TILE_KERNELS_VERSION} \
    SPARKNET_VERSION=${SPARKNET_VERSION} \
    VLLM_NATIVE_CACHE_DIR=/opt/spark-ernie55/native \
    SPARKNET_ROCE_CACHE_DIR=/opt/sparknet/roce \
    python3 /tmp/check-runtime.py \
 && rm /tmp/check-runtime.py

# -----------------------------------------------------------------------------
# spark-m5nano stage 2: the m5nano runtime on the ERNIE build (the creator's second stage, `FROM spark-ernie55:8f3312602`, continues
# the runtime stage above: a stage cannot start from another stage under the platform's build policy)
# -----------------------------------------------------------------------------
ARG M5NANO_VLLM_REV
ARG M5NANO_SPARKNET_REV
ARG M5NANO_SPARKNET_VERSION
ARG M5NANO_MISTRAL_COMMON_VERSION

LABEL local.m5nano.vllm.revision="${M5NANO_VLLM_REV}" \
      local.m5nano.sparknet.version="${M5NANO_SPARKNET_VERSION}" \
      local.m5nano.sparknet.rev="${M5NANO_SPARKNET_REV}" \
      local.m5nano.mistral_common.version="${M5NANO_MISTRAL_COMMON_VERSION}"

# Upgrade sparknet to v0.9.4 and clear the proxy cache of the older one (the verification below precompiles the new proxy into
# SPARKNET_ROCE_CACHE_DIR; the release sets that and VLLM_NATIVE_CACHE_DIR as image ENV, here they are set where they are read)
RUN --mount=type=bind,from=m5nano-sparknet-builder,source=/opt/sparknet-wheel,target=/tmp/sparknet-wheels \
    set -eux; \
    rm -rf /opt/sparknet/roce/*; \
    python3 -m pip install --no-cache-dir --no-deps --force-reinstall \
      /tmp/sparknet-wheels/dgx_spark_networking-*.whl

# Install mistral-common 2.0.0rc1 (all runtime dependencies are already satisfied in the base build), hash-locked
COPY requirements.lock /tmp/requirements.lock
RUN python3 -m pip install --no-cache-dir --no-deps --require-hashes --only-binary=:all: -r /tmp/requirements.lock \
 && rm /tmp/requirements.lock

# Compile AOT SM121 native CUDA custom ops (`m5nano_sm121_ops.so`) for compute_121a / sm_121a
COPY --from=fetch-m5nano /work/spark-m5nano/csrc/ /opt/spark-m5nano/csrc/
RUN LIBRARY_PATH=/usr/local/cuda/lib64/stubs \
    python3 /opt/spark-m5nano/csrc/build_ops.py \
      /opt/spark-m5nano/csrc/m5nano_sm121_ops.cu \
      /opt/spark-ernie55/native/m5nano_sm121_ops.so

# Apply Mistral Large 5 vLLM Python overlay (kept last for instant incremental rebuilds)
COPY --from=fetch-m5nano /work/spark-m5nano/overlay/vllm/ /opt/spark-ernie55/vllm/vllm/
COPY --from=fetch-m5nano /work/spark-m5nano/overlay/VLLM_REV /opt/spark-ernie55/vllm/VLLM_REV

# Prebuild sparknet v0.9.4 RoCE proxy and verify all native ops, tokenizers, and vLLM registries
COPY build/verify-m5nano.py /tmp/verify-m5nano.py
RUN LIBRARY_PATH=/usr/local/cuda/lib64/stubs \
    LD_LIBRARY_PATH=/usr/local/cuda/lib64/stubs:${LD_LIBRARY_PATH:-} \
    SPARKNET_VERSION=${M5NANO_SPARKNET_VERSION} \
    MISTRAL_COMMON_VERSION=${M5NANO_MISTRAL_COMMON_VERSION} \
    VLLM_NATIVE_CACHE_DIR=/opt/spark-ernie55/native \
    SPARKNET_ROCE_CACHE_DIR=/opt/sparknet/roce \
    python3 /tmp/verify-m5nano.py \
 && rm /tmp/verify-m5nano.py

# ── ours ──────────────────────────────────────────────────────────────────────────────────────────────────────────────
# Build-time sm_121 kernel scan (scan-sm121.py: cubins sm_121[af] / sm_120[f], PTX not arch-specific and <= 121, or sm_121a; every file with
# device code needs a loadable image; each file's listing is echoed). Covered: the two vLLM native extensions, the patched NCCL and the
# patched FlashInfer SM120 sparse MLA module the ERNIE build compiles, and the m5nano ops library, each required to carry a loadable image.
# Not covered: the base image's other kernels (FlashInfer, DeepGEMM, Triton kernels), which the creator serves as the base image publishes
# them, and TileLang kernels, which compile at run time.
COPY scan-sm121.py /opt/scan-sm121.py
RUN python3 /opt/scan-sm121.py \
      --require /opt/spark-ernie55/vllm/vllm/_C_stable_libtorch.abi3.so \
      --require /opt/spark-ernie55/vllm/vllm/_moe_C_stable_libtorch.abi3.so \
      --require /usr/local/lib/python3.12/dist-packages/nvidia/nccl/lib/libnccl.so.2 \
      --require /usr/local/lib/python3.12/dist-packages/flashinfer_jit_cache/jit_cache/sparse_mla_sm120/sparse_mla_sm120.so \
      --require /opt/spark-ernie55/native/m5nano_sm121_ops.so \
 && rm /opt/scan-sm121.py

COPY cap-vllm-media.py /tmp/cap-vllm-media.py
RUN python3 /tmp/cap-vllm-media.py && rm /tmp/cap-vllm-media.py

COPY --chmod=0755 vllm-wrapper.py /opt/vonk/bin/vllm
COPY peer_watch.py /opt/vonk/bin/peer_watch.py
COPY LICENSE /opt/vonk/LICENSE.upstream
COPY LICENSE-APACHE-2.0 /opt/vonk/LICENSE-APACHE-2.0.upstream
COPY NOTICE /opt/vonk/NOTICE.upstream

# The release builds and serves as root; its native helpers are linked into mkstemp files (0711), which a non-root dlopen
# cannot read, so the runtime user gets read access to them.
RUN chmod -R a+rX /opt/vonk /opt/spark-ernie55/native /opt/sparknet/roce \
 && if ! getent group 10001 >/dev/null; then groupadd --gid 10001 vonk; fi \
 && if ! getent passwd 10001 >/dev/null; then useradd --uid 10001 --gid 10001 --home-dir /outputs/cache/home --no-create-home --shell /usr/sbin/nologin vonk; fi \
 && install --directory --owner=10001 --group=10001 /outputs /outputs/cache

ENV HOME=/outputs/cache/home

WORKDIR /tmp
USER 10001:10001
ENTRYPOINT []

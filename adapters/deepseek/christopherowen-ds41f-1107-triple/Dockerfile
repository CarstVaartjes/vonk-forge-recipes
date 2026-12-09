# christopherowen/spark-ds41f release spark-ds41f-1209 (dd8841721b1d2f1eab130fed662d130ac3878d9c) on one to eight DGX Sparks: every shape
# of the release runs this one image.
# The creator publishes no image: `bin/spark build prepare` clones and patches every upstream on the host and `bin/spark build image` hands
# docker/Dockerfile the exported contexts. This file is that build, from source, converted to the platform's static build policy and otherwise
# the release's Dockerfile on its canonical path (the lock lists spark_ds41 and vLLM's prebuilt native extensions):
#   * a `fetch` stage clones spark-ds41f at the release commit and runs its own spark_ds41f.build preparation against its own
#     upstreams.lock.json (each upstream at its pinned commit, its patch series applied with git am, the patch-set fingerprint, patch head and
#     tree checked against the source manifest), and its exports replace the named build contexts;
#   * every FROM is the literal digest of the lock's vllm_base_image (cu135-nightly: CUDA 13.5, PyTorch 2.16, Python 3.14). The lock lists
#     no CUDA toolkit and no torch wheel set, so every stage the release starts from ${CUDA_STAGE} starts from that base. The release's
#     image is the stage chain runtime-core-canonical, runtime-tilelang, runtime-tilelang-sparknet, which is one stage here with the same
#     instructions in the same order; the vLLM native, CUTLASS, CUDA 13.5 and torch stages of its older locks are not built;
#   * every heredoc body is a file under build/ (byte for byte), run as `python3 /tmp/<file>`;
#   * the build contexts became COPY --from=fetch, and the builder stages' wheels are bind-mounted as the release mounts them;
#   * image labels the release passes as build arguments are not set; the release's lock is copied to /opt/spark-ds41f instead, and the
#     build arguments its checks read come from the lock (ds41f-prepare --versions);
#   * compile job counts are lowered for the hosted builder (4 vCPUs, 15 GiB of RAM); architecture flags are unchanged (NCCL compute_121);
#   * the non-root user, the /opt/vonk/bin/vllm wrapper, ENTRYPOINT [] and the build-time sm_121 kernel scan are ours.
#   * so is read access for that user to the prebuilt native helpers: the release builds and serves as root, and spark_ds41's
#     expert_slots build links into a mkstemp file, which leaves its helper 0711 (a non-root dlopen fails with EACCES).

ARG BASE_IMAGE=docker.io/vllm/vllm-openai@sha256:9e55ab450cb96488964eff0dbfbe366675e5a93599e54950e408f3209e13005d
ARG SPARK_DS41F_UPSTREAM=https://github.com/christopherowen/spark-ds41f
ARG SPARK_DS41F_REVISION=dd8841721b1d2f1eab130fed662d130ac3878d9c
# Compile parallelism: the release sizes jobs from MemAvailable. The hosted builder has 4 vCPUs and 15 GiB of RAM plus swap, so 2.
ARG NCCL_COMPILE_JOBS=2
ARG TILELANG_COMPILE_JOBS=2

# ── fetch: spark-ds41f's own build preparation at the release commit ───────────────────────────────
FROM docker.io/vllm/vllm-openai@sha256:9e55ab450cb96488964eff0dbfbe366675e5a93599e54950e408f3209e13005d AS fetch

USER root
ENV PYTHONDONTWRITEBYTECODE=1
RUN apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends ca-certificates git \
    && rm -rf /var/lib/apt/lists/*

ARG BASE_IMAGE
ARG SPARK_DS41F_UPSTREAM
ARG SPARK_DS41F_REVISION
RUN set -eux; \
    git init --quiet /work/spark-ds41f; \
    cd /work/spark-ds41f; \
    git remote add origin "$SPARK_DS41F_UPSTREAM"; \
    git fetch --quiet --depth 1 --no-tags origin "$SPARK_DS41F_REVISION"; \
    git checkout --quiet --detach FETCH_HEAD; \
    test "$(git rev-parse HEAD)" = "$SPARK_DS41F_REVISION"; \
    test -z "$(git status --porcelain --untracked-files=all)"

# Drives spark-ds41f's spark_ds41f.build functions; the only thing it substitutes is configuration(), which would otherwise need a site
# node map, with the release's lock and its tp3-triangle-4k shape.
COPY --chmod=0755 build/ds41f-prepare /usr/local/bin/ds41f-prepare
RUN ds41f-prepare --check-pins

# One layer per part, so a network failure repeats only that part; `--all` then reuses every verified part, exports the contexts (spark_ds41
# is the release's own packages/spark_ds41), lists the vLLM deletions and checks everything again (build_problems).
RUN ds41f-prepare --only vllm
RUN ds41f-prepare --only nccl
RUN ds41f-prepare --only tilelang
RUN ds41f-prepare --only tile_kernels
RUN ds41f-prepare --only sparknet
RUN set -eux; \
    ds41f-prepare --all; \
    mv "$(ds41f-prepare --directory)" /work/build; \
    mkdir -p /work/out; \
    ds41f-prepare --versions > /work/out/versions.env; \
    cat /work/out/versions.env

# NCCL 2.32.3 (the base image's nvidia-nccl-cu13 wheel), rebuilt from the
# pinned release tag with the release's NCCL series for SM121 only. The runtime
# stage replaces the wheel's libnccl.so.2 with it.
FROM docker.io/vllm/vllm-openai@sha256:9e55ab450cb96488964eff0dbfbe366675e5a93599e54950e408f3209e13005d AS nccl-builder
USER root

COPY --from=fetch /work/build/context/nccl-source/ /workspace/nccl/
ARG NCCL_COMPILE_JOBS
RUN set -eux; \
    make -C /workspace/nccl -j${NCCL_COMPILE_JOBS} src.build \
      CUDA_HOME=/usr/local/cuda \
      NVCC_GENCODE="-gencode=arch=compute_121,code=sm_121"; \
    mkdir -p /opt/nccl; \
    cp -L /workspace/nccl/build/lib/libnccl.so.2 /opt/nccl/libnccl.so.2; \
    sha256sum /opt/nccl/libnccl.so.2 | cut -d" " -f1 > /opt/nccl/libnccl.so.2.sha256

# TileLang 0.1.16 from tile-ai/tilelang with the release's TileLang series and its
# pinned submodules, and DeepSeek's TileKernels, as wheels for the TileLang kernel
# backend. TileLang's CUDA stubs leave kernel compilation to run time, so no
# GPU architecture is fixed here. The isolated build environment is held to
# the base image's z3-solver, which TileLang links and loads at run time.
# TileKernels takes its version from setuptools-scm, which an export without
# Git metadata cannot supply.
FROM docker.io/vllm/vllm-openai@sha256:9e55ab450cb96488964eff0dbfbe366675e5a93599e54950e408f3209e13005d AS tilelang-builder
USER root

COPY --from=fetch /work/build/context/tilelang-source/ /workspace/tilelang/
COPY --from=fetch /work/build/context/tile_kernels-source/ /workspace/tile_kernels/
ARG TILELANG_COMPILE_JOBS
COPY --from=fetch /work/out/versions.env /tmp/versions.env
RUN set -eux; \
    . /tmp/versions.env; \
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

# sparknet (christopherowen/dgx-spark-networking) 0.6.0 with the release's two
# patches: one-shot RoCE collectives, PP P2P transport, and event-driven C proxy
# for DGX Spark.
FROM docker.io/vllm/vllm-openai@sha256:9e55ab450cb96488964eff0dbfbe366675e5a93599e54950e408f3209e13005d AS sparknet-builder
USER root

COPY --from=fetch /work/build/context/sparknet-source/ /workspace/sparknet/
RUN python3 -m pip wheel --no-cache-dir --no-deps --wheel-dir /opt/sparknet /workspace/sparknet && \
    ls /opt/sparknet/dgx_spark_networking-*.whl

# spark_ds41: standalone Spark DS4.1 runtime package (TileLang kernels, DSpark,
# direct io_uring loader, O13 pool, display carve-out, sampler/spec-decode).
FROM docker.io/vllm/vllm-openai@sha256:9e55ab450cb96488964eff0dbfbe366675e5a93599e54950e408f3209e13005d AS spark-ds41-builder
USER root

COPY --from=fetch /work/build/context/spark_ds41-source/ /workspace/spark_ds41/
RUN python3 -m pip wheel --no-cache-dir --no-deps --wheel-dir /opt/spark_ds41 /workspace/spark_ds41 && \
    ls /opt/spark_ds41/spark_ds41-*.whl

# Canonical vLLM nightly base (native CUDA 13.5, PyTorch 2.16, CuTe DSL 4.8,
# matching prebuilt vLLM C++ extensions) plus thin vLLM seam patches, rebased
# NCCL and the standalone spark_ds41 wheel (the release's runtime-core-canonical).
FROM docker.io/vllm/vllm-openai@sha256:9e55ab450cb96488964eff0dbfbe366675e5a93599e54950e408f3209e13005d AS runtime

ENV VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1

USER root

COPY --from=fetch /work/build/context/vllm-source/ /opt/spark-ds41f/candidate/vllm/
COPY --from=fetch /work/build/context/spark_ds41-source/ /opt/spark-ds41f/candidate/spark_ds41/
COPY --from=nccl-builder /opt/nccl/ /opt/spark-ds41f/nccl/
RUN set -eux; \
    target=$(python3 -c 'from pathlib import Path; import nvidia.nccl; print(Path(nvidia.nccl.__path__[0]) / "lib/libnccl.so.2")'); \
    test -f "$target"; \
    install -m 0755 /opt/spark-ds41f/nccl/libnccl.so.2 "$target"; \
    rm /opt/spark-ds41f/nccl/libnccl.so.2

RUN apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
      liburing-dev liburing2 pkg-config \
    && rm -rf /var/lib/apt/lists/*

COPY --from=fetch /work/build/context/vllm-deletions/deleted.txt /tmp/vllm-deleted.txt
RUN set -eux; \
    installed=$(python3 -c \
      'from pathlib import Path; import vllm; print(Path(vllm.__file__).parent)'); \
    cp -a --no-clobber "$installed"/. /opt/spark-ds41f/candidate/vllm/vllm/; \
    while read -r relative; do \
      [ -n "$relative" ] || continue; \
      rm -f "/opt/spark-ds41f/candidate/vllm/vllm/$relative"; \
      echo "kept deletion: $relative"; \
    done < /tmp/vllm-deleted.txt; \
    rm -f /tmp/vllm-deleted.txt

RUN --mount=type=bind,from=spark-ds41-builder,source=/opt/spark_ds41,target=/tmp/spark-ds41-wheels \
    python3 -m pip install --no-cache-dir --no-deps --force-reinstall \
      /tmp/spark-ds41-wheels/spark_ds41-*.whl

ENV PYTHONPATH=/opt/spark-ds41f/candidate/vllm
# The prebuilt io_uring helpers go to spark_ds41's default prebuilt root, /opt/spark-ds41f/native (no VLLM_NATIVE_CACHE_DIR ENV line: the
# writable-state check cannot tell a build-time cache from state).

# NCCL_VERSION_CODE of the lock's NCCL tag (v2.32.3-1).
ARG NCCL_VERSION_CODE=23203
COPY --from=fetch /work/out/versions.env /tmp/versions.env
COPY build/check-runtime.py /tmp/check-runtime.py
RUN . /tmp/versions.env \
 && LIBRARY_PATH=/usr/local/cuda/lib64/stubs \
    NCCL_VERSION_CODE=${NCCL_VERSION_CODE} \
    SPARK_DS41_VERSION="$SPARK_DS41_VERSION" \
    python3 /tmp/check-runtime.py \
 && rm /tmp/check-runtime.py

COPY build/remove-b12x.py /tmp/remove-b12x.py
RUN python3 /tmp/remove-b12x.py && rm /tmp/remove-b12x.py

# The TileLang kernel backend (the release's runtime-tilelang): the patched TileLang
# replaces the base image's tilelang, and TileKernels is added, both without
# dependencies. Every requirement must already hold; no shared package moves
# back to suit one consumer (docs/upstreams.md).

ENV TORCH_DISABLE_NATIVE_JIT=1

RUN --mount=type=bind,from=tilelang-builder,source=/opt/tilelang,target=/tmp/tilelang-wheels \
    python3 -m pip install --no-cache-dir --no-deps --force-reinstall \
      /tmp/tilelang-wheels/tilelang-*.whl /tmp/tilelang-wheels/tile_kernels-*.whl
COPY build/check-tilelang.py /tmp/check-tilelang.py
RUN --mount=type=bind,from=tilelang-builder,source=/opt/tilelang,target=/tmp/tilelang-wheels \
    . /tmp/versions.env \
 && TILELANG_VERSION="$TILELANG_VERSION" TILE_KERNELS_VERSION="$TILE_KERNELS_VERSION" python3 /tmp/check-tilelang.py \
 && rm /tmp/check-tilelang.py

# The TileLang runtime with sparknet's collectives (the release's runtime-tilelang-sparknet). The proxy is built here, into
# /opt/sparknet/roce, so no compiler runs when serving starts; the one-shot kernels compile on a node's first prepare into the TileLang
# cache. The recipe's environment names the same directory (an ENV line here would trip the writable-state check, which cannot tell a
# built cache from state).
RUN --mount=type=bind,from=sparknet-builder,source=/opt/sparknet,target=/tmp/sparknet-wheels \
    python3 -m pip install --no-cache-dir --no-deps /tmp/sparknet-wheels/dgx_spark_networking-*.whl
COPY build/check-sparknet.py /tmp/check-sparknet.py
RUN . /tmp/versions.env \
 && SPARKNET_ROCE_CACHE_DIR=/opt/sparknet/roce SPARKNET_VERSION="$SPARKNET_VERSION" python3 /tmp/check-sparknet.py \
 && rm /tmp/check-sparknet.py /tmp/versions.env

LABEL org.opencontainers.image.source="https://github.com/christopherowen/spark-ds41f" \
      org.opencontainers.image.revision="dd8841721b1d2f1eab130fed662d130ac3878d9c" \
      org.opencontainers.image.licenses="Apache-2.0" \
      ai.vonkforge.runtime-interface="v1"

# The release's upstream lock, for the record of what was built.
COPY --from=fetch /work/spark-ds41f/upstreams.lock.json /opt/spark-ds41f/upstreams.lock.json
COPY --from=fetch /work/spark-ds41f/LICENSE /opt/spark-ds41f/LICENSE

# Build-time sm_121 kernel scan (scan-sm121.py: cubins sm_121[af] / sm_120[f], PTX not arch-specific and <= 121, or sm_121a; every file with
# device code needs a loadable image; each file's listing is echoed). Covered: the patched NCCL this build compiles, required to carry a
# loadable image. Not covered: the base image's prebuilt kernels (vLLM's native extensions, FlashInfer, DeepGEMM, FlashMLA, Triton kernels),
# which the creator serves as the base image publishes them, and TileLang kernels, which compile at run time.
COPY scan-sm121.py /opt/scan-sm121.py
RUN set -eux; \
    nccl=$(python3 -c 'from pathlib import Path; import nvidia.nccl; print(Path(nvidia.nccl.__path__[0]) / "lib/libnccl.so.2")'); \
    python3 /opt/scan-sm121.py --require "$nccl"; \
    rm /opt/scan-sm121.py

COPY --chmod=0755 vllm-wrapper.py /opt/vonk/bin/vllm
COPY peer_watch.py /opt/vonk/bin/peer_watch.py
COPY LICENSE /opt/vonk/LICENSE.upstream

RUN chmod -R a+rX /opt/vonk /opt/spark-ds41f/native \
 && if ! getent group 10001 >/dev/null; then groupadd --gid 10001 vonk; fi \
 && if ! getent passwd 10001 >/dev/null; then useradd --uid 10001 --gid 10001 --home-dir /outputs/cache/home --no-create-home --shell /usr/sbin/nologin vonk; fi \
 && install --directory --owner=10001 --group=10001 /outputs /outputs/cache

ENV HOME=/outputs/cache/home

WORKDIR /tmp
USER 10001:10001
# The runtime user must read every prebuilt native helper; prints and fails on any it cannot.
RUN ! find /opt/spark-ds41f/native /opt/sparknet/roce ! -readable -print | grep .
ENTRYPOINT []

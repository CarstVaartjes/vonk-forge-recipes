# tu95/sparking (MIT), v0.4.1: a dsgb10 engine (blaesus/dsgx10 and Picom-code/pico-dgx-ds4 lineage) for DeepSeek-V4.1-Flash-1214 at
# TP=4 on four DGX Sparks: dsgb10_rank with its weight converter and Engram packer, the Rust front end dsfront and the
# checkpoint's vision side-encoder (tools/vision/vision_encoder.py).
# The creator's DEPLOY_AGENT.md installs the prebuilt release bundle ("Zero Compilation"), so this does: the same asset, pinned by the
# sha256 its SHA256SUMS.txt publishes. The binaries link the CUDA 13.5 runtime statically and need libcuda 620 or newer; on a Spark's
# 580 driver the creator loads NVIDIA's user-space cuda-compat-13-5, which the 13.5.1 base image carries (dsgb10-launch
# selects it by the host's driver version).
# The files are laid out as the creator's git checkout (/opt/sparking/engine/server and so on), the first of the two layouts
# engine/server/serve-tp4-ring-cu135.sh knows, because the per-rank service step dsgb10-rank is written for it. That script
# is the bundle's, unchanged (compared below with the vendored copy). Its last step, engine/server/service.sh (an SSH supervisor
# on rank 0 that starts ranks 1-3), is replaced by dsgb10-rank, which starts this container's one rank (and, on rank 0, the vision
# encoder and dsfront). The web console, the hairpin tools and the ring test of the bundle are left out.
# The devel image has the cuobjdump the kernel scan reads the engine with.
FROM nvcr.io/nvidia/cuda:13.5.1-devel-ubuntu24.04@sha256:0272b0308a214c7a8a10f8e99600122d56b65a819eb9c0aad94cafca90f7933e AS release
ARG SPARKING_RELEASE_TAG=v0.4.1
ARG SPARKING_ARCHIVE_SHA256=cd2b4349ad1861559eaa895ed6906e9b8e382e3e771713bb4b91d145b970dc76
RUN apt-get update \
    && apt-get install --no-install-recommends --yes ca-certificates curl python3 \
    && rm -rf /var/lib/apt/lists/*
RUN test "$(uname -m)" = aarch64 \
    && curl -fsSL --retry 3 -o /tmp/sparking.tar.gz \
        "https://github.com/tu95/sparking/releases/download/${SPARKING_RELEASE_TAG}/sparking-${SPARKING_RELEASE_TAG}-aarch64-sm121a-cu135.tar.gz" \
    && echo "${SPARKING_ARCHIVE_SHA256}  /tmp/sparking.tar.gz" | sha256sum -c - \
    && mkdir /bundle \
    && tar -xzf /tmp/sparking.tar.gz -C /bundle --strip-components=1 \
    && rm /tmp/sparking.tar.gz \
    && install -D --mode=0755 /bundle/bin/dsgb10_rank /opt/sparking/engine/build/server/dsgb10_rank \
    && install -D --mode=0755 /bundle/bin/dsw_convert /opt/sparking/engine/build/weights/dsw_convert \
    && install -D --mode=0755 /bundle/bin/engram_pack /opt/sparking/engine/build/engram/engram_pack \
    && install -D --mode=0755 /bundle/bin/dsfront /opt/sparking/frontend/target/release/dsfront \
    && install -D --mode=0755 /bundle/scripts/serve-tp4-ring-cu135.sh /opt/sparking/engine/server/serve-tp4-ring-cu135.sh \
    && install -D --mode=0644 /bundle/scripts/tools/evict_cache.py /opt/sparking/engine/server/tools/evict_cache.py \
    && install -D --mode=0644 /bundle/make_hashmap_stdlib.py /opt/sparking/engine/engram/py/make_hashmap_stdlib.py \
    && install -D --mode=0644 /bundle/tools/stack4/cfmlp_1214_w58_b15.bin /opt/sparking/tools/stack4/cfmlp_1214_w58_b15.bin \
    && install -D --mode=0644 --target-directory=/opt/sparking/tools/vision /bundle/tools/vision/vision_encoder.py /bundle/tools/vision/video_frames.py \
    && install --mode=0644 --target-directory=/opt/sparking /bundle/LICENSE /bundle/NOTICE
COPY engine/server/serve-tp4-ring-cu135.sh /opt/vonk-build/serve-tp4-ring-cu135.sh
RUN cmp /opt/vonk-build/serve-tp4-ring-cu135.sh /opt/sparking/engine/server/serve-tp4-ring-cu135.sh
# Build-time sm_121 kernel scan (rules in docs/recipe-authoring.md).
COPY scan-sm121.py /opt/vonk-build/scan-sm121.py
RUN python3 /opt/vonk-build/scan-sm121.py --require /opt/sparking/engine/build/server/dsgb10_rank

FROM nvcr.io/nvidia/cuda:13.5.1-base-ubuntu24.04@sha256:3ca97b8dafaeb223b037228fa786702255d73436aa60a2e0198b235d237eab94
LABEL org.opencontainers.image.source="https://github.com/tu95/sparking" \
      org.opencontainers.image.revision="eb947764d6a36ea9c5244e6426547f12d99efd21" \
      org.opencontainers.image.licenses="MIT" \
      ai.vonkforge.runtime-interface="v1"
ENV DEBIAN_FRONTEND=noninteractive \
    PIP_DISABLE_PIP_VERSION_CHECK=1
# libibverbs1 and ibverbs-providers: the engine links libibverbs (mlx5 provider for the ConnectX-7 ring). python3 writes the
# Engram hash map and runs the page-cache eviction, the start gate, the peer watchdog and the vision encoder (python3-pip installs its
# locked stack; torch's Triton needs build-essential and python3-dev).
RUN apt-get update \
    && apt-get install --no-install-recommends --yes libibverbs1 ibverbs-providers python3 python3-pip python3-dev build-essential \
    && rm -rf /var/lib/apt/lists/* \
    && test -e /usr/local/cuda/compat/libcuda.so.1 \
    && if ! getent group 10001 >/dev/null; then groupadd --gid 10001 vonk; fi \
    && if ! getent passwd 10001 >/dev/null; then useradd --uid 10001 --gid 10001 --home-dir /outputs/cache/home --no-create-home --shell /usr/sbin/nologin vonk; fi
# The vision encoder's stack (torch with CUDA 13, Pillow, safetensors, numpy and PyAV for video frames), installed from the hash lock.
COPY requirements.lock /tmp/requirements.lock
RUN python3 -m pip install --break-system-packages --no-cache-dir --require-hashes \
        --extra-index-url https://download.pytorch.org/whl/cu130 --requirement /tmp/requirements.lock \
    && rm /tmp/requirements.lock \
    && python3 -c 'import av, numpy, PIL, safetensors, torch'
COPY --from=release /opt/sparking /opt/sparking
# libcuda comes from the compat package or the host driver at run time.
RUN ! ldd /opt/sparking/engine/build/server/dsgb10_rank \
          /opt/sparking/engine/build/weights/dsw_convert \
          /opt/sparking/engine/build/engram/engram_pack \
          /opt/sparking/frontend/target/release/dsfront | grep "not found" | grep -v -e libcuda.so -e libnvidia
# dsgb10-rank passes the vision encoder's cache size as --cache-mb; this encoder names it --cache-mib.
COPY --chmod=0755 dsgb10-rank /opt/sparking/engine/server/service.sh
RUN sed -i 's/--cache-mb /--cache-mib /' /opt/sparking/engine/server/service.sh \
    && grep -q -e '--cache-mib ' /opt/sparking/engine/server/service.sh
COPY --chmod=0755 dsgb10-serve /opt/vonk/bin/dsgb10-serve
COPY --chmod=0755 dsgb10-launch /opt/vonk/bin/dsgb10-launch
COPY start_gate.py /opt/vonk/bin/start_gate.py
COPY peer_watch.py /opt/vonk/bin/peer_watch.py

ENV HF_HUB_OFFLINE=1
WORKDIR /opt/vonk
USER 10001:10001
ENTRYPOINT []

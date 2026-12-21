# Blackwellboy's The Italian Job V8.1 K4 (Blackwellboy/qwen4-the-italian-job-release, Apache-2.0): Qwen4-35B-A3B with the
# Swift + Spellbreaker edit on the ALDRISE engine (Aldrise/aldrise-qwen4-spark, Apache-2.0), text and image. The kit's
# setup.sh builds q4_engine and libdual_sam_v2.so on the host with `make` at the engine commit it pins (rev=, locked in
# kit-lock.json; the archive is checked against its sha256) and serve_italian_job.sh runs both, plus the engine's Python
# OpenAI server server/server_ipc.py with GPU vision, inside the vLLM Qwen4 image it pins by digest. This is that build in
# the CUDA 13.0 devel image of the engine's own Dockerfile (SM_ARCH sm_121a, the Makefile's default, with the driver link
# stub on LIBRARY_PATH), copied onto that vLLM image's linux/arm64 manifest, which supplies Python, torch, transformers
# (with the Qwen4 vision tower) and the CUDA libraries q4_engine links. patch-image-sources.py removes the server's
# local-file image sources (a security edge, see the script).
ARG ALDRISE_COMMIT=82d8055f39a10f7545d8c25469568cdf088e92dc
ARG ALDRISE_ARCHIVE_SHA256=26a17765efda4379c0fda79d7b98c46058829cfa9848c3c1243df342412a6b1a

FROM docker.io/nvidia/cuda:13.0.0-devel-ubuntu24.04@sha256:38c2598ded0fd3ed2b0b13351543fde493faba43ae580f81f0a9ab58d76fdd2d AS build
ARG ALDRISE_COMMIT
ARG ALDRISE_ARCHIVE_SHA256
RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential ca-certificates curl \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /opt/src
RUN test "$(uname -m)" = aarch64 \
    && curl -fsSL "https://codeload.github.com/Aldrise/aldrise-qwen4-spark/tar.gz/${ALDRISE_COMMIT}" -o aldrise.tar.gz \
    && echo "${ALDRISE_ARCHIVE_SHA256}  aldrise.tar.gz" | sha256sum -c - \
    && mkdir aldrise \
    && tar -xzf aldrise.tar.gz -C aldrise --strip-components=1 \
    && rm aldrise.tar.gz
WORKDIR /opt/src/aldrise
# The driver is supplied by the host at run time; the build links against its stub (the engine's Dockerfile does the same).
ENV LIBRARY_PATH=/usr/local/cuda/lib64/stubs
RUN make -j4 SM_ARCH=sm_121a CUDA_HOME=/usr/local/cuda BUILD_DIR=build \
    && test -x build/q4_engine && test -f build/libdual_sam_v2.so \
    && elfs="$(/usr/local/cuda/bin/cuobjdump --list-elf build/q4_engine)" \
    && case "${elfs}" in *sm_121a*) ;; *) echo "q4_engine has no sm_121a code" >&2; exit 1 ;; esac

FROM docker.io/vllm/vllm-openai@sha256:d835af2c76ac370346ada7d8e8e61152fbf0a401b03f7732be3039fb49951d67
ARG ALDRISE_COMMIT
ARG ALDRISE_ARCHIVE_SHA256
LABEL org.opencontainers.image.source="https://github.com/Blackwellboy/qwen4-the-italian-job-release" \
      org.opencontainers.image.revision="a7bf28d5228b1cb427cf48c1dafb98152ec806ee" \
      org.opencontainers.image.licenses="Apache-2.0" \
      io.vonk.aldrise.revision="${ALDRISE_COMMIT}" \
      io.vonk.source-archive-sha256="${ALDRISE_ARCHIVE_SHA256}" \
      ai.vonkforge.runtime-interface="v1"
RUN groupadd --gid 10001 vonk \
    && useradd --uid 10001 --gid 10001 --home-dir /outputs/cache/home --no-create-home --shell /usr/sbin/nologin vonk
COPY --from=build --chmod=0755 /opt/src/aldrise/build/q4_engine /opt/aldrise/bin/q4_engine
COPY --from=build /opt/src/aldrise/build/libdual_sam_v2.so /opt/aldrise/bin/libdual_sam_v2.so
COPY --from=build /opt/src/aldrise/server/server_ipc.py /opt/aldrise/server/server_ipc.py
COPY --from=build /opt/src/aldrise/unified_decode.env /opt/aldrise/unified_decode.env
COPY --from=build /opt/src/aldrise/LICENSE /opt/src/aldrise/NOTICE /opt/vonk/licenses/aldrise/
COPY patch-image-sources.py /tmp/patch-image-sources.py
RUN python3 /tmp/patch-image-sources.py /opt/aldrise/server/server_ipc.py \
    && python3 -m py_compile /opt/aldrise/server/server_ipc.py \
    && rm /tmp/patch-image-sources.py
COPY --chmod=0755 aldrise-serve /opt/vonk/bin/aldrise-serve
# A shared library the runtime base lacks fails the image build, not the hardware start.
# libcuda and libnvidia-* are injected by the host driver at run time, so they are not found here.
RUN ! ldd /opt/aldrise/bin/q4_engine /opt/aldrise/bin/libdual_sam_v2.so | grep "not found" | grep -v -e libcuda.so -e libnvidia
# What server_ipc.py imports, including its vision path, is in the image (a miss fails here, not on the Spark).
RUN python3 -c "import fastapi, uvicorn, torch, safetensors, PIL, transformers; from transformers import AutoProcessor, AutoTokenizer; from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpVisionModel" \
    && test -x "$(command -v taskset)"

ENV HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    HOME=/outputs/cache/home \
    XDG_CACHE_HOME=/outputs/cache \
    HF_HOME=/outputs/cache/huggingface \
    CUDA_CACHE_PATH=/outputs/cache/cuda
WORKDIR /opt/vonk
USER 10001:10001
ENTRYPOINT []

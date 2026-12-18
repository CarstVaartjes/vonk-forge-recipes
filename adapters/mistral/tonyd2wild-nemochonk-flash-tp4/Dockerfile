# tonyd2wild's Mistral 5 Flash kit for four DGX Sparks (TP4 over RoCE), done once at image build. The kit runs the NGC
# PyTorch image it names (IMAGE= in scripts/common.sh) with the vllm-omni nightly image's Python packages, CUDA 13.0 and
# cuDNN bind-mounted over it (README section 3: the omni rootfs), the engine tree built by the Nano kit's
# scripts/install.sh pointed at the Flash patch, and its own syslib/ (README sections 2 and 3, scripts/flash_node.sh).
#
# Stage omni follows the Nano kit's install.sh (the Nano kit's head when this kit was committed, the commit our Nano
# recipe pins): the vllm-omni nightly image the README names (pinned by its linux/arm64 digest); Mistral's NemoChonk
# vLLM fork at patches/BASE_COMMIT, taken as a digest-checked codeload archive instead of a git clone, so
# setuptools-scm is given the version a clone of that one-commit, untagged fork has; this kit's
# patches/flash_00_all_combined.diff (GB10 on the Hopper MoE route, sparse MQA on sm_12x, the smaller prompt-logprob
# chunk, the online MXFP8 trunk and TP4 MXFP8 lm_head, the ROCE_1SHOT all-reduce backend); a venv over the image's
# packages (--system-site-packages); the fork installed editable on vLLM's precompiled aarch64 CUDA 13.2 kernels of
# the commit the Nano kit's scripts/common.sh pins (PRECOMPILED_COMMIT=), downloaded and sha256-checked first, with
# the Nano kit's scripts/constraints.txt (vendored at that commit) so pip keeps the image's versions; then
# src/roce_1shot_all_reduce.py copied into the fork (README section 3, step 4). Nothing is compiled. The venv's seeded
# pip (uv venv --seed under UV_EXCLUDE_NEWER) and pip's resolution of the fork's open ranges (--uploaded-prior-to)
# both see PyPI as it was at this kit's commit, so a later release cannot change the build.
#
# The final stage is the NGC image with what the kit mounts copied in at the same paths: the omni dist-packages in
# place of NGC's own, /usr/local/cuda-13.0 and /opt/vllm-omni-cudnn, and /opt/flash-syslib holding
# libroce_1shot_verbs.so (built from src/roce_1shot_verbs.cpp with the kit's own g++ line, in the NGC image as the
# README does) and the libraries cv2 needs that NGC lacks, taken from the omni image (README section 3, step 5;
# flash-syslib.sh). The environment is the clean one scripts/flash_node.sh gives the container (env -i); the
# launcher drops what the NGC image sets besides it. We add the Vonk launcher, peer_watch.py and the runtime user.
FROM vllm/vllm-omni@sha256:1d7eac304a83716f29254befd22426305bc4b34cec471f865507982d070014fe AS omni

ARG NEMOCHONK_COMMIT=16916ca8d880553d3fa46e40715654c1b6d2f2c3
ARG NEMOCHONK_ARCHIVE_SHA256=0dec3ad4ea08560fcd8283fc4952249267978dc712033d2f99f2f1d0f07729ea
ARG VLLM_PRECOMPILED_COMMIT=5443de9e975463966b139b7d0432f074b3f0cfc2
ARG VLLM_PRECOMPILED_WHEEL=vllm-0.35.0rc1.dev1031+g5443de9e9-cp311-abi3-manylinux_2_28_aarch64.whl
ARG VLLM_PRECOMPILED_WHEEL_SHA256=580cdc7b90b56f04fa707fa7a9bd03b9415faa99655034de06d788d24af5f65a
ARG PYPI_UPLOADED_PRIOR_TO=2026-12-18T02:00:16Z

COPY patches/flash_00_all_combined.diff /opt/vonk/build/flash_00_all_combined.diff
COPY src/roce_1shot_all_reduce.py /opt/vonk/build/roce_1shot_all_reduce.py
COPY scripts/constraints.txt /opt/vonk/build/constraints.txt
COPY vonk-constraints.txt /opt/vonk/build/vonk-constraints.txt
COPY flash-syslib.sh /opt/vonk/build/flash-syslib.sh

RUN mkdir -p /opt/nemochonk/src \
    && curl -fsSL "https://codeload.github.com/mistral/Mistral5-NemoChonk-Preview/tar.gz/${NEMOCHONK_COMMIT}" -o /tmp/nemochonk.tar.gz \
    && echo "${NEMOCHONK_ARCHIVE_SHA256}  /tmp/nemochonk.tar.gz" | sha256sum -c - \
    && tar -xzf /tmp/nemochonk.tar.gz --strip-components=1 -C /opt/nemochonk/src \
    && rm /tmp/nemochonk.tar.gz \
    && cd /opt/nemochonk/src \
    && git apply /opt/vonk/build/flash_00_all_combined.diff \
    && curl -fsSL "https://wheels.vllm.ai/${VLLM_PRECOMPILED_COMMIT}/vllm-0.35.0rc1.dev1031%2Bg5443de9e9-cp311-abi3-manylinux_2_28_aarch64.whl" -o "/tmp/${VLLM_PRECOMPILED_WHEEL}" \
    && echo "${VLLM_PRECOMPILED_WHEEL_SHA256}  /tmp/${VLLM_PRECOMPILED_WHEEL}" | sha256sum -c - \
    && UV_EXCLUDE_NEWER="${PYPI_UPLOADED_PRIOR_TO}" uv venv --seed --system-site-packages --python /usr/bin/python3 /opt/nemochonk/venv \
    && /opt/nemochonk/venv/bin/pip install --no-cache-dir --uploaded-prior-to "${PYPI_UPLOADED_PRIOR_TO}" \
           "setuptools>=78.1.1,<81.0.0" "setuptools-rust>=1.9.0,<1.14" "setuptools-scm>=8" \
    && SETUPTOOLS_SCM_PRETEND_VERSION=0.1.dev1+g16916ca8d \
       VLLM_USE_PRECOMPILED=1 \
       VLLM_PRECOMPILED_WHEEL_LOCATION="/tmp/${VLLM_PRECOMPILED_WHEEL}" \
       VLLM_MAIN_CUDA_VERSION=13.2 \
       /opt/nemochonk/venv/bin/pip install --no-cache-dir --uploaded-prior-to "${PYPI_UPLOADED_PRIOR_TO}" \
           -e . --no-build-isolation \
           -c /opt/vonk/build/constraints.txt -c /opt/vonk/build/vonk-constraints.txt \
    && rm "/tmp/${VLLM_PRECOMPILED_WHEEL}" \
    && cp /opt/vonk/build/roce_1shot_all_reduce.py /opt/nemochonk/src/vllm/distributed/device_communicators/ \
    && sh /opt/vonk/build/flash-syslib.sh collect /opt/vonk/cv2-closure

FROM nvcr.io/nvidia/pytorch:26.07-py3@sha256:7531d90bcbe0e43e1f7363029c7e145ce90eebeb494a7b4695fdba0329d7c3c3

LABEL org.opencontainers.image.source="https://github.com/tonyd2wild/Mistral5-NemoChonk-Flash-4x-DGX-Spark" \
      org.opencontainers.image.revision="c2eea77dec6f58d5666a6ed379365092c1af4ec3" \
      org.opencontainers.image.licenses="Apache-2.0"

RUN rm -rf /usr/local/lib/python3.12/dist-packages
COPY --from=omni /usr/local/lib/python3.12/dist-packages /usr/local/lib/python3.12/dist-packages
COPY --from=omni /usr/local/cuda-13.0 /usr/local/cuda-13.0
COPY --from=omni /opt/vllm-omni-cudnn /opt/vllm-omni-cudnn
COPY --from=omni /opt/nemochonk /opt/nemochonk
COPY --from=omni /opt/vonk/cv2-closure /opt/vonk/build/cv2-closure
COPY src/roce_1shot_verbs.cpp /opt/vonk/build/roce_1shot_verbs.cpp
COPY flash-syslib.sh /opt/vonk/build/flash-syslib.sh
COPY verify-runtime.py /opt/vonk/build/verify-runtime.py
COPY --chmod=0755 vllm /opt/vonk/bin/vllm
COPY peer_watch.py /opt/vonk/bin/peer_watch.py

# README section 3, step 5: the verbs library with the kit's g++ line, then the libraries cv2 needs that NGC lacks.
RUN mkdir -p /opt/flash-syslib \
    && g++ -O3 -Wall -Wextra -Werror -std=c++17 -shared -fPIC /opt/vonk/build/roce_1shot_verbs.cpp \
         -o /opt/flash-syslib/libroce_1shot_verbs.so -libverbs -lpthread \
    && sh /opt/vonk/build/flash-syslib.sh place /opt/vonk/build/cv2-closure /opt/flash-syslib

# scripts/flash_node.sh (ENVS, CUDA_COMPAT=0): the container's clean environment, with the kit's /work at /opt/nemochonk.
ENV PATH=/opt/nemochonk/venv/bin:/usr/local/cuda-13.0/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
    LD_LIBRARY_PATH=/opt/vllm-omni-cudnn/nvidia/cudnn/lib:/usr/local/nvidia/lib64:/usr/local/cuda-13.0/lib64:/usr/local/nvidia/lib:/opt/flash-syslib \
    LD_PRELOAD=/opt/vllm-omni-cudnn/nvidia/cudnn/lib/libcudnn.so.9 \
    CUDA_HOME=/usr/local/cuda-13.0 \
    CUDA_VERSION=13.0.2 \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    TORCH_CUDA_ARCH_LIST="8.0 8.7 8.9 9.0 10.0 11.0 12.0" \
    VLLM_ENABLE_CUDA_COMPATIBILITY=0 \
    LANG=C.UTF-8 \
    PYTHONPATH=/opt/nemochonk/src \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    VLLM_PLUGINS="" \
    VLLM_NO_USAGE_STATS=1 \
    DO_NOT_TRACK=1

RUN /opt/nemochonk/venv/bin/python /opt/vonk/build/verify-runtime.py \
    && rm -rf /opt/vonk/build \
    && if ! getent group 10001 >/dev/null; then groupadd --gid 10001 vonk; fi \
    && if ! getent passwd 10001 >/dev/null; then useradd --uid 10001 --gid 10001 --home-dir /state --no-create-home --shell /usr/sbin/nologin vonk; fi

USER 10001:10001
ENTRYPOINT []

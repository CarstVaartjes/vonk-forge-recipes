FROM myllmbox/qwen4-35b-a3b-vllm@sha256:0ce8fa44f839e35f36d061eac777957f6a6a112efb13aace53304572237e6b34

# Alssndr0's Qwen4-35B-A3B vLLM kit (RadixArk NVFP4 + DFlash2) runs myllmbox's public image myllmbox/qwen4-35b-a3b-vllm:v1
# (vLLM f247de72b with myllmbox's patches; IMAGE= in run.sh, pinned by digest, linux/arm64). The kit changes 26 engine files
# of that image and builds three CUDA kernels from source. run.sh does both at container start; here they happen at image
# build, with the creator's own commands: files/apply.py (checks every engine file by sha256 before and after) writes the
# edits, and the three kernel builds run inside the image with its nvcc (no GPU needed; TORCH_CUDA_ARCH_LIST=12.0, MAX_JOBS=1,
# PF_SILU_VARIANT=1, as in run.sh's kbuild) into /pfk, where the serve's environment reads them. The kernel build scripts read
# their sources from /k, so each build links its kernel directory there. The 49,152-id draft vocabulary goes to /draftvocab.
# We add the Vonk launcher, the writable cache paths and the runtime user.
LABEL org.opencontainers.image.source="https://github.com/Alssndr0/qwen4-35b-a3b-spark-vllm" \
      org.opencontainers.image.revision="dceb73b35085095518456a5ab4f68568d9447fc2" \
      org.opencontainers.image.licenses="Apache-2.0"

COPY files /recipe/files
RUN python3 /recipe/files/apply.py \
 && python3 /recipe/files/apply.py --check

RUN mkdir -p /pfk/pf-silu /pfk/pf-silu2 /pfk/pf-qsa /draftvocab \
 && cp /recipe/files/data/hot49152_mix.pt /draftvocab/hot49152_mix.pt \
 && ln -s /recipe/files/kernels/pf-silu /k \
 && HOME=/tmp MAX_JOBS=1 TORCH_CUDA_ARCH_LIST=12.0 PF_SILU_VARIANT=1 PF_BUILD_DIR=/pfk/pf-silu python3 -I /k/build_ext.py \
 && rm /k \
 && ln -s /recipe/files/kernels/pf-silu2 /k \
 && HOME=/tmp MAX_JOBS=1 TORCH_CUDA_ARCH_LIST=12.0 PF_SILU_VARIANT=1 PF_BUILD_DIR=/pfk/pf-silu2 python3 -I /k/build_ext.py \
 && rm /k \
 && ln -s /recipe/files/kernels/pf-qsa /k \
 && HOME=/tmp MAX_JOBS=1 TORCH_CUDA_ARCH_LIST=12.0 PF_QSA_BUILD=/tmp/pfqsa python3 -I -c 'import shutil, sys; sys.path.insert(0, "/k"); import pfqsa; shutil.copy(pfqsa.build(), "/pfk/pf-qsa/libpfqsa.so"); shutil.copy(pfqsa.build(units=pfqsa.UNITS_G4, deps=pfqsa.DEPS_G4, name="libpfqsa_g4.so"), "/pfk/pf-qsa/libpfqsa_g4.so")' \
 && rm /k /tmp/pfqsa -rf \
 && chmod -R a+rX /pfk /draftvocab /recipe

RUN if ! getent group 10001 >/dev/null; then groupadd --gid 10001 vonk; fi \
    && if ! getent passwd 10001 >/dev/null; then useradd --uid 10001 --gid 10001 --home-dir /outputs/cache/home --no-create-home --shell /usr/sbin/nologin vonk; fi \
    && install --directory --mode=0755 /opt/vonk/bin \
    && install --directory --owner=10001 --group=10001 /outputs /outputs/cache \
    && printf '%s\n' '#!/bin/sh' 'set -eu' 'mkdir -p "$HOME" "$XDG_CACHE_HOME" "$XDG_CONFIG_HOME" "$HF_HOME" "$VLLM_CACHE_ROOT" "$TRITON_CACHE_DIR" "$TORCH_HOME" "$TORCH_EXTENSIONS_DIR" "$TORCHINDUCTOR_CACHE_DIR" "$CUDA_CACHE_PATH" "$UV_CACHE_DIR" "$FLASHINFER_WORKSPACE_BASE" "$HUMMING_CACHE_DIR"' 'exec vllm "$@"' > /opt/vonk/bin/vllm \
    && chmod 0755 /opt/vonk/bin/vllm

ENV HOME=/outputs/cache/home \
    XDG_CACHE_HOME=/outputs/cache/xdg \
    XDG_CONFIG_HOME=/outputs/cache/config \
    HF_HOME=/outputs/cache/huggingface \
    VLLM_CACHE_ROOT=/outputs/cache/vllm \
    TRITON_CACHE_DIR=/outputs/cache/triton \
    TORCH_HOME=/outputs/cache/torch \
    TORCH_EXTENSIONS_DIR=/outputs/cache/torch_extensions \
    TORCHINDUCTOR_CACHE_DIR=/outputs/cache/torchinductor \
    CUDA_CACHE_PATH=/outputs/cache/cuda \
    UV_CACHE_DIR=/outputs/cache/uv \
    FLASHINFER_WORKSPACE_BASE=/outputs/cache/flashinfer-workspace \
    HUMMING_CACHE_DIR=/outputs/cache/humming

WORKDIR /tmp
USER 10001:10001
ENTRYPOINT []

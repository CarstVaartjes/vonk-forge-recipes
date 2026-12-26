FROM docker.io/myllmbox/hy41-flash-nvfp4-vllm@sha256:578fb70d19dc760c9f8ac402b7881f2f5960f5e46115f95e0b2d81d3c804dff1

# myllmbox's Hy4.1-flash-NVFP4-recipe runs its own public image (recipe.yaml, server.image): vLLM's public Hy4.1 flash image with the
# creator's GB10 patches (reading the Engram tables from disk, dense-layer acceleration, draft-depth and kernel tuning), compiled into
# the image and not published. We pin that image's linux/arm64 manifest (kit-lock.json) and add the Vonk launcher, the writable cache
# paths, the shared media download step and the runtime user.
LABEL org.opencontainers.image.source="https://github.com/myllmbox/Hy4.1-flash-NVFP4-recipe" \
      org.opencontainers.image.revision="cda93f34a964261ae3da3153d8816b1516298c19" \
      io.vonk.vllm.build-commit="fb3ddf7fb5a34122772300a0d3d3c1cddb921491"

COPY cap-vllm-media.py /tmp/cap-vllm-media.py
RUN python3 /tmp/cap-vllm-media.py && rm /tmp/cap-vllm-media.py

RUN if ! getent group 10001 >/dev/null; then groupadd --gid 10001 vonk; fi \
    && if ! getent passwd 10001 >/dev/null; then useradd --uid 10001 --gid 10001 --home-dir /outputs/cache/home --no-create-home --shell /usr/sbin/nologin vonk; fi \
    && install --directory --mode=0755 /opt/vonk/bin \
    && install --directory --owner=10001 --group=10001 /outputs /outputs/cache \
    && printf '%s\n' '#!/bin/sh' 'set -eu' 'mkdir -p "$HOME" "$XDG_CACHE_HOME" "$XDG_CONFIG_HOME" "$HF_HOME" "$VLLM_CACHE_ROOT" "$FLASHINFER_WORKSPACE_BASE" "$TRITON_CACHE_DIR" "$TORCH_HOME" "$TORCH_EXTENSIONS_DIR" "$TORCHINDUCTOR_CACHE_DIR" "$CUDA_CACHE_PATH"' 'exec vllm "$@"' > /opt/vonk/bin/vllm \
    && chmod 0755 /opt/vonk/bin/vllm

ENV HOME=/outputs/cache/home \
    XDG_CACHE_HOME=/outputs/cache/xdg \
    XDG_CONFIG_HOME=/outputs/cache/config \
    HF_HOME=/outputs/cache/huggingface \
    VLLM_CACHE_ROOT=/outputs/cache/vllm \
    FLASHINFER_WORKSPACE_BASE=/outputs/cache/flashinfer \
    TRITON_CACHE_DIR=/outputs/cache/triton \
    TORCH_HOME=/outputs/cache/torch \
    TORCH_EXTENSIONS_DIR=/outputs/cache/torch_extensions \
    TORCHINDUCTOR_CACHE_DIR=/outputs/cache/torchinductor \
    CUDA_CACHE_PATH=/outputs/cache/cuda

WORKDIR /tmp
USER 10001:10001
ENTRYPOINT []

FROM myllmbox/qwen4-35b-a3b-vllm@sha256:1165ebc90b8e0b4aadcf381649a51fc00723a58168e7f31b7bd1373b69ee9e6b

# myllmbox's qwen4-35B-A3B-recipe (v1.1) runs its own public image myllmbox/qwen4-35b-a3b-vllm:v1.1 (recipe.yaml, server.image):
# vLLM main f247de72 (vllm/vllm-openai:qwen4) plus the creator's DFlash2 taps, NVFP4 KV cache for SM121, dynamic draft depth,
# GB10 GEMM plans and fused hyper-connection kernel. We pin that image's linux/arm64 manifest (kit-lock.json) and patch
# nothing. We add the Vonk launcher, the writable cache paths and the runtime user.
LABEL org.opencontainers.image.source="https://github.com/myllmbox/qwen4-35B-A3B-recipe" \
      org.opencontainers.image.revision="4cac689bd50e211fd4ccd1f8a648549e52092d14" \
      io.vonk.vllm.build-commit="f247de72ba79b767ef778ec3b8ae042f77f56c13"

RUN if ! getent group 10001 >/dev/null; then groupadd --gid 10001 vonk; fi \
    && if ! getent passwd 10001 >/dev/null; then useradd --uid 10001 --gid 10001 --home-dir /outputs/cache/home --no-create-home --shell /usr/sbin/nologin vonk; fi \
    && install --directory --mode=0755 /opt/vonk/bin \
    && install --directory --owner=10001 --group=10001 /outputs /outputs/cache \
    && printf '%s\n' '#!/bin/sh' 'set -eu' 'mkdir -p "$HOME" "$XDG_CACHE_HOME" "$XDG_CONFIG_HOME" "$HF_HOME" "$VLLM_CACHE_ROOT" "$TRITON_CACHE_DIR" "$TORCH_HOME" "$TORCH_EXTENSIONS_DIR" "$TORCHINDUCTOR_CACHE_DIR" "$CUDA_CACHE_PATH" "$UV_CACHE_DIR"' 'exec vllm "$@"' > /opt/vonk/bin/vllm \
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
    UV_CACHE_DIR=/outputs/cache/uv

WORKDIR /tmp
USER 10001:10001
ENTRYPOINT []

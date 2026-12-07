FROM vllm/vllm-openai@sha256:62a04f232f8b72cbf38ff02e0fe389b9a48c678c5febeef0d8c5f33ebf515c9c

# atakann's minicpm-v-4.7-35b-a3b-fp8-dspark-vllm tier runs a vLLM nightly (0.34.0rc1, f2f9edcac; vllm/vllm-openai@sha256:eaa63fd6...); we pin its linux/arm64 manifest
# (kit-lock.json). The kit patches nothing for this tier. We add the Vonk launcher, the
# writable cache paths and the runtime user.
LABEL org.opencontainers.image.source="https://github.com/atakann/dgx-spark-recipes" \
      org.opencontainers.image.revision="01bddf1598726a643d8c211c0c75883372fd5214" \
      org.opencontainers.image.licenses="MIT AND Apache-2.0"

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

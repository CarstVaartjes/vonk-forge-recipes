FROM myllmbox/qwen4-35b-a3b-vllm@sha256:7430bf165d80f82c5ccdb7b526b3578081c352f82390c5667f0a1fc9edb43412

# myllmbox's qwen4-35B-A3B-recipe (v1.4) runs its own public image myllmbox/qwen4-35b-a3b-vllm:v1.4 (recipe.yaml, server.image):
# vLLM main f247de72 (vllm/vllm-openai:qwen4) with the creator's Qwen4/GB10 patches (DFlash2 drafting support and tuning,
# NVFP4 KV cache, tuned kernels, the mbx loader and prefill/decode optimizations), compiled into the image and not
# published. We pin that image's linux/arm64 manifest (kit-lock.json) and add the Vonk launcher, the writable cache paths,
# the runtime user and the shared media download step.
LABEL org.opencontainers.image.source="https://github.com/myllmbox/qwen4-35B-A3B-recipe" \
      org.opencontainers.image.revision="4beeac22cb389747261020ec679fa9936df5d37b" \
      io.vonk.vllm.build-commit="f247de72ba79b767ef778ec3b8ae042f77f56c13"

COPY cap-vllm-media.py /tmp/cap-vllm-media.py
RUN python3 /tmp/cap-vllm-media.py && rm /tmp/cap-vllm-media.py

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

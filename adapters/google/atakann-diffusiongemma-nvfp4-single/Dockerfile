FROM vllm/vllm-openai@sha256:4864d46625cbc3307623e29ac742030655e27249feba7b97ec925ce4cc4dfb56

# atakann's diffusiongemma-26b-a4b-nvfp4-vllm tier runs vLLM 0.30.0 (vllm/vllm-openai:v0.30.0); we pin its linux/arm64 manifest
# (kit-lock.json). The kit patches nothing for this tier. We add the Vonk launcher, the
# writable cache paths and the runtime user, and backport vLLM #57589 (patch-diffusiongemma-mm-lora.py):
# on 0.30.0 every image request killed the engine (sweep run 6e6e2ebc, 2026-12-07 17:57 UTC,
# AttributeError: 'DiffusionGemmaForConditionalGeneration' object has no attribute '_enable_mm_lora').
LABEL org.opencontainers.image.source="https://github.com/atakann/dgx-spark-recipes" \
      org.opencontainers.image.revision="01bddf1598726a643d8c211c0c75883372fd5214" \
      org.opencontainers.image.licenses="MIT AND Apache-2.0"

COPY patch-diffusiongemma-mm-lora.py /tmp/patch-diffusiongemma-mm-lora.py
RUN python3 /tmp/patch-diffusiongemma-mm-lora.py \
        /usr/local/lib/python3.12/dist-packages/vllm/model_executor/models/diffusion_gemma.py \
    && rm /tmp/patch-diffusiongemma-mm-lora.py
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

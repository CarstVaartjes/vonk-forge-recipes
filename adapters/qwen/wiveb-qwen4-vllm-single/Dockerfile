FROM vllm/vllm-openai@sha256:d835af2c76ac370346ada7d8e8e61152fbf0a401b03f7732be3039fb49951d67

# WIVEB's Qwen4-35B-A3B DGX Spark kit (docker/Dockerfile) builds on vLLM's day-0 Qwen4 image vllm/vllm-openai:qwen4,
# index digest sha256:63a160da... (the kit's FROM; kit-lock.json pins its linux/arm64 manifest), and applies the
# kit's patches/ in the kit's order. Each patch is inert until its environment variable is set (the recipe's options
# set them): reduced draft vocabulary (VLLM_MTP_DRAFT_VOCAB), INT8 target lm_head (VLLM_LM_HEAD_INT8), INT8 MTP draft head
# (VLLM_MTP_DRAFT_INT8), INT8 MTP layer (VLLM_MTP_INT8), quantized lm_head (VLLM_QUANTIZED_LM_HEAD), and the DFlash2
# support for Qwen4Exp. The kit's public draft vocabularies (vocab/) are copied in. We add the Vonk launcher, the
# writable cache paths and the runtime user.
LABEL org.opencontainers.image.source="https://github.com/WIVEB/qwen4-35b-a3b-dgx-spark" \
      org.opencontainers.image.revision="0be63a6ff35fa3396459948edfe0cc8c15bac462" \
      org.opencontainers.image.licenses="Apache-2.0"

ARG SITE=/usr/local/lib/python3.14/dist-packages
COPY patches /tmp/patches
RUN python3 /tmp/patches/qad/patch_lm_head_quant_config.py $SITE \
 && python3 /tmp/patches/frspec/patch_mtp_draft_vocab.py $SITE/vllm/models/qwen4_exp/nvidia/mtp.py \
 && python3 /tmp/patches/lmhead/patch_lm_head_int8.py $SITE/vllm/models/qwen4_exp/nvidia/model.py \
 && python3 /tmp/patches/mtp/patch_mtp_layer_int8.py $SITE/vllm/models/qwen4_exp/nvidia/mtp.py \
 && python3 /tmp/patches/dflash/01_qwen4exp_allowlist_dflash.py $SITE \
 && python3 /tmp/patches/dflash/02b_verify_mtp_target_hidden_states_none_guard.py $SITE \
 && python3 /tmp/patches/dflash/03b_qwen4exp_aux_hidden_states_capture.py $SITE \
 && python3 /tmp/patches/dflash/04_dflash2_draft_vocab.py $SITE \
 && rm -rf /tmp/patches

COPY vocab/draft_vocab_en_code_32k.npy /opt/draft_vocab_en_code_32k.npy
COPY vocab/draft_vocab_en_code_48k.npy /opt/draft_vocab_en_code_48k.npy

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

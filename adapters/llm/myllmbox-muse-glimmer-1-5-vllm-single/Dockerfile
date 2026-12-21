FROM myllmbox/muse-glimmer-15-30b-nvfp4-vllm@sha256:9daea2863da1884aa971a72cb2f65cfaf80ebe3006dd4e398376a6b3f7d0f392

# myllmbox's Muse-Glimmer-1.5-30B-NVFP4-recipe runs its own public image (recipe.yaml, server.image): a vLLM nightly with the
# creator's GB10 and DFlash-2 patches, compiled into the image and not published. We pin that image's linux/arm64 manifest
# (kit-lock.json) and add the Vonk launcher, the writable cache paths, the runtime user, the shared media download step and
# the checkpoint's chat template with one changed line: enable_thinking or thinking false renders reasoning effort low.
LABEL org.opencontainers.image.source="https://github.com/myllmbox/Muse-Glimmer-1.5-30B-NVFP4-recipe" \
      org.opencontainers.image.revision="b8449bb96085af3b2046eaa344894775a2988bbf" \
      io.vonk.vllm.build-commit="5abeebdb5b181f4c625f00d58ae0cabb58c179d0"

COPY vonk-muse-glimmer-1-5-chat-template.jinja /opt/vonk/muse-glimmer-1-5-chat-template.jinja
COPY cap-vllm-media.py /tmp/cap-vllm-media.py
RUN python3 /tmp/cap-vllm-media.py && rm /tmp/cap-vllm-media.py

RUN if ! getent group 10001 >/dev/null; then groupadd --gid 10001 vonk; fi \
    && if ! getent passwd 10001 >/dev/null; then useradd --uid 10001 --gid 10001 --home-dir /outputs/cache/home --no-create-home --shell /usr/sbin/nologin vonk; fi \
    && install --directory --mode=0755 /opt/vonk/bin \
    && install --directory --owner=10001 --group=10001 /outputs /outputs/cache \
    && printf '%s\n' '#!/bin/sh' 'set -eu' 'mkdir -p "$HOME" "$XDG_CACHE_HOME" "$XDG_CONFIG_HOME" "$HF_HOME" "$VLLM_CACHE_ROOT" "$FLASHINFER_WORKSPACE_BASE" "$TRITON_CACHE_DIR" "$TORCH_HOME" "$TORCH_EXTENSIONS_DIR" "$TORCHINDUCTOR_CACHE_DIR" "$CUDA_CACHE_PATH" "$UV_CACHE_DIR"' 'exec vllm "$@"' > /opt/vonk/bin/vllm \
    && chmod 0755 /opt/vonk/bin/vllm \
    && chmod 0644 /opt/vonk/muse-glimmer-1-5-chat-template.jinja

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
    CUDA_CACHE_PATH=/outputs/cache/cuda \
    UV_CACHE_DIR=/outputs/cache/uv

WORKDIR /tmp
USER 10001:10001
ENTRYPOINT []

FROM docker.io/vllm/vllm-openai@sha256:bb5faa640fc35eaa108c1bf49c93d78a22e5274ff71e926c8e10bf93a9fac0a1

# tonyd2wild's Hy4.1-Flash-NVFP4-DGX-Spark kit runs vLLM's public Hy4.1 flash image (vllm/vllm-openai:hy41-flash-arm64-cu130, pinned
# here by the same digest) with 11 of its Python files patched for one DGX Spark. The kit's scripts/build_patch.sh copies those files out
# of the image, patches them on the host with patches/apply.py, compiles the row reader with the image's gcc, and start.sh bind-mounts the
# results over the originals. We do the same steps once in the image, with the creator's sha256 lists on the stock files before
# (original_files.sha256) and on the patched files, the reader's source and the patched chat template after (patched_files.sha256).
# chat_template.jinja is the checkpoint's own file, unchanged; apply.py puts the creator's one line in front of it. The kit's own
# conversion of the four Engram tables to FP8 is not run: the recipe binds published tables that hold the same rows.
# We add the Vonk launcher, the writable cache paths, the shared media download step and the runtime user.
LABEL org.opencontainers.image.source="https://github.com/tonyd2wild/Hy4.1-Flash-NVFP4-DGX-Spark" \
      org.opencontainers.image.revision="89be4d88b389702b7e3312596796cf8454f6a063" \
      org.opencontainers.image.licenses="Apache-2.0"

COPY patches /opt/vonk/build/patches
COPY chat_template.jinja /opt/vonk/build/chat_template.jinja
COPY LICENSE.upstream /opt/vonk/licenses/tonyd2wild/LICENSE
COPY NOTICE.upstream /opt/vonk/licenses/tonyd2wild/NOTICE
RUN set -eu; \
    B=/opt/vonk/build; V=/usr/local/lib/python3.12/dist-packages/vllm; C=models/hy_v4_flash/common; \
    (cd "$V" && sha256sum -c "$B/patches/original_files.sha256"); \
    python3 "$B/patches/apply.py" --src "$V" --template "$B/chat_template.jinja" --out "$B/patched"; \
    (cd "$B/patched" && sha256sum -c "$B/patches/patched_files.sha256"); \
    gcc -O2 -shared -fPIC -pthread -o "$B/patched/$C/rowread.so" "$B/patched/$C/rowread.c"; \
    mv "$B/patched/chat_template.jinja" /opt/vonk/hy41-chat-template.jinja; \
    cp -R "$B/patched/." "$V/"; \
    python3 -c "import ctypes; ctypes.CDLL('$V/$C/rowread.so').read_rows_pair"; \
    rm -rf "$B"; \
    chmod -R a+rX /opt/vonk/licenses /opt/vonk/hy41-chat-template.jinja "$V"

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

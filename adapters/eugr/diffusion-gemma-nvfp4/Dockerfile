FROM docker.io/eugr/spark-vllm@sha256:05b8e920f8b684682179e149824a54bdbafb1673e8120aa7dacf167ddbc0cc93

LABEL org.opencontainers.image.source="https://github.com/eugr/spark-vllm-docker" \
      org.opencontainers.image.revision="640c2d69dc56a1a4747b0a1de7c81a5399bc3fa3" \
      org.opencontainers.image.licenses="MIT AND Apache-2.0"

# The published docker.io/eugr/spark-vllm image, built from the revision above; the digest is what runs.
# Upstream recipes start it with `vllm serve`; the wrapper is the Vonk entrypoint.
# eugr applies mods/* with `docker cp` and `docker exec` at container start. Apply the same
# mods at build time instead, in the recipe's order: diffusiongemma.
# The mod copies its no-thinking chat template to $WORKSPACE_DIR/fixed_chat_template.jinja; the recipe passes that absolute path (/workspace/vllm) to --chat-template. The pinned image already contains DiffusionGemma support, so the mod skips its vLLM patches.
COPY mods /opt/vonk/build/mods
COPY --chmod=0755 vllm-wrapper.py /opt/vonk/bin/vllm

RUN set -eu; \
    export WORKSPACE_DIR=/workspace/vllm; \
    for mod in diffusiongemma; do \
      (cd "/opt/vonk/build/mods/$mod" && bash ./run.sh) || exit 1; \
    done \
    && cd / && rm -rf /opt/vonk/build \
    && test -x /opt/vonk/bin/vllm \
    && if ! getent group 10001 >/dev/null; then groupadd --gid 10001 vonk; fi \
    && if ! getent passwd 10001 >/dev/null; then useradd --uid 10001 --gid 10001 --home-dir /state --no-create-home --shell /usr/sbin/nologin vonk; fi \
    && install --directory --owner 10001 --group 10001 /state /outputs /outputs/cache

ENV HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    VLLM_NO_USAGE_STATS=1 \
    DO_NOT_TRACK=1 \
    HOME=/state \
    XDG_CACHE_HOME=/outputs/cache \
    VLLM_CACHE_ROOT=/outputs/cache/vllm \
    TRITON_CACHE_DIR=/outputs/cache/triton \
    TORCH_EXTENSIONS_DIR=/outputs/cache/torch_extensions

WORKDIR /state
COPY cap-vllm-media.py /tmp/cap-vllm-media.py
RUN python3 /tmp/cap-vllm-media.py && rm /tmp/cap-vllm-media.py

USER 10001:10001
ENTRYPOINT []

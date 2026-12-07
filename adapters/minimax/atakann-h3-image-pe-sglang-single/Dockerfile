FROM lmsysorg/sglang@sha256:04c6ebe982a2708585217977b037dcb4a980cf8d26115d019b67c3ffb10d2ad5

# atakann's minimax-h3-image-pe-sglang tier runs SGLang's published image the kit's yaml names by index digest
# (lmsysorg/sglang@sha256:7d2f322f..., 2026-11-13); we pin its linux/arm64 manifest (kit-lock.json). The kit
# patches nothing for this tier. We add the Vonk launcher (the image's own server) and the runtime user.
LABEL org.opencontainers.image.source="https://github.com/atakann/dgx-spark-recipes" \
      org.opencontainers.image.revision="01bddf1598726a643d8c211c0c75883372fd5214" \
      org.opencontainers.image.licenses="MIT AND Apache-2.0"

COPY --chmod=0755 sglang-serve /opt/vonk/bin/sglang-serve

RUN if ! getent group 10001 >/dev/null; then groupadd --gid 10001 vonk; fi \
    && if ! getent passwd 10001 >/dev/null; then useradd --uid 10001 --gid 10001 --home-dir /state --no-create-home --shell /usr/sbin/nologin vonk; fi \
    && install --directory --owner 10001 --group 10001 /state /outputs /outputs/cache \
    && test -x /opt/vonk/bin/sglang-serve

ENV HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    SGLANG_DISABLE_USAGE_REPORT=1 \
    HOME=/state \
    XDG_CACHE_HOME=/outputs/cache \
    TORCH_EXTENSIONS_DIR=/outputs/cache/torch_extensions \
    TRITON_CACHE_DIR=/outputs/cache/triton

WORKDIR /state
USER 10001:10001
ENTRYPOINT []

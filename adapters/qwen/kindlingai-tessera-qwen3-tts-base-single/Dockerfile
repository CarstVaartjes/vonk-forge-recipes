# KindlingAI's Qwen3-TTS 12Hz 1.7B Base EXLR8 K4 recipe for one DGX Spark (kindlingai/recipes at commit cc790729, MIT,
# the directory https://github.com/kindlingai/recipes/tree/cc790729a8a9362835cd01d14b8dc043eadc4f8c/qwen3-tts-1.7b-base)
# runs tesserax, tessera's Rust server, with the creator's v2 model definition (model.json and overlays.json) on
# KindlingAI's EXLR8 release of Qwen3-TTS Base (manifest k4) and Qwen's 12Hz speech tokenizer (the recipe's
# [weights.extra] codec_path). The kit requires tesserax 0.7.1 or newer. This pins tessera's promoted release image
# ghcr.io/kindlingai/tessera (:latest, v0.8.14), which the published-image follow moves; the kit's README names 0.7.1 as
# its engine pin and its card requires tesserax 0.7.1 or newer, and the kit patches nothing. This layer adds the
# creator's model.json and overlays.json of the model, byte for byte, at the path the placement wrapper reads
# (/opt/vonk/tessera/examples/recipes/<its name>), the wrapper at the platform's launcher path (byte-identical to
# adapters/_shared/ef2273c2-tessera-serve: tesserax renders the selection the recipe pins, its variant and components,
# into a recipe and serves it with the recipe's KV numbers), the licence texts and the non-root user.
# Base: the linux/arm64 image ghcr.io/kindlingai/tessera, by digest.
FROM ghcr.io/kindlingai/tessera@sha256:04fda268304f30fe7ce73a71afacbe6b597fd91498ccce6e27a9da258e87435f

LABEL org.opencontainers.image.source="https://github.com/kindlingai/recipes" \
      org.opencontainers.image.revision="cc790729a8a9362835cd01d14b8dc043eadc4f8c" \
      org.opencontainers.image.licenses="MIT" \
      ai.vonkforge.runtime-interface="v1"

USER 0:0
COPY licenses /opt/vonk/licenses
COPY qwen3-tts-1.7b-base/model.json /opt/vonk/tessera/examples/recipes/qwen3-tts-12hz-1-7b-base-exlr8-k4/model.json
COPY qwen3-tts-1.7b-base/overlays.json /opt/vonk/tessera/examples/recipes/qwen3-tts-12hz-1-7b-base-exlr8-k4/overlays.json
COPY --chmod=0755 tessera-serve /opt/vonk/bin/tessera-serve
RUN test -x /usr/local/bin/tesserax \
    && if ! getent group 10001 >/dev/null; then groupadd --gid 10001 vonk; fi \
    && if ! getent passwd 10001 >/dev/null; then \
         useradd --uid 10001 --gid 10001 --home-dir /outputs/cache/home --no-create-home --shell /usr/sbin/nologin vonk; fi

# The wrapper renders each selection the recipe launches with this image's tesserax and reads it back, as a start does (no
# GPU: the cpu backend only answers the hardware probe), so an engine the wrapper cannot drive fails this build.
RUN export HOME=/tmp/check XDG_CACHE_HOME=/tmp/check TESSERA_BACKEND=cpu \
    && /opt/vonk/bin/tessera-serve --recipe qwen3-tts-12hz-1-7b-base-exlr8-k4 --variant k4 --check \
    && rm -rf /tmp/check

# tessera keeps its compiled kernels, costs and checks under ~/.cache/tessera; HOME and the kernel cache are under
# /outputs/cache, the platform's writable state. The model and the speech tokenizer are used in place from the read-only
# /models mounts (the wrapper links the tokenizer into tessera's recipes cache, so nothing is fetched).
ENV HOME=/outputs/cache/home \
    XDG_CACHE_HOME=/outputs/cache \
    TESSERA_KERNEL_CACHE=/outputs/cache/tessera/kernels
WORKDIR /opt/vonk
USER 10001:10001
ENTRYPOINT []

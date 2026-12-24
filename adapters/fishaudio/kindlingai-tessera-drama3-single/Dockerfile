# KindlingAI's Drama 3 exlr8 bit300 recipe for one DGX Spark (kindlingai/recipes at commit cc790729, MIT, the directory
# https://github.com/kindlingai/recipes/tree/cc790729a8a9362835cd01d14b8dc043eadc4f8c/drama-3) runs tesserax, tessera's
# Rust server, with the creator's v2 model definition (model.json and overlays.json) (task "speech", manifest bit300) on
# KindlingAI's calibrated exlr8 release of Fish Audio Drama 3, serving streamed PCM and WAV on /v1/audio/speech and
# voice uploads on /v1/audio/voices. The kit needs tesserax 0.7.1 or newer; the recipe follows the promoted :latest
# release image (0.7.2), which meets it. This pins tessera's published release image ghcr.io/kindlingai/tessera, which
# the published-image follow moves. The kit patches nothing (its README pins tessera 0.7.1 or newer and installs it with
# an install script). This layer adds the creator's model.json and overlays.json of the model, byte for byte, at the
# path the placement wrapper reads (/opt/vonk/tessera/examples/recipes/<its name>), the wrapper at the platform's
# launcher path (byte-identical to adapters/_shared/ef2273c2-tessera-serve: tesserax renders the selection the recipe
# pins, its variant and components, into a recipe and serves it with the recipe's KV numbers), the licence texts and the
# non-root user.
# Base: the linux/arm64 image ghcr.io/kindlingai/tessera, by digest.
FROM ghcr.io/kindlingai/tessera@sha256:d9f4fb24ba633be50583640e66a1f750162567a5dbe791c97ea8258ba5c8878f

LABEL org.opencontainers.image.source="https://github.com/kindlingai/recipes" \
      org.opencontainers.image.revision="cc790729a8a9362835cd01d14b8dc043eadc4f8c" \
      org.opencontainers.image.licenses="MIT" \
      ai.vonkforge.runtime-interface="v1"

USER 0:0
COPY licenses /opt/vonk/licenses
COPY drama-3/model.json /opt/vonk/tessera/examples/recipes/drama-3-exlr8-bit300/model.json
COPY drama-3/overlays.json /opt/vonk/tessera/examples/recipes/drama-3-exlr8-bit300/overlays.json
COPY --chmod=0755 tessera-serve /opt/vonk/bin/tessera-serve
RUN test -x /usr/local/bin/tesserax \
    && if ! getent group 10001 >/dev/null; then groupadd --gid 10001 vonk; fi \
    && if ! getent passwd 10001 >/dev/null; then \
         useradd --uid 10001 --gid 10001 --home-dir /outputs/cache/home --no-create-home --shell /usr/sbin/nologin vonk; fi

# The wrapper renders each selection the recipe launches with this image's tesserax and reads it back, as a start does (no
# GPU: the cpu backend only answers the hardware probe), so an engine the wrapper cannot drive fails this build.
RUN export HOME=/tmp/check XDG_CACHE_HOME=/tmp/check TESSERA_BACKEND=cpu \
    && /opt/vonk/bin/tessera-serve --recipe drama-3-exlr8-bit300 --variant bit300 --check \
    && rm -rf /tmp/check

# tessera keeps its compiled kernels, costs and checks under ~/.cache/tessera; HOME and the kernel cache are under
# /outputs/cache, the platform's writable state, and so is the store of uploaded voices (TESSERA_VOICES_DIR; tessera's
# default is a temporary directory). The model is used in place from the read-only /models mounts.
ENV HOME=/outputs/cache/home \
    XDG_CACHE_HOME=/outputs/cache \
    TESSERA_KERNEL_CACHE=/outputs/cache/tessera/kernels \
    TESSERA_VOICES_DIR=/outputs/cache/tessera/voices
WORKDIR /opt/vonk
USER 10001:10001
ENTRYPOINT []

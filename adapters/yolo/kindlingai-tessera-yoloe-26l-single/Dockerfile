# KindlingAI's YOLOE-26L FP16 recipe for one DGX Spark (kindlingai/recipes at commit cc790729, MIT, the directory
# https://github.com/kindlingai/recipes/tree/cc790729a8a9362835cd01d14b8dc043eadc4f8c/yoloe-26l) runs tesserax,
# tessera's Rust server, with the creator's v2 model definition (model.json and overlays.json) (task "detect", open
# vocabulary) on the YOLOE-26L checkpoint in FP16 with the MobileCLIP2-B text encoder, answering POST /v1/detect. The
# kit needs tesserax 0.7.6 or newer and patches nothing; this pins the promoted release image (tag latest, v0.8.14). This
# pins tessera's published release image ghcr.io/kindlingai/tessera, which the published-image follow moves. This layer
# adds the creator's model.json and overlays.json of the model, byte for byte, at the path the placement wrapper reads
# (/opt/vonk/tessera/examples/recipes/<its name>), the wrapper at the platform's launcher path (byte-identical to
# adapters/_shared/ef2273c2-tessera-serve: tesserax renders the selection the recipe pins, its variant and components,
# into a recipe and serves it with the recipe's KV numbers), the licence texts and the non-root user.
# Base: the linux/arm64 image ghcr.io/kindlingai/tessera, by digest.
FROM ghcr.io/kindlingai/tessera@sha256:f3fb1ba099db66ed9f3aa956be57da427d289cefeef28b1ddd78b4f7739a7328

LABEL org.opencontainers.image.source="https://github.com/kindlingai/recipes" \
      org.opencontainers.image.revision="cc790729a8a9362835cd01d14b8dc043eadc4f8c" \
      org.opencontainers.image.licenses="MIT" \
      ai.vonkforge.runtime-interface="v1"

USER 0:0
COPY licenses /opt/vonk/licenses
COPY yoloe-26l/model.json /opt/vonk/tessera/examples/recipes/yoloe-26l-dgx-spark/model.json
COPY yoloe-26l/overlays.json /opt/vonk/tessera/examples/recipes/yoloe-26l-dgx-spark/overlays.json
COPY --chmod=0755 tessera-serve /opt/vonk/bin/tessera-serve
RUN test -x /usr/local/bin/tesserax \
    && if ! getent group 10001 >/dev/null; then groupadd --gid 10001 vonk; fi \
    && if ! getent passwd 10001 >/dev/null; then \
         useradd --uid 10001 --gid 10001 --home-dir /outputs/cache/home --no-create-home --shell /usr/sbin/nologin vonk; fi

# The wrapper renders each selection the recipe launches with this image's tesserax and reads it back, as a start does (no
# GPU: the cpu backend only answers the hardware probe), so an engine the wrapper cannot drive fails this build.
RUN export HOME=/tmp/check XDG_CACHE_HOME=/tmp/check TESSERA_BACKEND=cpu \
    && /opt/vonk/bin/tessera-serve --recipe yoloe-26l-dgx-spark --variant 640 --check \
    && rm -rf /tmp/check

# tessera keeps its compiled kernels, costs and checks under ~/.cache/tessera; HOME and the kernel cache are under
# /outputs/cache, the platform's writable state. The checkpoint and the text encoder are used in place from the read-only
# /models mounts (the wrapper links the encoder into tessera's recipes cache, so nothing is fetched).
ENV HOME=/outputs/cache/home \
    XDG_CACHE_HOME=/outputs/cache \
    TESSERA_KERNEL_CACHE=/outputs/cache/tessera/kernels
WORKDIR /opt/vonk
USER 10001:10001
ENTRYPOINT []

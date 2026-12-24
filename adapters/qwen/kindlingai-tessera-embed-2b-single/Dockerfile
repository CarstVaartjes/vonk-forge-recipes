# KindlingAI's Qwen3-VL-Embedding 2B EXLR8 K4 recipe for one DGX Spark (kindlingai/recipes at commit cc790729, MIT, the
# directory https://github.com/kindlingai/recipes/tree/cc790729a8a9362835cd01d14b8dc043eadc4f8c/qwen3-vl-embedding-2b)
# runs tesserax, tessera's Rust server, with the creator's v2 model definition (model.json and overlays.json) (task
# "embed") on KindlingAI's exlr8 K4 release, answering POST /v1/embeddings. The kit needs tesserax 0.7.2 or newer and
# patches nothing; this pins the promoted release image (tag latest, v0.8.14). This pins tessera's published release
# image ghcr.io/kindlingai/tessera, which the published-image follow moves. This layer adds the creator's model.json and
# overlays.json of the model, byte for byte, at the path the placement wrapper reads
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
COPY qwen3-vl-embedding-2b/model.json /opt/vonk/tessera/examples/recipes/qwen3-vl-embedding-2b-dgx-spark/model.json
COPY qwen3-vl-embedding-2b/overlays.json /opt/vonk/tessera/examples/recipes/qwen3-vl-embedding-2b-dgx-spark/overlays.json
COPY --chmod=0755 tessera-serve /opt/vonk/bin/tessera-serve
RUN test -x /usr/local/bin/tesserax \
    && if ! getent group 10001 >/dev/null; then groupadd --gid 10001 vonk; fi \
    && if ! getent passwd 10001 >/dev/null; then \
         useradd --uid 10001 --gid 10001 --home-dir /outputs/cache/home --no-create-home --shell /usr/sbin/nologin vonk; fi

# The wrapper renders each selection the recipe launches with this image's tesserax and reads it back, as a start does (no
# GPU: the cpu backend only answers the hardware probe), so an engine the wrapper cannot drive fails this build.
RUN export HOME=/tmp/check XDG_CACHE_HOME=/tmp/check TESSERA_BACKEND=cpu \
    && /opt/vonk/bin/tessera-serve --recipe qwen3-vl-embedding-2b-dgx-spark --variant k4 --check \
    && rm -rf /tmp/check

# tessera keeps its compiled kernels, costs and checks under ~/.cache/tessera; HOME and the kernel cache are under
# /outputs/cache, the platform's writable state. The model is used in place from the read-only /models mounts.
ENV HOME=/outputs/cache/home \
    XDG_CACHE_HOME=/outputs/cache \
    TESSERA_KERNEL_CACHE=/outputs/cache/tessera/kernels
WORKDIR /opt/vonk
USER 10001:10001
ENTRYPOINT []

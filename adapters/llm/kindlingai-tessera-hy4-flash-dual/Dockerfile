# KindlingAI's Hy4-flash EXLR8 k4 recipe for two DGX Sparks (kindlingai/recipes at commit cc790729, MIT, the directory
# https://github.com/kindlingai/recipes/tree/cc790729a8a9362835cd01d14b8dc043eadc4f8c/hy4-flash) runs tesserax,
# tessera's Rust server, with the creator's v2 model definition (model.json and overlays.json) on KindlingAI's exlr8
# release of Hy4-flash at its k4 manifest (revision af09847a, the prepacked MXFP8 dense files), tensor-parallel over
# both Sparks (--moe tp --sums arx). The kit's notes require tessera v0.8.0 or newer; this pins tessera's published
# release image ghcr.io/kindlingai/tessera (0.8.1, the release the other KindlingAI tessera recipes run), which the
# published-image follow moves. The kit names no image (its README installs tessera with install.sh) and patches
# nothing. This layer adds the creator's model.json and overlays.json of the model, byte for byte, at the path the
# placement wrapper reads (/opt/vonk/tessera/examples/recipes/<its name>), the wrapper at the platform's launcher path
# (byte-identical to adapters/_shared/23f0641a-tessera-serve: tesserax renders the selection the recipe pins, its
# variant and components, into a recipe and serves it with the recipe's KV numbers), the licence texts and the non-root
# user.
# Base: the linux/arm64 image ghcr.io/kindlingai/tessera, by digest.
FROM ghcr.io/kindlingai/tessera@sha256:b0f9af1d7af34686e6ffc0cd9cb02eab9c70b0e8e6cf4ee2efb3d63ad34782f7

LABEL org.opencontainers.image.source="https://github.com/kindlingai/recipes" \
      org.opencontainers.image.revision="cc790729a8a9362835cd01d14b8dc043eadc4f8c" \
      org.opencontainers.image.licenses="MIT" \
      ai.vonkforge.runtime-interface="v1"

USER 0:0
COPY licenses /opt/vonk/licenses
COPY hy4-flash/model.json /opt/vonk/tessera/examples/recipes/hy4-flash-gb10x2/model.json
COPY hy4-flash/overlays.json /opt/vonk/tessera/examples/recipes/hy4-flash-gb10x2/overlays.json
COPY --chmod=0755 tessera-serve /opt/vonk/bin/tessera-serve
RUN test -x /usr/local/bin/tesserax \
    && if ! getent group 10001 >/dev/null; then groupadd --gid 10001 vonk; fi \
    && if ! getent passwd 10001 >/dev/null; then \
         useradd --uid 10001 --gid 10001 --home-dir /outputs/cache/home --no-create-home --shell /usr/sbin/nologin vonk; fi

# tessera keeps its compiled kernels, costs and checks under ~/.cache/tessera; HOME and the kernel cache are under
# /outputs/cache, the platform's writable state. The model is used in place from the read-only /models mounts.
ENV HOME=/outputs/cache/home \
    XDG_CACHE_HOME=/outputs/cache \
    TESSERA_KERNEL_CACHE=/outputs/cache/tessera/kernels
WORKDIR /opt/vonk
USER 10001:10001
ENTRYPOINT []

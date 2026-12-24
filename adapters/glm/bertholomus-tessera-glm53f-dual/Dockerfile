# bertholomus' GLM-5.3-Flash EXLR8 bit349 recipe for two DGX Sparks (bertholomus/glm-5.3-flash-exlr8-tessera, Apache-2.0, the directory
# https://github.com/bertholomus/glm-5.3-flash-exlr8-tessera/tree/0e055ee4c27752443fba80bd282db4037d085630/dgx-spark-2x)
# runs tesserax, tessera's Rust server, with the creator's recipe.toml on KindlingAI's EXLR8 weights and the KFly v0.2 drafter.
# The creator starts one tesserax process per Spark with --rank, --peers and --verbs; the wrapper adds them from what the
# platform gives a run on more than one Spark.
# The recipe needs tesserax 0.8.20 or newer (its min_tesserax); this pins tessera's published release image
# ghcr.io/kindlingai/tessera, which the published-image follow moves. The creator names no image (its README installs
# tesserax from npm) and patches nothing. This layer adds the creator's recipe.toml, byte for byte, at the path the
# placement wrapper reads (/opt/vonk/tessera/examples/recipes/<its name>), the wrapper at the platform's launcher path
# (byte-identical to adapters/_shared/d969ab4b-tessera-serve: a flat recipe.toml states its own KV pool and dtype, so
# nothing is rendered), the licence texts and the non-root user.
# Base: the linux/arm64 image ghcr.io/kindlingai/tessera, by digest.
FROM ghcr.io/kindlingai/tessera@sha256:f3fb1ba099db66ed9f3aa956be57da427d289cefeef28b1ddd78b4f7739a7328

LABEL org.opencontainers.image.source="https://github.com/bertholomus/glm-5.3-flash-exlr8-tessera" \
      org.opencontainers.image.revision="0e055ee4c27752443fba80bd282db4037d085630" \
      org.opencontainers.image.licenses="Apache-2.0" \
      ai.vonkforge.runtime-interface="v1"

USER 0:0
COPY licenses /opt/vonk/licenses
COPY dgx-spark-2x/recipe.toml /opt/vonk/tessera/examples/recipes/glm53f-bit349-gb10x2/recipe.toml
COPY --chmod=0755 tessera-serve /opt/vonk/bin/tessera-serve
RUN test -x /usr/local/bin/tesserax \
    && if ! getent group 10001 >/dev/null; then groupadd --gid 10001 vonk; fi \
    && if ! getent passwd 10001 >/dev/null; then \
         useradd --uid 10001 --gid 10001 --home-dir /outputs/cache/home --no-create-home --shell /usr/sbin/nologin vonk; fi

# tessera keeps its compiled kernels, costs and checks under ~/.cache/tessera; HOME and the kernel cache are under
# /outputs/cache, the platform's writable state. The model and the drafter are used in place from the read-only /models
# mounts (the wrapper links the drafter into tessera's recipes cache, so nothing is fetched).
ENV HOME=/outputs/cache/home \
    XDG_CACHE_HOME=/outputs/cache \
    TESSERA_KERNEL_CACHE=/outputs/cache/tessera/kernels
WORKDIR /opt/vonk
USER 10001:10001
ENTRYPOINT []

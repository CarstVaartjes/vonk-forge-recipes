# bertholomus' GLM-5.3 EXLR8 qh322 recipe for four DGX Sparks (bertholomus/glm-5.3-exlr8-tessera, Apache-2.0, the directory
# https://github.com/bertholomus/glm-5.3-exlr8-tessera/tree/6838ad95986dfcee44a40bc3d4aaff298243faa4/dgx-spark-4x)
# runs tesserax, tessera's Rust server, with the creator's recipe.toml on KindlingAI's EXLR8 1.0 weights, the KFly drafter
# (its target-vocabulary overlay paired by sha256) and KindlingAI's GLM-5.3 vision tower.
# The creator starts one tesserax process per Spark with --rank, --peers and --verbs; the wrapper adds them from what the
# platform gives a run on more than one Spark.
# The recipe needs tesserax 0.8.20 or newer (its min_tesserax); this pins tessera's published release image
# ghcr.io/kindlingai/tessera, which the published-image follow moves. The creator names no image (its README installs
# tesserax from npm) and patches nothing. This layer adds the creator's recipe.toml, byte for byte, at the path the
# placement wrapper reads (/opt/vonk/tessera/examples/recipes/<its name>), the wrapper at the platform's launcher path
# (byte-identical to adapters/_shared/d969ab4b-tessera-serve: a flat recipe.toml states its own KV pool and dtype, so
# nothing is rendered), the licence texts and the non-root user.
# Base: the linux/arm64 image ghcr.io/kindlingai/tessera, by digest.
FROM ghcr.io/kindlingai/tessera@sha256:04fda268304f30fe7ce73a71afacbe6b597fd91498ccce6e27a9da258e87435f

LABEL org.opencontainers.image.source="https://github.com/bertholomus/glm-5.3-exlr8-tessera" \
      org.opencontainers.image.revision="6838ad95986dfcee44a40bc3d4aaff298243faa4" \
      org.opencontainers.image.licenses="Apache-2.0" \
      ai.vonkforge.runtime-interface="v1"

USER 0:0
COPY licenses /opt/vonk/licenses
COPY dgx-spark-4x/recipe.toml /opt/vonk/tessera/examples/recipes/glm53-qh322-gb10x4/recipe.toml
COPY --chmod=0755 tessera-serve /opt/vonk/bin/tessera-serve
RUN test -x /usr/local/bin/tesserax \
    && if ! getent group 10001 >/dev/null; then groupadd --gid 10001 vonk; fi \
    && if ! getent passwd 10001 >/dev/null; then \
         useradd --uid 10001 --gid 10001 --home-dir /outputs/cache/home --no-create-home --shell /usr/sbin/nologin vonk; fi

# tessera keeps its compiled kernels, costs and checks under ~/.cache/tessera; HOME and the kernel cache are under
# /outputs/cache, the platform's writable state. The model, the drafter and the vision tower are used in place from
# the read-only /models mounts (the wrapper links the last two into tessera's recipes cache, so nothing is fetched).
ENV HOME=/outputs/cache/home \
    XDG_CACHE_HOME=/outputs/cache \
    TESSERA_KERNEL_CACHE=/outputs/cache/tessera/kernels
WORKDIR /opt/vonk
USER 10001:10001
ENTRYPOINT []

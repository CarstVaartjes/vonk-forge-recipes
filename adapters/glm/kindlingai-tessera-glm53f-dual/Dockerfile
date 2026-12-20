# KindlingAI's GLM-5.3-Flash EXLR8 recipe for two DGX Spark (kindlingai/recipes, MIT, the directory
# https://github.com/kindlingai/recipes/tree/a758e64cd103dfda0718ff049af5cae757e75d32/glm-5.3-flash/dgx-spark/2x/exlr8-tessera)
# runs tesserax, tessera's Rust server, with the creator's recipe.toml on KindlingAI's unified exlr8 release of
# GLM-5.3-Flash (its v0.3 branch; default manifest bit429 and profile fast bit349, both on the MXFP8 dense tier) and the
# GLM-5.3-Flash DFlash2 drafter, tensor-parallel over both Sparks (--moe tp --sums arx --sum-wire bf16).
# The kit needs tesserax 0.8.3 or newer (its kindling.json).
# This pins tessera's published release image ghcr.io/kindlingai/tessera, which the published-image follow moves. The kit
# names no image (its README installs tessera with install.sh) and patches nothing. This layer adds the creator's
# recipe.toml, byte for byte, at the path the placement wrapper reads (/opt/vonk/tessera/examples/recipes/<its name>), the
# wrapper at the platform's launcher path (the copy that also reads a [weights.extra] table, which this kit's recipe.toml
# uses, and takes the KV pool as an argument: adapters/_shared/8974542d-tessera-serve; the kit's generated recipe.toml sets a 262,208-token pool, so the recipe passes the creator's measured pool of each preset), the licence texts and the non-root user.
# Base: the linux/arm64 image ghcr.io/kindlingai/tessera, by digest.
FROM ghcr.io/kindlingai/tessera@sha256:a619948dce6bda4104242ea00996fd61eebf4aabfd027bbb6c66564dbde15c01

LABEL org.opencontainers.image.source="https://github.com/kindlingai/recipes" \
      org.opencontainers.image.revision="a758e64cd103dfda0718ff049af5cae757e75d32" \
      org.opencontainers.image.licenses="MIT" \
      ai.vonkforge.runtime-interface="v1"

USER 0:0
COPY licenses /opt/vonk/licenses
COPY glm-5.3-flash/dgx-spark/2x/exlr8-tessera/recipe.toml /opt/vonk/tessera/examples/recipes/glm53f-spark-2x/recipe.toml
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

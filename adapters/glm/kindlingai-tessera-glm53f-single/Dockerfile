# KindlingAI's GLM-5.3-Flash EXLR8 recipe for one DGX Spark (kindlingai/recipes at commit d8f9f7f4, MIT, the directory
# https://github.com/kindlingai/recipes/tree/ce3e796ce49501493b4c2332cabfb29b80897414/glm-5.3-flash/dgx-spark/1x/exlr8-tessera)
# runs tesserax, tessera's Rust server, with the creator's recipe.toml on KindlingAI's exlr8 release of GLM-5.3-Flash
# (default manifest bit248-opt, profile fast bit201-k4sh) and the GLM-5.3-Flash DFlash2 drafter. The kit needs tesserax
# 0.6.2 or newer (main ce110c73+, its pull requests #2270, #2274, #2285 and #2202).
# This pins tessera's published release image ghcr.io/kindlingai/tessera:v0.6.2 (its OCI revision label is 815a1757, the
# v0.6.2 tag), which the published-image follow moves. The kit names no image (its README installs tessera with
# install.sh) and patches nothing. This layer adds the creator's recipe.toml, byte for byte,
# at the path the placement wrapper reads (/opt/vonk/tessera/examples/recipes/<its name>), the wrapper at the platform's
# launcher path (byte-identical to adapters/llm/kindlingai-tessera/tessera-serve), the licence texts and the non-root user.
# Base: the linux/arm64 image ghcr.io/kindlingai/tessera:v0.6.2, by digest.
FROM ghcr.io/kindlingai/tessera@sha256:6dc3c4569e58767bcce85b9151d40941fa7bbb8ebcc8c6f0bd2be2886c323736

LABEL org.opencontainers.image.source="https://github.com/kindlingai/recipes" \
      org.opencontainers.image.revision="ce3e796ce49501493b4c2332cabfb29b80897414" \
      org.opencontainers.image.licenses="MIT" \
      ai.vonkforge.runtime-interface="v1"

USER 0:0
COPY licenses /opt/vonk/licenses
COPY glm-5.3-flash/dgx-spark/1x/exlr8-tessera/recipe.toml /opt/vonk/tessera/examples/recipes/glm53f-spark/recipe.toml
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

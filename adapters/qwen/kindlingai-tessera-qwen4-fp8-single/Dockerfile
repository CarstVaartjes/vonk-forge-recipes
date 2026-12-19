# KindlingAI's Qwen4-35B-A3B official-FP8 recipe for one DGX Spark (kindlingai/recipes at commit ba5d935c, MIT, the directory
# https://github.com/kindlingai/recipes/tree/6c4af24c91c40dce306f0d410649ee9abdb58475/qwen4-35b-a3b/dgx-spark/1x/fp8-tessera)
# runs tesserax, tessera's Rust server, with the creator's recipe.toml on Qwen's official FP8 checkpoint (MXFP8 experts and
# head, BF16 compute, FP8 KV) and KindlingAI's EXLR8 k4 DFlash2 drafter. The kit requires tesserax 0.8.0 or newer. This pins
# tessera's v0.8.0 release image ghcr.io/kindlingai/tessera, which the published-image follow moves. The kit names no image
# (its README installs tessera with install.sh) and patches nothing. This layer adds the creator's recipe.toml, byte for byte,
# at the path the placement wrapper reads (/opt/vonk/tessera/examples/recipes/<its name>), the wrapper at the platform's
# launcher path (byte-identical to adapters/llm/kindlingai-tessera/tessera-serve), the licence texts and the non-root user.
# Base: the linux/arm64 image ghcr.io/kindlingai/tessera, by digest.
FROM ghcr.io/kindlingai/tessera@sha256:abe5d30c1d13bf8fea73e0f35d77b81f388c25e30901cd08e1b92c2e4ff12670

LABEL org.opencontainers.image.source="https://github.com/kindlingai/recipes" \
      org.opencontainers.image.revision="6c4af24c91c40dce306f0d410649ee9abdb58475" \
      org.opencontainers.image.licenses="MIT" \
      ai.vonkforge.runtime-interface="v1"

USER 0:0
COPY licenses /opt/vonk/licenses
COPY qwen4-35b-a3b/dgx-spark/1x/fp8-tessera/recipe.toml /opt/vonk/tessera/examples/recipes/qwen4-35b-a3b-fp8-spark/recipe.toml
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

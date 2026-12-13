# KindlingAI's Amazon Ergo EXLR8 2.5 recipe for four DGX Sparks (kindlingai/recipes at commit cf9587dc, MIT, the directory
# https://github.com/kindlingai/recipes/tree/f3e491f5befa2491d01484e19d07c65b5af9f119/amazon-ergo/dgx-spark/4x/exlr8-tessera)
# runs tesserax, tessera's Rust server, with the creator's recipe.toml on KindlingAI's exlr8 release of Amazon Ergo at its
# exlr8-2p5 manifest (the k2.5 release, promoted to main) with the co-located DFlash drafter of the same repository, expert-parallel over
# four Sparks (--moe ep --sums arx --sum-wire fp8). The kit needs tesserax 0.6.6 or newer (the creator measured on
# v0.6.6, ea686aa). This pins tessera's published release image ghcr.io/kindlingai/tessera, which the published-image follow moves. The kit names no image (its README installs
# tessera with install.sh) and patches nothing. This layer adds the creator's recipe.toml, byte for byte, at the path the
# placement wrapper reads (/opt/vonk/tessera/examples/recipes/<its name>), the wrapper at the platform's launcher path
# (byte-identical to adapters/llm/kindlingai-tessera/tessera-serve), the licence texts and the non-root user.
# Base: the linux/arm64 image ghcr.io/kindlingai/tessera, by digest.
FROM ghcr.io/kindlingai/tessera@sha256:df8169e25ae6d312bf9730f0f49543d615ce7225e3ab49258fcb90594c434c3b

LABEL org.opencontainers.image.source="https://github.com/kindlingai/recipes" \
      org.opencontainers.image.revision="f3e491f5befa2491d01484e19d07c65b5af9f119" \
      org.opencontainers.image.licenses="MIT" \
      ai.vonkforge.runtime-interface="v1"

USER 0:0
COPY licenses /opt/vonk/licenses
COPY amazon-ergo/dgx-spark/4x/exlr8-tessera/recipe.toml /opt/vonk/tessera/examples/recipes/amazon-ergo-gb10x4/recipe.toml
COPY --chmod=0755 tessera-serve /opt/vonk/bin/tessera-serve
RUN test -x /usr/local/bin/tesserax \
    && if ! getent group 10001 >/dev/null; then groupadd --gid 10001 vonk; fi \
    && if ! getent passwd 10001 >/dev/null; then \
         useradd --uid 10001 --gid 10001 --home-dir /outputs/cache/home --no-create-home --shell /usr/sbin/nologin vonk; fi

# tessera keeps its compiled kernels, costs and checks under ~/.cache/tessera; HOME and the kernel cache are under
# /outputs/cache, the platform's writable state. The model and its drafter are used in place from the read-only /models mounts.
ENV HOME=/outputs/cache/home \
    XDG_CACHE_HOME=/outputs/cache \
    TESSERA_KERNEL_CACHE=/outputs/cache/tessera/kernels
WORKDIR /opt/vonk
USER 10001:10001
ENTRYPOINT []

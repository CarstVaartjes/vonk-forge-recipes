# KindlingAI's Qwen3-VL-Embedding 8B EXLR8 K4 recipe for one DGX Spark (kindlingai/recipes at commit f3e491f5, MIT, the directory
# https://github.com/kindlingai/recipes/tree/f3e491f5befa2491d01484e19d07c65b5af9f119/qwen3-vl-embedding-8b/dgx-spark/1x/exlr8-tessera)
# runs tesserax, tessera's Rust server, with the creator's recipe.toml (task "embed") on KindlingAI's exlr8 K4 release,
# answering POST /v1/embeddings. The kit needs tesserax 0.7.2 or newer and patches nothing; this pins the promoted release
# image (tag latest, v0.7.7). This pins tessera's published release image ghcr.io/kindlingai/tessera, which the
# published-image follow moves. This layer adds the creator's recipe.toml, byte for byte, at the path the placement wrapper
# reads (/opt/vonk/tessera/examples/recipes/<its name>), the wrapper at the platform's launcher path (byte-identical to
# adapters/llm/kindlingai-tessera/tessera-serve), the licence texts and the non-root user.
# Base: the linux/arm64 image ghcr.io/kindlingai/tessera, by digest.
FROM ghcr.io/kindlingai/tessera@sha256:df8169e25ae6d312bf9730f0f49543d615ce7225e3ab49258fcb90594c434c3b

LABEL org.opencontainers.image.source="https://github.com/kindlingai/recipes" \
      org.opencontainers.image.revision="f3e491f5befa2491d01484e19d07c65b5af9f119" \
      org.opencontainers.image.licenses="MIT" \
      ai.vonkforge.runtime-interface="v1"

USER 0:0
COPY licenses /opt/vonk/licenses
COPY qwen3-vl-embedding-8b/dgx-spark/1x/exlr8-tessera/recipe.toml /opt/vonk/tessera/examples/recipes/qwen3-vl-embedding-8b-dgx-spark/recipe.toml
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

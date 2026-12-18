# KindlingAI's Qwen3-VL-Embedding 2B EXLR8 K4 recipe for one DGX Spark (kindlingai/recipes at commit 7082fe46, MIT, the directory
# https://github.com/kindlingai/recipes/tree/d83c36af0b50928c0c9ef42c5dab314ff80778c3/qwen3-vl-embedding-2b/dgx-spark/1x/exlr8-tessera)
# runs tesserax, tessera's Rust server, with the creator's recipe.toml (task "embed") on KindlingAI's exlr8 K4 release,
# answering POST /v1/embeddings. The kit needs tesserax 0.7.2 or newer and patches nothing; this pins the promoted release
# image (tag latest, v0.8.0). This pins tessera's published release image ghcr.io/kindlingai/tessera, which the
# published-image follow moves. This layer adds the creator's recipe.toml, byte for byte, at the path the placement wrapper
# reads (/opt/vonk/tessera/examples/recipes/<its name>), the wrapper at the platform's launcher path (byte-identical to
# adapters/llm/kindlingai-tessera/tessera-serve), the licence texts and the non-root user.
# Base: the linux/arm64 image ghcr.io/kindlingai/tessera, by digest.
FROM ghcr.io/kindlingai/tessera@sha256:d2322ef4ee8d5758767fbc9fa1dc27a4619ea92c9c8a3e231f51eff54fa3d60b

LABEL org.opencontainers.image.source="https://github.com/kindlingai/recipes" \
      org.opencontainers.image.revision="d83c36af0b50928c0c9ef42c5dab314ff80778c3" \
      org.opencontainers.image.licenses="MIT" \
      ai.vonkforge.runtime-interface="v1"

USER 0:0
COPY licenses /opt/vonk/licenses
COPY qwen3-vl-embedding-2b/dgx-spark/1x/exlr8-tessera/recipe.toml /opt/vonk/tessera/examples/recipes/qwen3-vl-embedding-2b-dgx-spark/recipe.toml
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

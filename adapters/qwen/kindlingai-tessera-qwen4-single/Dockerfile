# KindlingAI's Qwen4-35B-A3B tessera recipe for one DGX Spark (kindlingai/recipes at commit 174ee311, MIT, the directory
# https://github.com/kindlingai/recipes/tree/174ee3119cf65dc2e4fdaf22a61706c31db3dd0f/qwen4-35b-a3b/dgx-spark/1x/bf16-tessera)
# runs tesserax, tessera's Rust server, with the creator's recipe.toml on Qwen's BF16 release. The recipe needs tessera
# main c834e68b or newer (PRs #1858, #1869, #1870 and #1871; README "Engine pin"); this pins tessera's published
# release image ghcr.io/kindlingai/tessera:v0.5.6 (its OCI revision label is 3d177e76, the v0.5.6 tag, which contains
# c834e68b), which the published-image follow moves. The kit names no image (its README installs tessera with
# install.sh) and patches nothing. This layer adds the creator's recipe.toml, byte for byte,
# at the path the placement wrapper reads (/opt/vonk/tessera/examples/recipes/<its name>), the wrapper at the platform's
# launcher path (byte-identical to adapters/llm/kindlingai-tessera/tessera-serve), the licence texts and the non-root user.
# Base: the linux/arm64 image ghcr.io/kindlingai/tessera:v0.5.6, by digest.
FROM ghcr.io/kindlingai/tessera@sha256:12850d832b43f23a3150fda8575fe0aab6e628bb88c6b2c0a5b8114b30251adb

LABEL org.opencontainers.image.source="https://github.com/kindlingai/recipes" \
      org.opencontainers.image.revision="174ee3119cf65dc2e4fdaf22a61706c31db3dd0f" \
      org.opencontainers.image.licenses="MIT" \
      ai.vonkforge.runtime-interface="v1"

USER 0:0
COPY licenses /opt/vonk/licenses
COPY qwen4-35b-a3b/dgx-spark/1x/bf16-tessera/recipe.toml /opt/vonk/tessera/examples/recipes/qwen4-35b-a3b-gb10x1/recipe.toml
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

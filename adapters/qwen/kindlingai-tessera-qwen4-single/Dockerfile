# KindlingAI's Qwen4-35B-A3B tessera recipe for one DGX Spark (kindlingai/recipes at commit e7cc8878, MIT, the directory
# https://github.com/kindlingai/recipes/tree/e7cc8878fcd84919754379ba991c88d217cbf053/qwen4-35b-a3b/dgx-spark/1x/bf16-tessera)
# runs tesserax, tessera's Rust server, with the creator's recipe.toml on Qwen's BF16 release. The recipe needs tessera
# main 6068d7c6 (PRs #1842, #1844, #1845, #1851, #1852, #1853 and #1854; README "Engine pin"), newer than the promoted
# :latest (v0.5.0) and the newest release (v0.5.5), so this pins the image tessera's CI built from that commit,
# ghcr.io/kindlingai/tessera:sha-6068d7c6b4a7 (its OCI revision label is that commit). The kit names no image (its
# README installs tessera with install.sh) and patches nothing. This layer adds the creator's recipe.toml, byte for byte,
# at the path the placement wrapper reads (/opt/vonk/tessera/examples/recipes/<its name>), the wrapper at the platform's
# launcher path (byte-identical to adapters/llm/kindlingai-tessera/tessera-serve), the licence texts and the non-root user.
# Base: the linux/arm64 image ghcr.io/kindlingai/tessera:sha-6068d7c6b4a7, by digest.
FROM ghcr.io/kindlingai/tessera@sha256:1d8e011c80c859c251760d1b0b7da90121b953c9724374135f5e96ff09666c23

LABEL org.opencontainers.image.source="https://github.com/kindlingai/recipes" \
      org.opencontainers.image.revision="e7cc8878fcd84919754379ba991c88d217cbf053" \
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

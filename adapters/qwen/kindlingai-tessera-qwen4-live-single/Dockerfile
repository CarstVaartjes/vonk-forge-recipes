# KindlingAI's Qwen4-35B-A3B live voice recipe for one DGX Spark (kindlingai/recipes at commit 7b2326aa, MIT, the directory
# https://github.com/kindlingai/recipes/tree/7b2326aa60d236748325c91538e0a267ea8c0d49/qwen4-35b-a3b-live/dgx-spark/1x/exlr8-tessera)
# runs tesserax, tessera's Rust server, with the creator's recipe.toml (task "live") on KindlingAI's exlr8 release of Qwen4-35B-A3B at
# its k4 manifest, with its Nemotron 3.5 streaming ASR and Drama-3 speech repositories, all resident in one process behind the OpenAI
# Realtime WebSocket at /v1/realtime. The kit requires tesserax 0.8.0 or newer (its kindling.json and recipe.toml name it); this pins
# tessera's v0.8.10 release image ghcr.io/kindlingai/tessera, by digest. The kit names no image (its README installs tessera with
# install.sh) and patches nothing. This layer adds the creator's recipe.toml, byte for byte, at the path the placement wrapper reads
# (/opt/vonk/tessera/examples/recipes/<its name>), the wrapper at the platform's launcher path (the copy that also reads a
# [weights.extra] table, which this kit's recipe.toml uses: adapters/_shared/d969ab4b-tessera-serve), the licence texts and the
# non-root user.
# Base: the linux/arm64 image ghcr.io/kindlingai/tessera, by digest.
FROM ghcr.io/kindlingai/tessera@sha256:abe5d30c1d13bf8fea73e0f35d77b81f388c25e30901cd08e1b92c2e4ff12670

LABEL org.opencontainers.image.source="https://github.com/kindlingai/recipes" \
      org.opencontainers.image.revision="7b2326aa60d236748325c91538e0a267ea8c0d49" \
      org.opencontainers.image.licenses="MIT" \
      ai.vonkforge.runtime-interface="v1"

USER 0:0
COPY licenses /opt/vonk/licenses
COPY qwen4-35b-a3b-live/dgx-spark/1x/exlr8-tessera/recipe.toml /opt/vonk/tessera/examples/recipes/qwen4-35b-a3b-live-gb10x1/recipe.toml
COPY --chmod=0755 tessera-serve /opt/vonk/bin/tessera-serve
RUN test -x /usr/local/bin/tesserax \
    && if ! getent group 10001 >/dev/null; then groupadd --gid 10001 vonk; fi \
    && if ! getent passwd 10001 >/dev/null; then \
         useradd --uid 10001 --gid 10001 --home-dir /outputs/cache/home --no-create-home --shell /usr/sbin/nologin vonk; fi

# tessera keeps its compiled kernels, costs and checks under ~/.cache/tessera; HOME and the kernel cache are under
# /outputs/cache, the platform's writable state. The three repositories are used in place from the read-only /models mounts
# (the wrapper links the ASR and speech ones into tessera's recipes cache, so nothing is fetched).
ENV HOME=/outputs/cache/home \
    XDG_CACHE_HOME=/outputs/cache \
    TESSERA_KERNEL_CACHE=/outputs/cache/tessera/kernels
WORKDIR /opt/vonk
USER 10001:10001
ENTRYPOINT []

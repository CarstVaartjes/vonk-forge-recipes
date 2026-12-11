# KindlingAI's Qwen4-35B-A3B EXLR8 k4 recipe for one DGX Spark (kindlingai/recipes at commit 143d147a, MIT, the directory
# https://github.com/kindlingai/recipes/tree/143d147a5a681fb94be6ccd466a23c27b5605d87/qwen4-35b-a3b/dgx-spark/1x/exlr8-tessera)
# runs tesserax, tessera's Rust server, with the creator's recipe.toml on KindlingAI's exlr8 release of Qwen4-35B-A3B at its
# k4 manifest (the small-PLE revision of the kit's [profile.small.weights], run with --profile small; the profile's other weights file is the 10.56 GB nf4_row n-gram table instead of the 40.96 GB BF16 one; MXFP8 head) and KindlingAI's EXLR8 k4 DFlash2 drafter. The kit
# requires tesserax 0.7.0 or newer (the creator verified it on the tagged v0.7.0, 99820fc1). This pins tessera's v0.7.0 release image ghcr.io/kindlingai/tessera (the kit's floor; :latest is still v0.6.11), which the published-image follow moves once the creator promotes it. The kit names no
# image (its README installs tessera with install.sh) and patches nothing. This layer adds the creator's recipe.toml, byte
# for byte, at the path the placement wrapper reads (/opt/vonk/tessera/examples/recipes/<its name>), the wrapper at the
# platform's launcher path (byte-identical to adapters/llm/kindlingai-tessera/tessera-serve), the licence texts and the
# non-root user.
# Base: the linux/arm64 image ghcr.io/kindlingai/tessera, by digest.
FROM ghcr.io/kindlingai/tessera@sha256:b9d4e020c0a7e71e512d237857a86b488e7f529bac8362dd0e0f6f8420cd7208

LABEL org.opencontainers.image.source="https://github.com/kindlingai/recipes" \
      org.opencontainers.image.revision="143d147a5a681fb94be6ccd466a23c27b5605d87" \
      org.opencontainers.image.licenses="MIT" \
      ai.vonkforge.runtime-interface="v1"

USER 0:0
COPY licenses /opt/vonk/licenses
COPY qwen4-35b-a3b/dgx-spark/1x/exlr8-tessera/recipe.toml /opt/vonk/tessera/examples/recipes/qwen4-35b-a3b-exlr8-gb10x1/recipe.toml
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

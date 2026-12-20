# KindlingAI's Qwen4-35B-A3B EXLR8 recipe for one DGX Spark (kindlingai/recipes at commit a758e64c, MIT, the directory
# https://github.com/kindlingai/recipes/tree/a758e64cd103dfda0718ff049af5cae757e75d32/qwen4-35b-a3b/dgx-spark/1x/exlr8-tessera)
# runs tesserax, tessera's Rust server, with the creator's recipe.toml on KindlingAI's exlr8 release of Qwen4-35B-A3B at its
# bit555 manifest (the EXLR8 v2 revision of the kit's [weights]: 5.55 bits a weight, MXFP8 weights and head, BF16 KV, the checkpoint's own MTP=3 speculation, no drafter). The kit
# requires tesserax 0.8.2 or newer (the creator verified it on the tagged v0.8.2). This pins tessera's v0.8.14 release image ghcr.io/kindlingai/tessera. The kit names no
# image (its README installs tessera with install.sh) and patches nothing. This layer adds the creator's recipe.toml, byte
# for byte, at the path the placement wrapper reads (/opt/vonk/tessera/examples/recipes/<its name>), the wrapper at the
# platform's launcher path (the copy that also reads a [profile.small.weights.extra] table, which this kit's recipe.toml
# uses, and takes the KV dtype and pool as arguments: adapters/_shared/982e9a70-tessera-serve; the kit's generated recipe.toml sets FP8 KV and a
# 262,208-token pool, which the creator's measured BF16 setup is not, so the recipe passes --kv-dtype bf16 and the measured pool), the licence texts and the non-root user.
# Base: the linux/arm64 image ghcr.io/kindlingai/tessera, by digest.
FROM ghcr.io/kindlingai/tessera@sha256:a619948dce6bda4104242ea00996fd61eebf4aabfd027bbb6c66564dbde15c01

LABEL org.opencontainers.image.source="https://github.com/kindlingai/recipes" \
      org.opencontainers.image.revision="a758e64cd103dfda0718ff049af5cae757e75d32" \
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
# /outputs/cache, the platform's writable state. The model is used in place from the read-only /models mount.
ENV HOME=/outputs/cache/home \
    XDG_CACHE_HOME=/outputs/cache \
    TESSERA_KERNEL_CACHE=/outputs/cache/tessera/kernels
WORKDIR /opt/vonk
USER 10001:10001
ENTRYPOINT []

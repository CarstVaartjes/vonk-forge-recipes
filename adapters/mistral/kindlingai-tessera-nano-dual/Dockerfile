# KindlingAI's Mistral 5 Nano (NemoChonk-Nano-95B-A7B-Preview) MXFP8 recipe for two DGX Sparks (kindlingai/recipes, MIT, the directory
# https://github.com/kindlingai/recipes/tree/a758e64cd103dfda0718ff049af5cae757e75d32/mistral-5-nano/dgx-spark/2x/mxfp8-tessera)
# runs tesserax, tessera's Rust server, with the creator's recipe.toml on Mistral AI's NemoChonk-Nano-95B-A7B-Preview checkpoint (MXFP8 dense tier and head over the native MXFP4 experts, BF16 KV), tensor-parallel over both Sparks (--moe tp --sums arx --sum-wire fp8), a 7,340,032-token BF16 KV pool shared by 16 slots of up to 1,048,576 tokens, prefix reuse and guided decoding.
# The kit needs tesserax 0.8.7 or newer (its kindling.json; the creator measured on a v0.8.7 release candidate with the
# native Tekken v15 chat format, which v0.8.8 carries).
# This pins tessera's published release image ghcr.io/kindlingai/tessera, which the published-image follow moves. The kit
# names no image (its README installs tessera with install.sh) and patches nothing. This layer adds the creator's
# recipe.toml, byte for byte, at the path the placement wrapper reads (/opt/vonk/tessera/examples/recipes/<its name>), the
# wrapper at the platform's launcher path (the copy that takes the KV dtype and pool as arguments: adapters/_shared/982e9a70-tessera-serve; the kit's generated recipe.toml sets FP8 KV and a 262,208-token pool, which the creator's measured BF16 setup is not, so the recipe passes --kv-dtype bf16 and the measured pool), the licence
# texts and the non-root user.
# Base: the linux/arm64 image ghcr.io/kindlingai/tessera, by digest.
FROM ghcr.io/kindlingai/tessera@sha256:a619948dce6bda4104242ea00996fd61eebf4aabfd027bbb6c66564dbde15c01

LABEL org.opencontainers.image.source="https://github.com/kindlingai/recipes" \
      org.opencontainers.image.revision="a758e64cd103dfda0718ff049af5cae757e75d32" \
      org.opencontainers.image.licenses="MIT" \
      ai.vonkforge.runtime-interface="v1"

USER 0:0
COPY licenses /opt/vonk/licenses
COPY mistral-5-nano/dgx-spark/2x/mxfp8-tessera/recipe.toml /opt/vonk/tessera/examples/recipes/mistral-5-nano-gb10x2/recipe.toml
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

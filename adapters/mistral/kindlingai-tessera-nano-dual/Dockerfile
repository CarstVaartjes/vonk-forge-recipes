# KindlingAI's Mistral 5 Nano (NemoChonk-Nano-95B-A7B-Preview) MXFP8 recipe for two DGX Sparks (kindlingai/recipes, MIT, the directory
# https://github.com/kindlingai/recipes/tree/9cc0fbf0283747c115cfd87a43b6fb9a8342d600/mistral-5-nano/dgx-spark/2x/mxfp8-tessera)
# runs tesserax, tessera's Rust server, with the creator's recipe.toml on Mistral AI's NemoChonk-Nano-95B-A7B-Preview checkpoint (MXFP8 dense tier and head over the native MXFP4 experts, BF16 KV), tensor-parallel over both Sparks (--moe tp --sums arx --sum-wire fp8), a 7,340,032-token BF16 KV pool shared by 16 slots of up to 1,048,576 tokens, prefix reuse and guided decoding.
# The kit needs tesserax 0.8.7 or newer (its kindling.json; the creator measured on a v0.8.7 release candidate with the
# native Tekken v15 chat format, which v0.8.8 carries).
# This pins tessera's published release image ghcr.io/kindlingai/tessera, which the published-image follow moves. The kit
# names no image (its README installs tessera with install.sh) and patches nothing. This layer adds the creator's
# recipe.toml, byte for byte, at the path the placement wrapper reads (/opt/vonk/tessera/examples/recipes/<its name>), the
# wrapper at the platform's launcher path (byte-identical to adapters/llm/kindlingai-tessera/tessera-serve), the licence
# texts and the non-root user.
# Base: the linux/arm64 image ghcr.io/kindlingai/tessera, by digest.
FROM ghcr.io/kindlingai/tessera@sha256:abe5d30c1d13bf8fea73e0f35d77b81f388c25e30901cd08e1b92c2e4ff12670

LABEL org.opencontainers.image.source="https://github.com/kindlingai/recipes" \
      org.opencontainers.image.revision="9cc0fbf0283747c115cfd87a43b6fb9a8342d600" \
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

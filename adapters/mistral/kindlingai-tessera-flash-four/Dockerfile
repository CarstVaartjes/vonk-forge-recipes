# KindlingAI's Mistral 5 Flash (NemoChonk-Flash-422B-A24B-Preview) MXFP8 recipe for four DGX Sparks (kindlingai/recipes,
# MIT, the directory
# https://github.com/kindlingai/recipes/tree/cc790729a8a9362835cd01d14b8dc043eadc4f8c/mistral-5-flash) runs tesserax,
# tessera's Rust server, with the creator's v2 model definition (model.json and overlays.json) on Mistral AI's
# NemoChonk-Flash-422B-A24B-Preview checkpoint (MXFP8 dense tier and head over the native MXFP4 experts, BF16 KV),
# tensor-parallel over four Sparks (--moe tp --sums arx --sum-wire fp8), a 2,621,440-token BF16 KV pool shared by 16
# slots of up to 1,048,576 tokens, prefix reuse and guided decoding. The kit needs tesserax 0.8.7 or newer (its
# model.json; the creator measured on a v0.8.7 release candidate with the native Tekken v15 chat format, which v0.8.8
# carries). This pins tessera's published release image ghcr.io/kindlingai/tessera, which the published-image follow
# moves. The kit names no image (its README installs tessera with install.sh) and patches nothing. This layer adds the
# creator's model.json and overlays.json of the model, byte for byte, at the path the placement wrapper reads
# (/opt/vonk/tessera/examples/recipes/<its name>), the wrapper at the platform's launcher path (byte-identical to
# adapters/_shared/23f0641a-tessera-serve: tesserax renders the selection the recipe pins, its variant and components,
# into a recipe and serves it with the recipe's KV numbers), the licence texts and the non-root user.
# Base: the linux/arm64 image ghcr.io/kindlingai/tessera, by digest.
FROM ghcr.io/kindlingai/tessera@sha256:d2322ef4ee8d5758767fbc9fa1dc27a4619ea92c9c8a3e231f51eff54fa3d60b

LABEL org.opencontainers.image.source="https://github.com/kindlingai/recipes" \
      org.opencontainers.image.revision="cc790729a8a9362835cd01d14b8dc043eadc4f8c" \
      org.opencontainers.image.licenses="MIT" \
      ai.vonkforge.runtime-interface="v1"

USER 0:0
COPY licenses /opt/vonk/licenses
COPY mistral-5-flash/model.json /opt/vonk/tessera/examples/recipes/mistral-5-flash-gb10x4/model.json
COPY mistral-5-flash/overlays.json /opt/vonk/tessera/examples/recipes/mistral-5-flash-gb10x4/overlays.json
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

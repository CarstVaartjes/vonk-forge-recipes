# KindlingAI's Kimi-K3.1-Pro EXLR8 k1 recipe for four DGX Sparks (kindlingai/recipes at commit cc790729, MIT, the
# directory https://github.com/kindlingai/recipes/tree/cc790729a8a9362835cd01d14b8dc043eadc4f8c/kimi-k3.1-pro) runs
# tesserax, tessera's Rust server, with the creator's v2 model definition (model.json and overlays.json) on KindlingAI's
# exlr8 release of Kimi-K3.1-Pro at its k1 manifest (mxint8 weights, bf16 head) and Inferact's DSpark drafter,
# tensor-parallel over four Sparks (--moe tp2 --sums arx). The kit needs tesserax 0.8.2 or newer (its model.json names
# it; the creator measured on stock v0.8.2), so this pins tessera's v0.8.14 release image, which satisfies that floor.
# The kit names no image (its README installs tessera with install.sh) and patches nothing. This layer adds the
# creator's model.json and overlays.json of the model, byte for byte, at the path the placement wrapper reads
# (/opt/vonk/tessera/examples/recipes/<its name>), the wrapper at the platform's launcher path (byte-identical to
# adapters/_shared/23f0641a-tessera-serve: tesserax renders the selection the recipe pins, its variant and components,
# into a recipe and serves it with the recipe's KV numbers), the licence texts and the non-root user.
# Base: the linux/arm64 image ghcr.io/kindlingai/tessera, by digest.
FROM ghcr.io/kindlingai/tessera@sha256:a619948dce6bda4104242ea00996fd61eebf4aabfd027bbb6c66564dbde15c01

LABEL org.opencontainers.image.source="https://github.com/kindlingai/recipes" \
      org.opencontainers.image.revision="cc790729a8a9362835cd01d14b8dc043eadc4f8c" \
      org.opencontainers.image.licenses="MIT" \
      ai.vonkforge.runtime-interface="v1"

USER 0:0
COPY licenses /opt/vonk/licenses
COPY kimi-k3.1-pro/model.json /opt/vonk/tessera/examples/recipes/kimi-k31-pro-exlr8-gb10x4/model.json
COPY kimi-k3.1-pro/overlays.json /opt/vonk/tessera/examples/recipes/kimi-k31-pro-exlr8-gb10x4/overlays.json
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

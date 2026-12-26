# KindlingAI's GLM-5.3-Flash EXLR8 recipe for two DGX Spark (kindlingai/recipes, MIT, the directory
# https://github.com/kindlingai/recipes/tree/f2b41746894e24a83335baab3534cdefaf765624/glm-5.3-flash) runs tesserax,
# tessera's Rust server, with the creator's v2 model definition (model.json and overlays.json) on KindlingAI's unified
# exlr8 release of GLM-5.3-Flash (its v0.3 branch; default variant bit429 and the fast variant bit349, both on the MXFP8
# dense tier) and the GLM-5.3-Flash DFlash2 drafter, tensor-parallel over both Sparks (--moe tp --sums arx --sum-wire
# bf16). The kit needs tesserax 0.8.3 or newer (its model.json). This pins tessera's published release image
# ghcr.io/kindlingai/tessera, which the published-image follow moves. The kit names no image (its README installs
# tessera with install.sh) and patches nothing. This layer adds the creator's model.json and overlays.json of the model,
# byte for byte, at the path the placement wrapper reads (/opt/vonk/tessera/examples/recipes/<its name>), the wrapper at
# the platform's launcher path (byte-identical to adapters/_shared/ef2273c2-tessera-serve: tesserax renders the
# selection the recipe pins, its variant and components, into a recipe and serves it with the recipe's KV numbers), the
# licence texts and the non-root user.
# Base: the linux/arm64 image ghcr.io/kindlingai/tessera, by digest.
FROM ghcr.io/kindlingai/tessera@sha256:f3fb1ba099db66ed9f3aa956be57da427d289cefeef28b1ddd78b4f7739a7328

LABEL org.opencontainers.image.source="https://github.com/kindlingai/recipes" \
      org.opencontainers.image.revision="f2b41746894e24a83335baab3534cdefaf765624" \
      org.opencontainers.image.licenses="MIT" \
      ai.vonkforge.runtime-interface="v1"

USER 0:0
COPY licenses /opt/vonk/licenses
COPY glm-5.3-flash/model.json /opt/vonk/tessera/examples/recipes/glm53f-spark-2x/model.json
COPY glm-5.3-flash/overlays.json /opt/vonk/tessera/examples/recipes/glm53f-spark-2x/overlays.json
COPY --chmod=0755 tessera-serve /opt/vonk/bin/tessera-serve
RUN test -x /usr/local/bin/tesserax \
    && if ! getent group 10001 >/dev/null; then groupadd --gid 10001 vonk; fi \
    && if ! getent passwd 10001 >/dev/null; then \
         useradd --uid 10001 --gid 10001 --home-dir /outputs/cache/home --no-create-home --shell /usr/sbin/nologin vonk; fi

# The wrapper renders each selection the recipe launches with this image's tesserax and reads it back, as a start does (no
# GPU: the cpu backend only answers the hardware probe). An engine that does not render a selection, or not in the form
# the wrapper reads, fails this build; the serve flags are not tried.
RUN export HOME=/tmp/check XDG_CACHE_HOME=/tmp/check TESSERA_BACKEND=cpu \
    && VONK_WORLD_SIZE=2 /opt/vonk/bin/tessera-serve --recipe glm53f-spark-2x --variant bit429 --check \
    && VONK_WORLD_SIZE=2 /opt/vonk/bin/tessera-serve --recipe glm53f-spark-2x --variant bit349 --check \
    && rm -rf /tmp/check

# tessera keeps its compiled kernels, costs and checks under ~/.cache/tessera; HOME and the kernel cache are under
# /outputs/cache, the platform's writable state. The model and the drafter are used in place from the read-only /models
# mounts (the wrapper links the drafter into tessera's recipes cache, so nothing is fetched).
ENV HOME=/outputs/cache/home \
    XDG_CACHE_HOME=/outputs/cache \
    TESSERA_KERNEL_CACHE=/outputs/cache/tessera/kernels
WORKDIR /opt/vonk
USER 10001:10001
ENTRYPOINT []

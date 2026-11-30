# KindlingAI's Drama 3 exlr8 recipe for one DGX Spark (kindlingai/recipes at commit 942bdf9d, MIT, the directory
# https://github.com/kindlingai/recipes/tree/942bdf9d2b8fecdf5f17a75c10e8d43c8335cbfe/drama-3/dgx-spark/1x/exlr8-gr8)
# runs gr8's published engine image as it is, with the recipe's settings in the environment: gr8 v1.7.0 (8a8757c6), its
# from-scratch CUDA text-to-speech engine for Drama 3 with the native 44.1 kHz codec (g6tts), the Rust front end
# (g6front-rs, which serves /v1/audio/speech and /v1/audio/voices), the loader and the launcher on nvidia/cuda (arm64).
# The kit compiles nothing and names this image by tag and digest in its compose.yaml. This layer only adds the
# Controller placement wrapper at the platform's launcher path, the licence text and the non-root user.
# Base: the linux/arm64 image ghcr.io/kindlingai/gr8:v1.7.0, by digest.
FROM ghcr.io/kindlingai/gr8@sha256:868f98708862a15f5123520830ab11123141fa6a6e4c4ea9755c8eeeee2afd47

LABEL org.opencontainers.image.source="https://github.com/kindlingai/recipes" \
      org.opencontainers.image.revision="942bdf9d2b8fecdf5f17a75c10e8d43c8335cbfe" \
      org.opencontainers.image.licenses="MIT" \
      ai.vonkforge.runtime-interface="v1"

USER 0:0
COPY licenses /opt/vonk/licenses
COPY --chmod=0755 gr8-serve /opt/vonk/bin/gr8-serve
RUN test -x /opt/gr8/gr8 && test -x /opt/gr8/docker/entrypoint.sh && test -x /opt/gr8/bin/g6tts \
    && test -x /opt/gr8/bin/g6front-rs \
    && if ! getent group 10001 >/dev/null; then groupadd --gid 10001 vonk; fi \
    && if ! getent passwd 10001 >/dev/null; then \
         useradd --uid 10001 --gid 10001 --home-dir /outputs/cache/home --no-create-home --shell /usr/sbin/nologin vonk; fi

# gr8's image keeps its working files (logs, state and uploaded voices) in /var/lib/gr8 volumes; the wrapper moves them
# under /outputs/cache/gr8, the platform's writable state. The model is used in place from the read-only /models mounts.
ENV HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    HOME=/outputs/cache/home \
    XDG_CACHE_HOME=/outputs/cache \
    TMPDIR=/outputs/tmp
WORKDIR /opt/gr8
USER 10001:10001
ENTRYPOINT []

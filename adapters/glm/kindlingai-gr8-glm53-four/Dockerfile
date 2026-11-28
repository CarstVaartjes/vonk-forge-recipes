# KindlingAI's GLM-5.3 exlr8 recipe for four DGX Sparks (kindlingai/recipes at commit 54e689b1, MIT, directory glm-5.3/dgx-spark/4x/exlr8-gr8) runs gr8's published
# engine image as it is, with the recipe's settings in the environment: gr8 v1.6.0 (commit d768079b), its from-scratch
# CUDA engine for every TP width (g6m4-int4 here), the Rust front end, the loader and the launcher on nvidia/cuda 13.0.1
# (arm64). The kit compiles nothing and names this image by tag and digest in its compose.yaml. This layer only adds
# the Controller placement wrapper at the platform's launcher path, the licence text and the non-root user.
# Kit: https://github.com/kindlingai/recipes/tree/54e689b1461d5421371a7f85b277f34c4083c57c/glm-5.3/dgx-spark/4x/exlr8-gr8
# Base: the linux/arm64 image ghcr.io/kindlingai/gr8:v1.6.0, by digest.
FROM ghcr.io/kindlingai/gr8@sha256:0ec67468d4e24a51925dd54ebf99e32027aee2eca9881537174b76b199e23dea

LABEL org.opencontainers.image.source="https://github.com/kindlingai/recipes" \
      org.opencontainers.image.revision="54e689b1461d5421371a7f85b277f34c4083c57c" \
      org.opencontainers.image.licenses="MIT" \
      ai.vonkforge.runtime-interface="v1"

USER 0:0
COPY licenses /opt/vonk/licenses
COPY --chmod=0755 gr8-serve /opt/vonk/bin/gr8-serve
RUN test -x /opt/gr8/gr8 && test -x /opt/gr8/docker/entrypoint.sh && test -x /opt/gr8/bin/g6m4-int4 \
    && test -x /opt/gr8/bin/g6load && test -x /opt/gr8/bin/g6front-rs \
    && if ! getent group 10001 >/dev/null; then groupadd --gid 10001 vonk; fi \
    && if ! getent passwd 10001 >/dev/null; then \
         useradd --uid 10001 --gid 10001 --home-dir /outputs/cache/home --no-create-home --shell /usr/sbin/nologin vonk; fi

# gr8's image keeps its working files in /var/lib/gr8 volumes; the wrapper moves them under /outputs/cache/gr8, the
# platform's writable state. The model is used in place from the read-only /models mounts.
ENV HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    HOME=/outputs/cache/home \
    XDG_CACHE_HOME=/outputs/cache \
    TMPDIR=/outputs/tmp
WORKDIR /opt/gr8
USER 10001:10001
ENTRYPOINT []

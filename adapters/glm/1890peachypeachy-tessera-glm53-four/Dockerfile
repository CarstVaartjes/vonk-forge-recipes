# 1890peachypeachy's GLM-5.3 launch for four DGX Sparks (1890peachypeachy/glm-5.3-tessera-4x-dgx-spark, scripts MIT by its README):
# KindlingAI's EXLR8 weights read at the spine-aware 2.80-bit manifest of the KFly drafter, with Tessera 0.7.0.
# The creator runs the prebuilt tesserax of release v0.7.0; this is the image KindlingAI published for that release, by digest.
# This layer adds the wrapper that does what the creator's scripts/mk_overlay.sh and scripts/tess_up.sh do for one rank.
# The creator's engine patches (patches/) belong to later experiments and are not part of this launch.
FROM ghcr.io/kindlingai/tessera@sha256:b9d4e020c0a7e71e512d237857a86b488e7f529bac8362dd0e0f6f8420cd7208

LABEL org.opencontainers.image.source="https://github.com/1890peachypeachy/glm-5.3-tessera-4x-dgx-spark" \
      org.opencontainers.image.revision="e1b22f3b5314b9b51671481ca0f78b13c6732ff5" \
      org.opencontainers.image.licenses="MIT" \
      ai.vonkforge.runtime-interface="v1"

USER 0:0
COPY licenses /opt/vonk/licenses
COPY --chmod=0755 tessera-serve /opt/vonk/bin/tessera-serve
RUN test -x /usr/local/bin/tesserax \
    && if ! getent group 10001 >/dev/null; then groupadd --gid 10001 vonk; fi \
    && if ! getent passwd 10001 >/dev/null; then \
         useradd --uid 10001 --gid 10001 --home-dir /outputs/cache/home --no-create-home --shell /usr/sbin/nologin vonk; fi

# HOME and the compiled kernels are under /outputs/cache, the platform's writable state.
ENV HOME=/outputs/cache/home \
    XDG_CACHE_HOME=/outputs/cache \
    TESSERA_KERNEL_CACHE=/outputs/cache/tessera/kernels
WORKDIR /opt/vonk
USER 10001:10001
ENTRYPOINT []

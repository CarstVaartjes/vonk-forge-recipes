# Enntity's SparkScore 2026.12.25 (Enntity/sparkscore at commit 2ee25355, Apache-2.0) answers typed decisions with
# d3-ultra 27B on one DGX Spark: the Glitter engine (Enntity/glitter, Apache-2.0), one C++/CUDA process
# (/usr/local/bin/glitter) with the kit's out-of-tree SparkScore plugin, on nvidia/cuda 13.0.0 runtime (ubuntu24.04,
# arm64) with the CUDA 13.5 libraries. The creator publishes the image its start.sh pulls; its tag names the git trees of the kit's install/, sparkle/
# and tools/ at that commit (label io.enntity.sparkscore.source-tree f68ef77b47f8). This recipe runs it as it is: nothing
# of the engine or the kit is vendored or rebuilt here. The creator's /opt/sparkscore/serve.py stays the launcher: it packs
# the checkpoint into a Glitter bundle once and names the engine command. This layer adds only sparkscore_front.py, which
# runs that launcher, listens on the served address (systemone_relay.py) and completes the engine's native SystemOne answer
# into the platform's decision response (decision_response.py), and the non-root user. The build runs the front's check against the image's
# own serve.py.
# Kit: https://github.com/Enntity/sparkscore/tree/2ee25355e2d76ae299174e1c8a51fafdfe25dff7
# Base: the linux/arm64 image ghcr.io/enntity/sparkscore:f68ef77b47f8, by digest.
FROM ghcr.io/enntity/sparkscore@sha256:26420ca2a1278ac97b0d9aad6e41f4ed5bbd92147e5b52d587f86977e529aab8

LABEL org.opencontainers.image.source="https://github.com/Enntity/sparkscore" \
      org.opencontainers.image.revision="2ee25355e2d76ae299174e1c8a51fafdfe25dff7" \
      org.opencontainers.image.licenses="Apache-2.0" \
      ai.vonkforge.runtime-interface="v1"

USER 0:0
COPY decision_response.py systemone_relay.py sparkscore_front.py /opt/vonk/source/
RUN install --directory --mode=0755 /opt/vonk/bin \
    && printf '%s\n' '#!/bin/sh' 'exec /opt/venv/bin/python /opt/vonk/source/sparkscore_front.py "$@"' > /opt/vonk/bin/pytorch-server \
    && chmod 0755 /opt/vonk/bin/pytorch-server \
    && if ! getent group 10001 >/dev/null; then groupadd --gid 10001 vonk; fi \
    && if ! getent passwd 10001 >/dev/null; then \
         useradd --uid 10001 --gid 10001 --home-dir /outputs/cache/home --no-create-home --shell /usr/sbin/nologin vonk; fi

ENV HOME=/outputs/cache/home \
    XDG_CACHE_HOME=/outputs/cache \
    PYTHONUNBUFFERED=1
WORKDIR /opt/vonk
USER 10001:10001
# As the runtime user, so an unreadable file of the image fails here.
RUN test -x /usr/local/bin/glitter && /opt/vonk/bin/pytorch-server --check
ENTRYPOINT []

# Enntity's SparkScore 2026.12.15 (Enntity/sparkscore at commit d125de65, Apache-2.0) answers typed decisions with
# d3-ultra 27B on one DGX Spark: the Glitter engine (Enntity/glitter, Apache-2.0), one C++/CUDA process
# (/usr/local/bin/glitter) with the kit's out-of-tree SparkScore plugin, on nvidia/cuda 13.0.0 runtime (ubuntu24.04,
# arm64). The creator publishes the image its start.sh pulls; its tag names the git trees of the kit's install/, sparkle/
# and tools/ at that commit (label io.enntity.sparkscore.source-tree d00ee341d1cb). This recipe runs it as it is: nothing
# of the engine or the kit is vendored or rebuilt here. The creator's /opt/sparkscore/serve.py stays the launcher: it packs
# the checkpoint into a Glitter bundle once and names the engine command. This layer adds only sparkscore_front.py, which
# runs that launcher, listens on the served address (systemone_relay.py) and completes the engine's native SystemOne answer
# into the platform's decision response (decision_response.py), and the non-root user. The build runs the front's check against the image's
# own serve.py.
# Kit: https://github.com/Enntity/sparkscore/tree/d125de65920ba0be6d5558a2fd36748a9373e7cb
# Base: the linux/arm64 image ghcr.io/enntity/sparkscore:d00ee341d1cb, by digest.
FROM ghcr.io/enntity/sparkscore@sha256:f1eaab4f5b209fa5de28355cbe543ef593eb77e74a5843f037b6dae57b32b060

LABEL org.opencontainers.image.source="https://github.com/Enntity/sparkscore" \
      org.opencontainers.image.revision="d125de65920ba0be6d5558a2fd36748a9373e7cb" \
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

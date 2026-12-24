# KindlingAI's Clef-2 EXLR8 k4 recipe for one DGX Spark (kindlingai/recipes at commit cc790729, MIT, the directory
# https://github.com/kindlingai/recipes/tree/cc790729a8a9362835cd01d14b8dc043eadc4f8c/clef-2) runs tesserax, tessera's
# Rust server, with the creator's v2 model definition (model.json and overlays.json) (task "decide") on KindlingAI's
# exlr8 release of Cloudflare's Clef-2 at its k4 manifest, answering POST /v1/systemone. The kit requires tesserax 0.8.0
# or newer; this pins tessera's v0.8.18 release image ghcr.io/kindlingai/tessera, by digest. The kit names no image (its
# README installs tessera with install.sh) and patches nothing. This layer adds the creator's model.json and
# overlays.json of the model, byte for byte, at the path the placement wrapper reads
# (/opt/vonk/tessera/examples/recipes/<its name>), the wrapper at the platform's launcher path (byte-identical to
# adapters/_shared/ef2273c2-tessera-serve: tesserax renders the selection the recipe pins, its variant and components,
# into a recipe and serves it with the recipe's KV numbers), the licence texts and the non-root user. One addition
# beyond that thin layer: tessera's joint decision answer is Cloudflare's native SystemOne shape (a noul answer holds
# only its probability; no id, object or diagnostics), so systemone_front.py listens on the served port, runs the
# wrapper on a loopback port, relays it (systemone_relay.py) and completes a 200 /v1/systemone answer into the platform's
# decision response with decision_response.py, the completion clef-flash-fp8-transformers-single uses. The front's
# launcher is the platform's tessera launcher path, /opt/vonk/bin/tessera-serve; the wrapper it runs sits at
# /opt/vonk/libexec/tessera-serve. The image has no Python, so Ubuntu's python3 is added (the front uses its standard
# library only).
# Base: the linux/arm64 image ghcr.io/kindlingai/tessera, by digest.
FROM ghcr.io/kindlingai/tessera@sha256:f3fb1ba099db66ed9f3aa956be57da427d289cefeef28b1ddd78b4f7739a7328

LABEL org.opencontainers.image.source="https://github.com/kindlingai/recipes" \
      org.opencontainers.image.revision="cc790729a8a9362835cd01d14b8dc043eadc4f8c" \
      org.opencontainers.image.licenses="MIT AND Apache-2.0" \
      ai.vonkforge.runtime-interface="v1"

USER 0:0
RUN apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get install --no-install-recommends --yes python3 \
    && rm -rf /var/lib/apt/lists/*
COPY licenses /opt/vonk/licenses
COPY clef-2/model.json /opt/vonk/tessera/examples/recipes/clef-2-exlr8-gb10x1/model.json
COPY clef-2/overlays.json /opt/vonk/tessera/examples/recipes/clef-2-exlr8-gb10x1/overlays.json
COPY --chmod=0755 tessera-serve /opt/vonk/libexec/tessera-serve
COPY decision_response.py systemone_relay.py systemone_front.py /opt/vonk/source/
RUN test -x /usr/local/bin/tesserax \
    && python3 -m py_compile /opt/vonk/source/decision_response.py /opt/vonk/source/systemone_relay.py \
        /opt/vonk/source/systemone_front.py \
    && install --directory --mode=0755 /opt/vonk/bin \
    && printf '%s\n' '#!/bin/sh' 'exec python3 /opt/vonk/source/systemone_front.py "$@"' > /opt/vonk/bin/tessera-serve \
    && chmod 0755 /opt/vonk/bin/tessera-serve \
    && if ! getent group 10001 >/dev/null; then groupadd --gid 10001 vonk; fi \
    && if ! getent passwd 10001 >/dev/null; then \
         useradd --uid 10001 --gid 10001 --home-dir /outputs/cache/home --no-create-home --shell /usr/sbin/nologin vonk; fi

# The wrapper renders each selection the recipe launches with this image's tesserax and reads it back, as a start does (no
# GPU: the cpu backend only answers the hardware probe), so an engine the wrapper cannot drive fails this build.
RUN export HOME=/tmp/check XDG_CACHE_HOME=/tmp/check TESSERA_BACKEND=cpu \
    && /opt/vonk/libexec/tessera-serve --recipe clef-2-exlr8-gb10x1 --variant k4 --check \
    && /opt/vonk/libexec/tessera-serve --recipe clef-2-exlr8-gb10x1 --variant k4-bf16-dense --check \
    && /opt/vonk/libexec/tessera-serve --recipe clef-2-exlr8-gb10x1 --variant k4p5 --check \
    && rm -rf /tmp/check

# tessera keeps its compiled kernels, costs and checks under ~/.cache/tessera; HOME and the kernel cache are under
# /outputs/cache, the platform's writable state. The model is used in place from the read-only /models mounts.
ENV HOME=/outputs/cache/home \
    XDG_CACHE_HOME=/outputs/cache \
    TESSERA_KERNEL_CACHE=/outputs/cache/tessera/kernels \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1
WORKDIR /opt/vonk
USER 10001:10001
ENTRYPOINT []

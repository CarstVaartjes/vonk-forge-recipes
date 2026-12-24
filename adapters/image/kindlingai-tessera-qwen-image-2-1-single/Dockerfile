# KindlingAI's Qwen-Image 2.1 EXLR8 K4 recipe for one DGX Spark (kindlingai/recipes, MIT, the directory
# https://github.com/kindlingai/recipes/tree/cc790729a8a9362835cd01d14b8dc043eadc4f8c/qwen-image-2.1) runs tesserax,
# tessera's Rust server, with the creator's v2 model definition (model.json and overlays.json) (task image, 1024 px) on
# KindlingAI's EXLR8 release of Qwen-Image 2.1. The creator's kit answers POST /v1/images/generations; a Vonk image job
# starts that server on loopback through the placement wrapper (job.py), sends one request and writes the PNG. The kit
# requires tesserax 0.8.0 or newer. This pins tessera's promoted release image ghcr.io/kindlingai/tessera (v0.8.14),
# which the published-image follow moves; the kit patches nothing. The image has no Python, so this layer adds python3,
# pip, the hash-locked pydantic and jsonschema and the protocol wheel that job.py reads the job manifest with. The
# creator's v2 model definition (model.json and overlays.json) is copied byte for byte at the path the wrapper reads
# (/opt/vonk/tessera/examples/recipes/<its name>; the creator's name has dots, which the wrapper's --recipe refuses, so
# the directory is qwen-image-2-1-exlr8-gb10x1), with the licence texts and the non-root user.
# Base: the linux/arm64 image ghcr.io/kindlingai/tessera, by digest.
FROM ghcr.io/kindlingai/tessera@sha256:d9f4fb24ba633be50583640e66a1f750162567a5dbe791c97ea8258ba5c8878f

LABEL org.opencontainers.image.source="https://github.com/kindlingai/recipes" \
      org.opencontainers.image.revision="cc790729a8a9362835cd01d14b8dc043eadc4f8c" \
      org.opencontainers.image.licenses="MIT" \
      io.vonk.agent-protocol.wheel-sha256="9db7484767d0eaec9a0c20a6f18c1c995570c5588ffed8bee3da4a70022cc625"

USER 0:0
ENV DEBIAN_FRONTEND=noninteractive \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONUNBUFFERED=1

COPY requirements.lock /tmp/requirements.lock
COPY vonk_agent_protocol-4.1.0-py3-none-any.whl /tmp/vonk_agent_protocol-4.1.0-py3-none-any.whl
RUN apt-get update \
    && apt-get install --no-install-recommends --yes python3 python3-pip \
    && rm -rf /var/lib/apt/lists/* \
    && python3 -m pip install --break-system-packages --no-cache-dir --require-hashes -r /tmp/requirements.lock \
    && printf '%s  %s\n' 9db7484767d0eaec9a0c20a6f18c1c995570c5588ffed8bee3da4a70022cc625 \
        /tmp/vonk_agent_protocol-4.1.0-py3-none-any.whl | sha256sum --check --strict \
    && python3 -m pip install --break-system-packages --no-cache-dir --no-index --no-deps \
        /tmp/vonk_agent_protocol-4.1.0-py3-none-any.whl \
    && rm /tmp/requirements.lock /tmp/vonk_agent_protocol-4.1.0-py3-none-any.whl \
    && python3 -c "from vonk_agent_protocol.job_inputs import RecipeJobInputManifest"

COPY licenses /opt/vonk/licenses
COPY qwen-image-2.1/model.json /opt/vonk/tessera/examples/recipes/qwen-image-2-1-exlr8-gb10x1/model.json
COPY qwen-image-2.1/overlays.json /opt/vonk/tessera/examples/recipes/qwen-image-2-1-exlr8-gb10x1/overlays.json
COPY --chmod=0755 tessera-serve /opt/vonk/bin/tessera-serve
COPY --chmod=0755 launcher /opt/vonk/bin/pytorch-pipeline
COPY job.py /opt/vonk/job.py
RUN test -x /usr/local/bin/tesserax \
    && if ! getent group 10001 >/dev/null; then groupadd --gid 10001 vonk; fi \
    && if ! getent passwd 10001 >/dev/null; then \
         useradd --uid 10001 --gid 10001 --home-dir /outputs/cache/home --no-create-home --shell /usr/sbin/nologin vonk; fi \
    && install --directory --mode=0755 /opt/vonk/bin /inputs \
    && install --directory --mode=0770 --owner=10001 --group=10001 /state /outputs

# The wrapper renders each selection the recipe launches with this image's tesserax and reads it back, as a start does (no
# GPU: the cpu backend only answers the hardware probe), so an engine the wrapper cannot drive fails this build.
RUN export HOME=/tmp/check XDG_CACHE_HOME=/tmp/check TESSERA_BACKEND=cpu \
    && /opt/vonk/bin/tessera-serve --recipe qwen-image-2-1-exlr8-gb10x1 --variant k4 --check \
    && rm -rf /tmp/check

# tessera keeps its compiled kernels, costs and checks under ~/.cache/tessera; HOME and the kernel cache are under
# /outputs/cache, the platform's writable state. The model is used in place from the read-only /models/target mount.
ENV HOME=/outputs/cache/home \
    XDG_CACHE_HOME=/outputs/cache \
    TESSERA_KERNEL_CACHE=/outputs/cache/tessera/kernels
WORKDIR /opt/vonk
USER 10001:10001
ENTRYPOINT []
